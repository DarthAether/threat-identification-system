"""Verify health reporting, camera loops, and alert delivery with local fakes."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import cv2
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from starlette.applications import Starlette
from starlette.websockets import WebSocketState

from tests.factories import make_alert_payload, make_frame
from threat_id.alerting.channels.websocket import WebSocketAlertChannel
from threat_id.api.websocket_manager import ConnectionManager
from threat_id.camera.opencv_source import OpenCVCameraSource
from threat_id.camera.rtsp_source import RTSPCameraSource
from threat_id.observability.health import HealthChecker
from threat_id.pipeline.processor import FrameProcessor
from threat_id.pipeline.scheduler import PipelineScheduler


async def test_probes_report_startup_and_dependency_health(db_session, monkeypatch):
    session_factory = async_sessionmaker(db_session.bind, expire_on_commit=False)
    redis = AsyncMock()
    redis.ping.return_value = True
    monkeypatch.setattr("redis.asyncio.from_url", lambda *_args, **_kwargs: redis)
    checker = HealthChecker(session_factory, "redis://test/0")
    app = Starlette(routes=checker.routes())

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/startup")).status_code == 503
        checker.set_model_loaded(True)
        checker.set_startup_complete(True)
        assert (await client.get("/startup")).status_code == 200
        ready = await client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["checks"]["database"]["status"] == "healthy"

        checker.update_camera_status("camera-a", "error")
        assert (await client.get("/ready")).status_code == 503
        checker.update_camera_status("camera-b", "connected")
        assert (await client.get("/ready")).json()["status"] == "degraded"
        checker.remove_camera("camera-a")
        assert (await client.get("/ready")).json()["status"] == "healthy"

        redis.ping.return_value = False
        assert (await client.get("/ready")).json()["checks"]["redis"]["detail"] == "no response"
        redis.ping.side_effect = ConnectionError("offline")
        assert (await client.get("/ready")).status_code == 503
    redis.aclose.assert_awaited()


@pytest.mark.parametrize(
    ("source", "device"),
    [(OpenCVCameraSource, 0), (RTSPCameraSource, "rtsp://test/stream")],
)
async def test_camera_source_opens_reads_and_releases(source, device, monkeypatch):
    frame = make_frame()
    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.read.return_value = True, frame
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_args: capture)

    camera = source(device, "demo-camera")
    assert camera.source_id == "demo-camera"
    await camera.open()
    assert camera.is_opened
    success, received = await camera.read()
    assert success
    assert received is frame
    await camera.release()
    assert not camera.is_opened
    capture.release.assert_called_once()


async def test_scheduler_recovers_from_failed_reads_and_stops():
    frame = make_frame()
    camera = MagicMock(is_opened=True)
    camera.read = AsyncMock(side_effect=[OSError("interrupted"), (False, None), (True, frame)])
    processed = asyncio.Event()

    async def process_once(*_args):
        processed.set()

    processor = AsyncMock(spec=FrameProcessor)
    processor.process_frame.side_effect = process_once
    scheduler = PipelineScheduler(processor, lambda _camera_id: camera)
    scheduler.start("demo-camera")
    scheduler.start("demo-camera")
    try:
        await asyncio.wait_for(processed.wait(), timeout=3)
    finally:
        await scheduler.stop_all()
    processor.process_frame.assert_awaited_once_with("demo-camera", frame)


async def test_alert_broadcast_delivers_to_live_client_and_prunes_failed_connections():
    manager = ConnectionManager()
    live = AsyncMock()
    live.client_state = WebSocketState.CONNECTED
    broken = AsyncMock()
    broken.client_state = WebSocketState.CONNECTED
    broken.send_json.side_effect = ConnectionError("client went away")
    closed = AsyncMock()
    closed.client_state = WebSocketState.DISCONNECTED

    for client in (live, broken, closed):
        await manager.connect(client)
    assert manager.active_count == 3

    payload = make_alert_payload()
    await WebSocketAlertChannel(manager).send(payload)
    live.send_json.assert_awaited_once_with(payload.model_dump(mode="json"))
    closed.send_json.assert_not_called()
    assert manager.active_count == 1

    live.send_json.side_effect = ConnectionError("client went away")
    await manager.send_to(live, {"status": "check"})
    assert manager.active_count == 0
