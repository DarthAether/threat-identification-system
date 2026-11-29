# Threat Identification System

A computer-vision prototype that combines YOLOv5 object detection and DeepFace matching in a PyQt5 desktop interface.

## Why

I wanted to explore how a camera application could display model predictions and surface events for a person to review.

## What I built

- Built the PyQt5 camera interface with detection overlays and alert hooks in `index.py`.
- Integrated YOLOv5 and a DeepFace matching path for locally supplied reference images.
- The repository also includes a lightweight FastAPI demo that returns simulated detections, matches, and alerts.

## How it works

- The desktop app passes camera frames to YOLOv5 and can compare faces with a local reference gallery. The UI overlays the resulting labels and has sound and email alert hooks.
- The desktop entry point loads stock YOLOv5s weights. The training script is a separate experiment. Custom weights, the training dataset, and the reference gallery are outside the tracked checkout.
- The lightweight API generates mock responses for exploring the interface without a camera or model downloads.

## How to run

Use Python 3.11 or later. To run the simulated API locally, use these commands from the repository root and open [the local API docs](http://127.0.0.1:8000/docs).

```bash
python -m venv .venv
# Activate .venv for your shell.
python -m pip install -r demo/requirements.txt
python -m uvicorn demo.api:app --host 127.0.0.1 --port 8000
```

The legacy PyQt5 app entry point is `index.py`. It requires a camera, PyTorch, OpenCV, DeepFace, PyQt5, `playsound`, and local assets for the reference gallery and sound alerts.

## Results and limitations

The demo responses are simulated. The repository contains no measured detection or matching accuracy. The stock model in the desktop entry point does not substantiate custom-class performance. Camera conditions and reference-image quality can affect results, and any identification requires human review.

## What I'd do next

Evaluate offline on data I have permission to use, measure false alarms and missed detections, and separate the display from any live alert delivery during evaluation.

## License

See the [Apache License 2.0](LICENSE).
