# Glassware CV quality inspection

Measures a 250 ml Erlenmeyer flask from a photo or a live phone camera and compares it with the
engineering drawing. YOLO11 segmentation finds the flask, OpenCV refines its edges, and a ruler,
ArUco marker or saved rig calibration converts pixels to millimetres.

## Setup

Needs Python 3.9 or newer. The trained model is included.

macOS / Linux:

```bash
python3 -m venv .venv-measure
.venv-measure/bin/python -m pip install -r requirements.txt
.venv-measure/bin/python -m streamlit run app.py
```

Windows:

```powershell
python -m venv .venv-measure
.venv-measure\Scripts\python.exe -m pip install -r requirements.txt
.\run_app.bat
```

Then open http://localhost:8501.

## Tests

```bash
.venv-measure/bin/python -m pytest -q
```

## Limits

- Real millimetres need a ruler, marker or rig calibration. Without one, the app only checks shape.
- Overall height is not reliable from the current photos.

Method, accuracy and live camera setup: [MEASUREMENT_README.md](MEASUREMENT_README.md).
