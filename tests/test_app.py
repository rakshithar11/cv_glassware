"""The Streamlit app runs end to end: modes, board download, tolerances, verdict, export."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic3d as syn  # noqa: E402
from measurement import charuco, pipeline  # noqa: E402

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run(tmp_path, monkeypatch, mode=None, with_camera=True):
    cam = tmp_path / "camera.json"
    if with_camera:
        charuco.CameraModel(syn.K_TRUE, syn.DIST_TRUE, syn.SIZE, 0.1, 15).save(cam)
    monkeypatch.setattr(charuco, "CAMERA_FILE", cam)
    monkeypatch.setattr(charuco.CameraModel.load.__func__, "__defaults__", (cam,))
    R, t = syn.look_at(0, 15, 450, (105, -75, 60))
    img, mask = syn.render(R, t, syn.NOMINAL)
    mask = syn.yolo_like(cv2.undistort(mask, syn.K_TRUE, syn.DIST_TRUE))
    monkeypatch.setattr(pipeline, "detect_flask", lambda *a, **k: (mask, 0.9, np.array([500., 500, 700, 900])))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["captures"] = [("capture_test.jpg", img)]
    at.run()
    assert not at.exception
    if mode:
        radio = at.sidebar.radio[0]
        radio.set_value(next(o for o in radio.options if o.startswith(mode))).run()
        assert not at.exception
    return at


def _tables(at):
    return [d.value for d in at.dataframe]


def test_charuco_mode(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, "ChArUco")
    table = next(t for t in _tables(at) if "Verdict" in t)
    assert abs(table["Measured (mm)"][0] - 140) < 1
    assert table["Verdict"][0] == "PASS"
    export = next(t for t in _tables(at) if "verdict" in t)
    assert {"verdict", "verdict_reason", "tolerance_minus_mm", "tolerance_plus_mm"} <= set(export)
    assert set(export["calibration"]) == {"charuco"}


def test_datum_mode_is_unverified(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, "Drawing")
    table = next(t for t in _tables(at) if "Verdict" in t)
    assert set(table["Verdict"]) == {"UNVERIFIED"}


def test_charuco_mode_without_camera_says_what_to_do(tmp_path, monkeypatch):
    at = _run(tmp_path, monkeypatch, "ChArUco", with_camera=False)
    assert any("charuco_tool.py calibrate" in e.value for e in at.error)
