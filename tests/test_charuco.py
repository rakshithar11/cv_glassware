"""ChArUco calibration, 3-D flask fit and verdicts, checked on synthetic 3-D photos.

The photos (tests/synthetic3d.py) have lens distortion, blur, noise, a refracted
board behind the glass and YOLO-like mask errors. The camera used for measuring is
the one *calibrated from synthetic board photos*, never the true one.

Run:  .venv-measure/Scripts/python.exe -m pytest tests -q
The measured errors in mm are printed at the end of the run.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import charuco_tool  # noqa: E402
import synthetic3d as syn  # noqa: E402
from measurement import charuco as ch  # noqa: E402
from measurement import pipeline, verify  # noqa: E402
from measurement.calibration import Calibration  # noqa: E402
from measurement.pipeline import Measurement  # noqa: E402

KEYS = ("height", "rim_od", "neck_od", "body_od")
# Largest accepted error (mm) where the result is reported as reliable
LIMIT = {"height": 0.6, "rim_od": 0.5, "neck_od": 0.4, "body_od": 1.0}


@pytest.fixture(scope="session")
def board_photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("board")
    for name, img in syn.calibration_views():
        cv2.imwrite(str(folder / f"{name}.png"), img)
    cv2.imwrite(str(folder / "no_board.png"), np.full((1600, 1200, 3), 128, np.uint8))
    return folder


@pytest.fixture(scope="session")
def camera(board_photos):
    out = board_photos / "camera.json"
    assert charuco_tool.main(["calibrate", str(board_photos), "-o", str(out)]) == 0
    return ch.CameraModel.load(out)


def photo(monkeypatch, azimuth, elevation, distance=450, profile=syn.NOMINAL, roll=0.0, **kw):
    """Synthetic photo; the trained YOLO model is replaced by a YOLO-like mask."""
    R, t = syn.look_at(azimuth, elevation, distance, (105, -75, 60), roll)
    img, mask = syn.render(R, t, profile, **kw)
    mask = syn.yolo_like(cv2.undistort(mask, syn.K_TRUE, syn.DIST_TRUE))
    ys, xs = np.nonzero(mask)
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
    monkeypatch.setattr(pipeline, "detect_flask", lambda *a, **k: (mask, 0.9, box))
    return img


def truth(profile):
    return {"height": profile[-1][0], "rim_od": 2 * profile[-1][1], "neck_od": 2 * profile[4][1],
            "body_od": 2 * profile[2][1]}


# ---------------------------------------------------------------- board, calibration

def test_board_is_the_specified_one_at_true_size(tmp_path):
    board = ch.make_board()
    assert tuple(board.getChessboardSize()) == (7, 5)
    assert board.getSquareLength() == 30 and board.getMarkerLength() == 22
    page = ch.board_page(300)
    assert page.shape == (2480, 3508)                                 # A4 landscape
    det = ch.detect_board(page)
    assert len(det.ids) == 24
    px = np.linalg.norm(det.corners[5] - det.corners[0]) / 150.0      # 5 squares
    assert px == pytest.approx(300 / 25.4, rel=1e-3)
    assert charuco_tool.main(["board", "-o", str(tmp_path / "b.pdf")]) == 0
    assert (tmp_path / "b.pdf").read_bytes()[:4] == b"%PDF"
    assert charuco_tool.main(["board", "-o", str(tmp_path / "b.gif")]) == 1


def test_calibration_recovers_the_camera(camera):
    assert camera.n_views == 15 and camera.rms_px < 0.3
    assert camera.K[0, 0] == pytest.approx(syn.K_TRUE[0, 0], rel=0.003)
    assert camera.K[1, 1] == pytest.approx(syn.K_TRUE[1, 1], rel=0.003)
    assert np.abs(camera.K[:2, 2] - syn.K_TRUE[:2, 2]).max() < 4


def test_undistortion_gives_pinhole_positions(camera):
    """Corners near the photo's edge, where the lens bends most, must move to where an
    ideal lens would put them."""
    R, t = syn.look_at(0, 60, 330, (150, -110, 0))
    img = syn.render(R, t)[0]

    def worst(im):
        det = ch.detect_board(im)
        p = (det.obj @ R.T + t) @ syn.K_TRUE.T
        return np.linalg.norm(p[:, :2] / p[:, 2:] - det.corners, axis=1).max()

    flat, _ = ch.undistort(img, camera)
    assert worst(img) > 3.0 and worst(flat) < 0.6


def test_calibration_errors_are_explained(tmp_path, camera):
    assert charuco_tool.main(["calibrate", str(tmp_path / "missing")]) == 1
    cv2.imwrite(str(tmp_path / "x.png"), np.zeros((50, 50, 3), np.uint8))
    with pytest.raises(ch.CharucoError, match="usable board photos"):
        ch.calibrate_folder(tmp_path, tmp_path / "c.json")
    assert not (tmp_path / "c.json").exists()
    with pytest.raises(ch.CharucoError, match="same way up"):
        camera.K_for(1600, 1200)
    assert camera.K_for(600, 800)[0, 0] == pytest.approx(camera.K[0, 0] / 2)


def test_pose(camera, monkeypatch):
    R, t = syn.look_at(20, 25, 450, (105, -75, 60))
    img = photo(monkeypatch, 20, 25)
    flat, K = ch.undistort(img, camera)
    pose = ch.board_pose(ch.detect_board_around(flat, pipeline.detect_flask()[0]), K)
    assert np.linalg.norm(pose.center - (-R.T @ t)) < 1.5             # mm, at 450 mm


# ---------------------------------------------------------------- flask in 3-D

ODD = syn.flask(height=150, rim=45, neck=31, body=82)
SHORT = syn.flask(height=133, rim=40, neck=35, body=88)
VIEWS = [  # name, azimuth, elevation, options
    ("level, 8 deg", 0, 8, {}), ("12 deg", 30, 12, {}), ("15 deg", 0, 15, {}), ("20 deg", 40, 20, {}),
    ("25 deg", 0, 25, {}), ("30 deg", 75, 30, {}), ("35 deg", 0, 35, {}),
    ("25 deg, camera rolled 12 deg", 0, 25, {"roll": 12}), ("20 deg, flask off centre", 0, 20, {"center": (90, -75)}),
    ("20 deg, 800 mm away", 0, 20, {"distance": 800}),
    ("other flask 150/45/31/82", 0, 20, {"profile": ODD}), ("other flask 133/40/35/88", 10, 20, {"profile": SHORT}),
]


@pytest.mark.parametrize("name,az,el,kw", VIEWS, ids=[v[0] for v in VIEWS])
def test_flask_dimensions_are_tilt_corrected(name, az, el, kw, camera, monkeypatch, mm_report):
    img = photo(monkeypatch, az, el, **kw)
    res = pipeline.measure_image(img, calibration="charuco", camera=camera, annotate=False)
    assert res.ok, res.message
    want = truth(kw.get("profile", syn.NOMINAL))
    err = {m.key: m.measured_mm - want[m.key] for m in res.measurements}
    ok = {m.key: m.reliable for m in res.measurements}
    mm_report.append((name, err, ok))
    assert ok["height"] and ok["rim_od"] and ok["neck_od"]
    for k in KEYS:
        if ok[k]:
            assert abs(err[k]) <= LIMIT[k], f"{k}: {err[k]:+.2f} mm"


def test_heel_ratio_is_used(camera, monkeypatch):
    """A flask whose heel is 0.88 x body: telling the fit so must not make it worse."""
    img = photo(monkeypatch, 40, 20, profile=syn.flask(heel=0.88))
    err = {}
    for h in (0.88, 1.0):
        res = pipeline.measure_image(img, calibration="charuco", camera=camera, heel_ratio=h, annotate=False)
        err[h] = abs(res.measurements[0].measured_mm - 140)
        assert res.calibration.flask_fit.r[0] * 2 == pytest.approx(h * res.calibration.flask_fit.body_od, rel=0.01)
    assert err[0.88] < 0.6 and err[0.88] < err[1.0]


def test_too_steep_a_view_is_not_trusted(camera, monkeypatch):
    res = pipeline.measure_image(photo(monkeypatch, 0, 58), calibration="charuco", camera=camera, annotate=False)
    assert not res.ok or not any(m.reliable for m in res.measurements)


def test_pipeline_modes(camera, monkeypatch):
    img = photo(monkeypatch, 0, 20)
    auto = pipeline.measure_image(img, calibration="auto", camera=camera)
    assert auto.ok and auto.calibration.mode == "charuco" and auto.annotated is not None
    rows = pipeline.result_rows(auto, "x.jpg")
    assert [r["key"] for r in rows] == list(KEYS)
    assert all(r["verdict"] in ("PASS", "FAIL", "UNVERIFIED") for r in rows)
    none = pipeline.measure_image(img, calibration="charuco", camera=None)
    assert not none.ok and "charuco_tool.py calibrate" in none.message
    fallback = pipeline.measure_image(img, calibration="auto", camera=None, annotate=False)
    assert fallback.calibration.mode != "charuco" and "ChArUco board seen" in fallback.warnings[0]


# ---------------------------------------------------------------- verdicts

def _m(value, reliable=True, bias=0.0):
    return Measurement("rim_od", "Rim", 42.0, 100, 1, value, reliable, "blurred" if not reliable else "", bias_mm=bias)


ABS, REL = Calibration("ruler", True, 1, ""), Calibration("datum", False, 1, "")
TOL = {"rim_od": (0.5, 1.0)}


@pytest.mark.parametrize("m,cal,tol,want", [
    (_m(42.0), ABS, TOL, "PASS"), (_m(43.0), ABS, TOL, "PASS"), (_m(41.5), ABS, TOL, "PASS"),
    (_m(43.01), ABS, TOL, "FAIL"), (_m(41.4), ABS, TOL, "FAIL"),
    (_m(42.0, reliable=False), ABS, TOL, "UNVERIFIED"), (_m(60.0, reliable=False), ABS, TOL, "UNVERIFIED"),
    (_m(42.0), REL, TOL, "UNVERIFIED"), (_m(60.0), REL, TOL, "UNVERIFIED"),
    (_m(42.0, bias=8), ABS, TOL, "UNVERIFIED"), (_m(42.0), ABS, {}, "UNVERIFIED"),
    (_m(float("nan")), ABS, TOL, "UNVERIFIED"),
])
def test_verdicts(m, cal, tol, want):
    assert verify.judge(m, cal, tol)[0] == want


def test_overall_verdict():
    assert verify.overall(["PASS", "PASS"]) == "PASS"
    assert verify.overall(["PASS", "UNVERIFIED"]) == "UNVERIFIED"
    assert verify.overall(["UNVERIFIED", "FAIL", "PASS"]) == "FAIL"
    assert verify.overall([]) == "UNVERIFIED"


def test_tolerance_file(tmp_path):
    assert set(verify.load_tolerances()) == set(KEYS)
    f = tmp_path / "t.json"
    f.write_text(verify.TOLERANCE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    verify.save_tolerances({"rim_od": (0.2, 0.3)}, f)
    assert verify.load_tolerances(f)["rim_od"] == (0.2, 0.3)
    assert "_comment" in json.loads(f.read_text(encoding="utf-8"))
    for bad in (-1, float("nan"), None, "x"):
        with pytest.raises(ValueError):
            verify.save_tolerances({"rim_od": (bad, 1)}, f)
    assert verify.load_tolerances(f)["rim_od"] == (0.2, 0.3)
