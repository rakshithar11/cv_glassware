"""Synthetic ground-truth test of geometry + ruler + calibration (no YOLO).

A flask silhouette with the drawing's exact dimensions and a metric ruler are
rendered at a known scale, at several resolutions and rotations. The pipeline
must recover the dimensions to within 1 %.

Run:  .venv-measure/Scripts/python.exe -m pytest tests -q
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measurement.calibration import Calibration  # noqa: E402
from measurement.geometry import align_flask, extract_features  # noqa: E402
from measurement.ruler import estimate_ruler_scale  # noqa: E402

# half-width profile (mm) as a function of height from the rim top (mm)
PROFILE = [(0, 21), (2.5, 21), (5, 17), (35, 17), (122, 42.5), (130, 41), (137, 34), (140, 0)]


def render(s, rot_deg=0.0, size=(1100, 1300)):
    w, h = size
    img = np.full((h, w, 3), 235, np.uint8)
    cx, top = 380, 150
    pts_l, pts_r = [], []
    for y_mm in np.linspace(0, 140, 800):
        r = np.interp(y_mm, [p[0] for p in PROFILE], [p[1] for p in PROFILE])
        pts_l.append((cx - r * s, top + y_mm * s))
        pts_r.append((cx + r * s, top + y_mm * s))
    poly = np.array(pts_l + pts_r[::-1], np.float32)
    # rotate the flask about its centre
    M = cv2.getRotationMatrix2D((cx, top + 70 * s), rot_deg, 1.0)
    poly = (np.hstack([poly, np.ones((len(poly), 1))]) @ M.T).astype(np.float32)
    shift = 4
    ip = np.round(poly * (1 << shift)).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [ip], 255, cv2.LINE_AA, shift)
    img[mask > 127] = (200, 200, 200)
    cv2.polylines(img, [ip], True, (60, 60, 60), max(2, int(s * 0.6)), cv2.LINE_AA, shift)
    # the glass wall lies inside the silhouette: restore background outside it,
    # keeping the anti-aliased partial-coverage edge pixels
    a = (mask.astype(np.float32) / 255.0)[..., None]
    img = (img * a + 235 * (1 - a)).astype(np.uint8)
    # ruler: 150 mm, vertical, right of the flask
    x0 = 820
    cv2.rectangle(img, (x0 - 5, 50), (x0 + 60, int(50 + 150 * s) + 10), (250, 250, 250), -1)
    for i in range(151):
        y = 60 + i * s
        L = 30 if i % 10 == 0 else (20 if i % 5 == 0 else 12)
        yy = int(round(y * 16))
        cv2.line(img, (x0 * 16, yy), ((x0 + L) * 16, yy), (20, 20, 20), 1, cv2.LINE_AA, 4)
    mask_bin = (mask > 127).astype(np.uint8) * 255
    return img, mask_bin


@pytest.mark.parametrize("s,rot", [(5.0, 0.0), (5.0, 12.0), (4.2, -7.0), (7.3, 3.0)])
def test_recovers_drawing_dimensions(s, rot):
    size = (1100, 1300) if s < 7 else (1300, 1500)
    img, mask = render(s, rot, size)
    # simulate YOLO's imperfect mask: dilate by 1 px
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    af = align_flask(img, mask)
    pf = extract_features(af)

    r = estimate_ruler_scale(img, mask, min_len_mm=30)
    assert r is not None, "ruler not found"
    assert abs(r.px_per_mm - s) / s < 0.005, f"ruler {r.px_per_mm:.3f} vs {s}"

    c = Calibration("ruler", True, r.px_per_mm, "synthetic", ruler=None)
    got = {"height": pf.height_px / c.px_per_mm, "rim_od": pf.rim_od_px / c.px_per_mm,
           "neck_od": pf.neck_od_px / c.px_per_mm, "body_od": pf.body_od_px / c.px_per_mm}
    want = {"height": 140, "rim_od": 42, "neck_od": 34, "body_od": 85}
    for k in want:
        err = abs(got[k] - want[k]) / want[k]
        assert err < 0.01, f"{k}: {got[k]:.2f} vs {want[k]} ({100 * err:.2f} %)"


def test_resolution_invariance():
    """Downscaling the same image must not change the mm result."""
    img, mask = render(6.0)
    out = []
    for f in (1.0, 0.6):
        im = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        pf = extract_features(align_flask(im, mk))
        r = estimate_ruler_scale(im, mk, min_len_mm=30)
        out.append(pf.body_od_px / r.px_per_mm)
    assert abs(out[0] - out[1]) < 0.85  # < 1 % of 85 mm
