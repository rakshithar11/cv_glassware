"""Regression tests on real photos, with the trained YOLO model.

night/...19.00.53.jpeg used to give height 209 mm and rim 76.6 mm, both "reliable":
the YOLO mask leaked into screen moire beside the neck, which tilted the fitted axis
and cut the body; the ruler was rejected, so the wrong body was assumed to be 85 mm.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from measurement.geometry import repair_mask  # noqa: E402
from measurement.pipeline import measure_image, result_rows  # noqa: E402

NIGHT = ROOT / "dataset" / "measurement_ref" / "night"


def _measure(name, mode):
    img = cv2.imread(str(NIGHT / name))
    assert img is not None
    res = measure_image(img, calibration=mode, aruco_mm=30.0, annotate=False)
    assert res.ok, res.message
    return res, {r["key"]: r for r in result_rows(res)}


def test_moire_photo():
    res, r = _measure("WhatsApp Image 2026-11-21 at 19.00.53.jpeg", "auto")
    assert res.calibration.mode == "ruler"
    # read off the photo by hand: 13 cm mark at y = 85, 1 cm mark at y = 1212
    assert res.calibration.ruler.mm_between(85, 1212) == pytest.approx(120, abs=1.0)
    assert r["rim_od"]["measured_mm"] == pytest.approx(42, abs=2)
    assert r["neck_od"]["measured_mm"] == pytest.approx(34, abs=2)
    assert r["body_od"]["measured_mm"] == pytest.approx(85, abs=2)
    # seen from above: the silhouette is longer than the flask, so no verdict on height
    assert r["height"]["verdict"] == "UNVERIFIED"


def test_moire_photo_without_ruler_is_never_passed_or_failed():
    _, r = _measure("WhatsApp Image 2026-11-21 at 19.00.53.jpeg", "datum")
    assert {x["verdict"] for x in r.values()} == {"UNVERIFIED"}
    assert r["rim_od"]["measured_mm"] < 50


def test_sound_mask_is_not_changed():
    img = np.full((900, 700, 3), 230, np.uint8)
    mask = np.zeros((900, 700), np.uint8)
    cv2.fillPoly(mask, [np.array([[300, 100], [400, 100], [400, 300], [550, 780], [150, 780], [300, 300]])], 255)
    img[mask > 0] = 90
    rep = repair_mask(img, mask)
    assert not rep.repaired and rep.asym_frac == 0 and np.array_equal(rep.mask, mask)
    leaky = mask.copy()
    leaky[100:330, 180:300] = 255
    rep = repair_mask(img, leaky)
    assert rep.leak_frac > 0.2
    assert np.mean(rep.mask != mask) < 0.005
