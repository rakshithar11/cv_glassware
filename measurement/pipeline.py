"""End-to-end measurement of one photograph.

    image -> YOLO mask -> axis alignment -> sub-pixel edges -> pixel features
          -> calibration (ruler / ArUco / fixed rig / drawing datum) -> mm
          -> comparison with the engineering drawing -> annotated image
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import calibration as cal
from .detect import DEFAULT_MODEL, detect_flask
from .geometry import align_flask, extract_features
from .spec import DEFAULT_DATUM, DIMENSIONS

FEATURE_ORDER = ["height", "rim_od", "neck_od", "body_od"]


@dataclass
class Measurement:
    key: str
    label: str
    nominal_mm: float
    pixels: float
    px_per_mm: float        # scale used for this feature (local, if perspective-corrected)
    measured_mm: float
    reliable: bool
    note: str = ""
    p1: tuple = (0, 0)      # endpoints in original image coordinates
    p2: tuple = (0, 0)

    @property
    def abs_error_mm(self):
        return self.measured_mm - self.nominal_mm

    @property
    def error_pct(self):
        return 100.0 * (self.measured_mm - self.nominal_mm) / self.nominal_mm


@dataclass
class Result:
    ok: bool
    message: str = ""
    image_size: tuple = (0, 0)
    detection_conf: float = 0.0
    box: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    contour: Optional[np.ndarray] = None
    rotation_deg: float = 0.0
    view_elev_deg: float = 0.0
    calibration: Optional[cal.Calibration] = None
    measurements: list = field(default_factory=list)
    ratios: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    annotated: Optional[np.ndarray] = None
    panels: Optional[np.ndarray] = None


def _to_orig(Minv, x, y):
    p = Minv @ np.array([x, y, 1.0])
    return float(p[0]), float(p[1])


def measure_image(image_bgr, calibration="auto", datum=DEFAULT_DATUM,
                  fixed_px_per_mm=None, fixed_ref_width=None, aruco_mm=None,
                  model_path=str(DEFAULT_MODEL), annotate=True) -> Result:
    h, w = image_bgr.shape[:2]
    res = Result(ok=False, image_size=(w, h))

    # 1. Detection
    mask, conf, box = detect_flask(image_bgr, model_path)
    if mask is None:
        res.message = "No flask detected."
        return res
    res.mask, res.detection_conf, res.box = mask, conf, box
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    res.contour = max(cnts, key=cv2.contourArea)

    # 2-4. Alignment, edge refinement, features
    af = align_flask(image_bgr, mask)
    pf = extract_features(af)
    res.rotation_deg = float(((af.angle_deg + 180) % 360) - 180)
    res.view_elev_deg = pf.view_elev_deg
    Minv = af.Minv

    def row_pts(r):
        return (_to_orig(Minv, pf.left[r], r), _to_orig(Minv, pf.right[r], r))

    neck_r = (pf.neck_rows[0] + pf.neck_rows[1]) // 2
    geo = {
        "rim_od": (pf.rim_od_px, *row_pts(pf.rim_row)),
        "neck_od": (pf.neck_od_px, *row_pts(neck_r)),
        "body_od": (pf.body_od_px, *row_pts(pf.body_row)),
        "height": (pf.height_px, _to_orig(Minv, pf.axis_x, pf.top),
                   _to_orig(Minv, pf.axis_x, pf.bottom)),
    }
    feature_px = {k: v[0] for k, v in geo.items()}
    D = feature_px["body_od"]
    res.ratios = {"height/body": feature_px["height"] / D, "rim/body": feature_px["rim_od"] / D,
                  "neck/body": feature_px["neck_od"] / D}

    # 5. Calibration
    c = None
    tried = []
    order = {"auto": ["aruco", "ruler", "fixed", "datum"]}.get(calibration, [calibration])
    for mode in order:
        if mode == "aruco" and aruco_mm:
            c = cal.aruco_calibration(image_bgr, aruco_mm)
        elif mode == "ruler":
            c = cal.ruler_calibration(image_bgr, mask)
        elif mode == "fixed" and fixed_px_per_mm and fixed_ref_width:
            c = cal.fixed_calibration(w, fixed_px_per_mm, fixed_ref_width)
        elif mode == "datum":
            c = cal.datum_calibration(feature_px, datum)
        tried.append(mode)
        if c is not None:
            break
    if c is None:
        res.message = f"Calibration failed (tried: {', '.join(tried)})."
        return res
    res.calibration = c
    if calibration == "auto" and c.mode == "datum":
        res.warnings.append("No ruler/marker found: fell back to RELATIVE (drawing-datum) calibration.")

    # 6. Dimensions + reliability flags
    clip = af.border_clipped
    for key in FEATURE_ORDER:
        px, p1, p2 = geo[key]
        spec = DIMENSIONS[key]
        notes, reliable = [], True
        if key == "height":
            mm = c.length_mm(p1, p2)
            scale = px / mm if mm > 0 else c.px_per_mm
            if clip.get("rim") or clip.get("base"):
                reliable = False
                notes.append("flask cut off by image border")
            if pf.view_elev_deg > 15:
                notes.append(f"camera elevation ~{pf.view_elev_deg:.0f} deg (rough): rim/base ellipses add height")
        else:
            xm, ym = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            scale = c.scale_at(xm, ym)
            mm = px / scale
            if c.ruler is not None and c.ruler.orientation == "vertical":
                lo, hi = c.ruler.local[0][0] - 64, c.ruler.local[-1][0] + 64
                gap = max(lo - ym, ym - hi, 0) / c.px_per_mm
                if gap > 10:
                    notes.append(f"perspective gradient extrapolated {gap:.0f} mm beyond the ruler reading")
            region = {"rim_od": "rim", "neck_od": "neck", "body_od": "body"}[key]
            if pf.edge_ok_frac.get(region, 1) < 0.5:
                notes.append("weak edge contrast: YOLO boundary used (+-2 px)")
                if key != "body_od":
                    reliable = False
            if key == "body_od" and clip.get("base"):
                reliable = False
                notes.append("base cut off by image border")
            if key == "rim_od" and clip.get("rim"):
                reliable = False
                notes.append("rim cut off by image border")
        if c.mode == "datum" and key == datum:
            notes.insert(0, "DATUM (assumed nominal)")
        res.measurements.append(Measurement(key, spec.label, spec.nominal_mm, float(px),
                                            float(scale), float(mm), reliable,
                                            "; ".join(notes), p1, p2))
    if abs(res.rotation_deg) > 5:
        res.warnings.append(f"Flask rotated {res.rotation_deg:.1f} deg in the image plane (corrected). "
                            "Out-of-plane tilt cannot be corrected and foreshortens the height.")
    res.warnings.extend(c.notes)
    res.ok = True
    if annotate:
        from .annotate import annotate_result, make_panels
        res.annotated = annotate_result(image_bgr, res)
        res.panels = make_panels(image_bgr, res)
    return res


def result_rows(res: Result, image_name: str = ""):
    """Flat rows for CSV/Excel export."""
    rows = []
    c = res.calibration
    for m in res.measurements:
        rows.append({
            "image": image_name,
            "width_px": res.image_size[0], "height_px": res.image_size[1],
            "detection_conf": round(res.detection_conf, 3),
            "calibration": c.mode if c else "",
            "absolute_scale": c.absolute if c else "",
            "px_per_mm_mean": round(c.px_per_mm, 4) if c else "",
            "ruler_trend_pct_per_100mm": round(c.ruler.trend_pct_per_100mm, 2) if c and c.ruler else "",
            "dimension": m.label, "key": m.key,
            "pixels": round(m.pixels, 2),
            "px_per_mm_used": round(m.px_per_mm, 4),
            "drawing_mm": m.nominal_mm,
            "measured_mm": round(m.measured_mm, 2),
            "abs_error_mm": round(m.abs_error_mm, 2),
            "error_pct": round(m.error_pct, 2),
            "reliable": m.reliable,
            "note": m.note,
        })
    return rows
