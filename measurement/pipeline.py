"""End-to-end measurement of one photograph.

    image -> YOLO mask -> axis alignment -> sub-pixel edges -> pixel features
          -> calibration (ruler / ArUco / fixed rig / drawing datum) -> mm
          -> comparison with the engineering drawing -> annotated image

With a ChArUco board and a calibrated camera the middle steps are replaced by:
    undistort -> YOLO mask -> board pose -> sub-pixel outline -> 3-D flask fit -> mm
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import calibration as cal
from . import charuco
from .detect import DEFAULT_MODEL, detect_flask
from .geometry import align_flask, extract_features, repair_mask
from .spec import DEFAULT_DATUM, DIMENSIONS
from .verify import judge, load_tolerances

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
    bias_mm: float = 0.0    # known overstatement that could not be corrected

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
    image: Optional[np.ndarray] = None      # the photo measured (undistorted in ChArUco mode)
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


# A mask this uneven about its axis is not the outline of an upright flask
MAX_ASYMMETRY = 0.10


def _detect(image_bgr, model_path, res):
    """Detect the flask, repair the mask, and fill in `res`. Returns the MaskRepair or None."""
    mask, conf, box = detect_flask(image_bgr, model_path)
    if mask is None:
        res.message = "No flask detected."
        return None
    rep = repair_mask(image_bgr, mask)
    res.mask, res.detection_conf, res.box = rep.mask, conf, box
    cnts, _ = cv2.findContours(rep.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    res.contour = max(cnts, key=cv2.contourArea)
    if rep.leak_frac:
        res.warnings.append(f"YOLO's outline ran into the background over {100 * rep.leak_frac:.0f} % of the "
                            "height; it was cut back using the flask's symmetry. Check the contour.")
    if rep.asym_frac > MAX_ASYMMETRY:
        res.warnings.append("The outline is not symmetric: flask tilted towards or away from the camera, "
                            "cropped, or wrongly segmented. Results are marked unreliable.")
    return rep


def _measure_charuco(image_bgr, camera, heel_ratio, model_path) -> Result:
    """Tilt-corrected 3-D measurement; res.ok is False (with the reason) if it cannot be done."""
    h, w = image_bgr.shape[:2]
    res = Result(ok=False, image_size=(w, h))
    if camera is None:
        res.message = ("ChArUco mode needs a camera calibration. Photograph the empty board about 15 times "
                       "and run: python charuco_tool.py calibrate <folder>")
        return res
    try:
        image, K = charuco.undistort(image_bgr, camera)
        rep = _detect(image, model_path, res)
        if rep is None:
            return res
        det = charuco.detect_board_around(image, res.mask)
        if det is None:
            res.message = "ChArUco board not found beside the flask."
            return res
        pose = charuco.board_pose(det, K)
        gray, ink = charuco.remove_board(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), pose, res.mask)
        points, weights, clipped = charuco.silhouette_points(gray, res.mask, ink)
        fit = charuco.fit_flask(points, weights, pose, heel_ratio)
    except charuco.CharucoError as e:
        res.message = str(e)
        return res
    res.image = image
    res.view_elev_deg = fit.elevation_deg
    problems = charuco.fit_problems(fit, (w, h))

    axis = fit.pose.project([[*fit.axis_xy, 0.0], [*fit.axis_xy, fit.height]])
    base, top = tuple(map(float, axis[0])), tuple(map(float, axis[1]))
    res.rotation_deg = float(np.degrees(np.arctan2(top[0] - base[0], base[1] - top[1])))
    geo = {"height": (fit.height, top, base),
           "rim_od": (fit.rim_od, *fit.diameter_ends(fit.rim_z, fit.rim_od / 2)),
           "neck_od": (fit.neck_od, *fit.diameter_ends(fit.neck_z, fit.neck_od / 2)),
           "body_od": (fit.body_od, *fit.diameter_ends(fit.body_z, fit.body_od / 2))}
    for key in FEATURE_ORDER:
        mm, p1, p2 = geo[key]
        px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        notes = list(problems[key])
        if clipped:
            notes.append("flask cut off by image border")
        if rep.asym_frac > MAX_ASYMMETRY:
            notes.append("outline not symmetric")
        spec = DIMENSIONS[key]
        res.measurements.append(Measurement(key, spec.label, spec.nominal_mm, px, px / mm, float(mm),
                                            not notes, "; ".join(notes), p1, p2))
    res.ratios = {"height/body": fit.height / fit.body_od, "rim/body": fit.rim_od / fit.body_od,
                  "neck/body": fit.neck_od / fit.body_od}
    s = res.measurements[FEATURE_ORDER.index("body_od")].px_per_mm
    res.calibration = cal.Calibration(
        "charuco", True, s,
        f"ChArUco board ({pose.n_corners} corners, {pose.rms_px:.2f} px): camera {fit.elevation_deg:.0f} deg above "
        f"the flask, {np.linalg.norm(pose.center - [*fit.axis_xy, fit.height / 2]):.0f} mm away; "
        f"3-D fit {fit.rms_mm:.2f} mm RMS, tilt corrected",
        flask_fit=fit, board_corners=det.corners,
        notes=[f"Assumes the heel (circle touching the board) is {heel_ratio:g} x the body diameter."])
    res.warnings.extend(res.calibration.notes)
    res.ok = True
    return res


def measure_image(image_bgr, calibration="auto", datum=DEFAULT_DATUM,
                  fixed_px_per_mm=None, fixed_ref_width=None, aruco_mm=None,
                  model_path=str(DEFAULT_MODEL), annotate=True, camera=None,
                  heel_ratio=charuco.HEEL_RATIO) -> Result:
    h, w = image_bgr.shape[:2]
    res = Result(ok=False, image_size=(w, h), image=image_bgr)

    # ChArUco replaces everything below; in auto mode only if a board is in the photo
    if calibration == "charuco" or (calibration == "auto" and charuco.board_visible(image_bgr)):
        ch = _measure_charuco(image_bgr, camera, heel_ratio, model_path)
        if ch.ok or calibration == "charuco":
            return _annotate(ch) if ch.ok and annotate else ch
        res.warnings.append(f"ChArUco board seen but not used: {ch.message}")

    # 1. Detection
    rep = _detect(image_bgr, model_path, res)
    if rep is None:
        return res
    mask = res.mask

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
        bias = 0.0
        if key == "height":
            # Seen from above, the far edge of the rim and the near edge of the base both
            # add to the height. They show as the bulge (sagitta) of the two ends. The base
            # counts even when the rim looks level: a close camera at rim height looks
            # steeply down on it. The base arc was fitted with 0.75 of the body radius as
            # its half-width; same curvature at the heel's real radius is (0.95/0.75)^2 as deep.
            bias = (pf.rim_sagitta_px / c.scale_at(*p1)
                    + pf.base_sagitta_px * (charuco.HEEL_RATIO / 0.75) ** 2 / c.scale_at(*p2))
        if rep.asym_frac > MAX_ASYMMETRY:
            reliable = False
            notes.append("outline not symmetric")
        elif rep.body_hit and key == "body_od":
            reliable = False
            notes.append("background leaked into the mask here")
        if c.mode == "datum" and key == datum:
            notes.insert(0, "DATUM (assumed nominal)")
        res.measurements.append(Measurement(key, spec.label, spec.nominal_mm, float(px),
                                            float(scale), float(mm), reliable,
                                            "; ".join(notes), p1, p2, float(bias)))
    if abs(res.rotation_deg) > 5:
        res.warnings.append(f"Flask rotated {res.rotation_deg:.1f} deg in the image plane (corrected). "
                            "Out-of-plane tilt cannot be corrected and foreshortens the height.")
    res.warnings.extend(c.notes)
    res.ok = True
    return _annotate(res) if annotate else res


def _annotate(res: Result) -> Result:
    from .annotate import annotate_result, make_panels
    res.annotated = annotate_result(res.image, res)
    res.panels = make_panels(res.image, res)
    return res


def result_rows(res: Result, image_name: str = "", tolerances=None):
    """Flat rows for CSV/Excel export. `tolerances` defaults to tolerances.json."""
    rows = []
    c = res.calibration
    tolerances = load_tolerances() if tolerances is None else tolerances
    for m in res.measurements:
        verdict, reason = judge(m, c, tolerances)
        tol = tolerances.get(m.key)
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
            "tolerance_minus_mm": tol[0] if tol else "",
            "tolerance_plus_mm": tol[1] if tol else "",
            "verdict": verdict,
            "verdict_reason": reason,
            "reliable": m.reliable,
            "note": m.note,
        })
    return rows
