"""Pixel-to-millimetre calibration strategies.

Pinhole-camera background
-------------------------
A point at depth Z (distance from the camera along the optical axis) projects
with magnification  m = f / Z  (f = focal length in pixels).  A length L lying
in a plane at depth Z, parallel to the sensor, spans  l = L * f / Z  pixels, so

        scale  s = l / L = f / Z     [px / mm]

and  L = l / s.  s depends on Z, i.e. on camera distance, zoom and sensor
resolution, so it is different for every photograph and must be measured in
each one.  Resizing an image by a factor r multiplies s by r.

If the camera is pitched, Z varies along the object and so does s: the part of
the flask nearer the camera is magnified more.  A ruler standing beside the
flask records this as a linear change of its tick period along its length,
s(y) = s0 + k (y - y0).  A vertical distance is then the integral

        L = integral dy / s(y) = ln( s(y2) / s(y1) ) / k

and a horizontal width at row y is  l / s(y).

Strategies
----------
* RulerCalibration - absolute. Auto-detected metric ruler, with perspective
  gradient for vertical rulers. Assumes the ruler is at the flask's depth.
* ArucoCalibration - absolute. Square marker of known side length; the
  recommended production reference (place it at the flask's axis plane).
* ChArUco (charuco.py) - absolute. Printed board under the flask plus a calibrated
  camera; fits the flask in 3-D, so camera tilt and perspective are corrected.
* FixedCalibration - absolute only for a fixed rig (same camera, distance,
  zoom). Stores s at a reference image width and rescales by width ratio.
* DatumCalibration - relative. Assumes one drawing dimension is exactly
  nominal and scales everything else from it. It cannot detect a size error
  of the datum itself; it measures shape conformance, not absolute size.
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .ruler import RulerScale, estimate_ruler_scale
from .spec import DIMENSIONS


@dataclass
class Calibration:
    mode: str
    absolute: bool                  # True if the scale comes from an independent reference
    px_per_mm: float                # representative scale (mean)
    description: str
    ruler: Optional[RulerScale] = None
    marker_corners: Optional[np.ndarray] = None
    flask_fit: Optional[object] = None      # charuco.FlaskFit
    board_corners: Optional[np.ndarray] = None
    notes: list = field(default_factory=list)

    def scale_at(self, x: float, y: float) -> float:
        if self.ruler is not None and self.ruler.orientation == "vertical":
            return self.ruler.scale_at(y)
        return self.px_per_mm

    def width_mm(self, width_px: float, x: float, y: float) -> float:
        return width_px / self.scale_at(x, y)

    def length_mm(self, p1, p2) -> float:
        """Length between two original-image points, with the vertical perspective
        gradient integrated when a vertical ruler is available."""
        (x1, y1), (x2, y2) = p1, p2
        if self.ruler is not None and self.ruler.orientation == "vertical":
            dy_mm = self.ruler.mm_between(y1, y2)
            dx_mm = abs(x2 - x1) / self.ruler.scale_at((y1 + y2) / 2)
            return float(np.hypot(dx_mm, dy_mm))
        return float(np.hypot(x2 - x1, y2 - y1) / self.px_per_mm)


def ruler_calibration(image_bgr, flask_mask) -> Optional[Calibration]:
    r = estimate_ruler_scale(image_bgr, flask_mask)
    if r is None:
        return None
    notes = ["Assumes the ruler is at the same camera distance as the flask axis."]
    if r.orientation == "vertical":
        desc = (f"Ruler (vertical, {r.length_mm:.0f} mm read): s = {r.px_per_mm:.3f} px/mm, "
                f"perspective gradient {r.trend_pct_per_100mm:+.1f} %/100 mm applied")
    else:
        desc = (f"Ruler (horizontal, {r.length_mm:.0f} mm read): s = {r.px_per_mm:.3f} px/mm "
                f"(no vertical gradient available)")
        notes.append("Horizontal ruler gives no vertical perspective information.")
    return Calibration("ruler", True, r.px_per_mm, desc, ruler=r, notes=notes)


def aruco_calibration(image_bgr, marker_mm: float,
                      dictionary=cv2.aruco.DICT_4X4_50) -> Optional[Calibration]:
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None or len(corners) == 0:
        return None
    c = corners[0].reshape(4, 2)
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    s = float(np.mean(sides)) / marker_mm
    skew = (max(sides) - min(sides)) / np.mean(sides)
    notes = ["Assumes the marker is at the same camera distance as the flask axis."]
    if skew > 0.03:
        notes.append(f"Marker sides differ by {100 * skew:.1f} % - camera not square to marker.")
    return Calibration("aruco", True, s, f"ArUco marker {marker_mm:g} mm: s = {s:.3f} px/mm",
                       marker_corners=c, notes=notes)


def fixed_calibration(image_width: int, px_per_mm_ref: float, ref_width: int) -> Calibration:
    s = px_per_mm_ref * image_width / ref_width
    return Calibration("fixed", True, s,
                       f"Fixed rig: {px_per_mm_ref:.3f} px/mm at {ref_width} px width "
                       f"-> {s:.3f} px/mm at {image_width} px",
                       notes=["Valid only for the same camera, distance and zoom as the rig calibration."])


def datum_calibration(feature_px: dict, datum: str = "body_od") -> Calibration:
    nominal = DIMENSIONS[datum].nominal_mm
    s = feature_px[datum] / nominal
    return Calibration("datum", False, s,
                       f"Datum '{DIMENSIONS[datum].label}' assumed = {nominal:g} mm: s = {s:.3f} px/mm",
                       notes=[f"RELATIVE measurement: {DIMENSIONS[datum].label} is assumed nominal, "
                              "so its error is 0 by construction and absolute size is not verified."])
