"""Compare measurements with the drawing's tolerances.

PASS        measured, trustworthy, and inside nominal -minus / +plus
FAIL        measured, trustworthy, and outside
UNVERIFIED  no decision is possible: the scale is relative (drawing datum), the
            measurement is flagged unreliable, it contains a known error larger than
            the tolerance, or no tolerance is defined
"""

import json
import math
from pathlib import Path

from .spec import DIMENSIONS

PASS, FAIL, UNVERIFIED = "PASS", "FAIL", "UNVERIFIED"
TOLERANCE_FILE = Path(__file__).resolve().parent / "tolerances.json"


def load_tolerances(path=TOLERANCE_FILE) -> dict:
    """{dimension key: (minus, plus)} in mm, both as positive numbers."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: check_tolerance(k, data[k]["minus"], data[k]["plus"]) for k in DIMENSIONS if k in data}


def save_tolerances(tolerances: dict, path=TOLERANCE_FILE):
    """Write the values back, keeping the file's other entries (such as the comment)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"unit": "mm"}
    for k, (minus, plus) in tolerances.items():
        minus, plus = check_tolerance(k, minus, plus)
        data[k] = {"minus": minus, "plus": plus}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def check_tolerance(key, minus, plus):
    try:
        minus, plus = float(minus), float(plus)
    except (TypeError, ValueError):
        raise ValueError(f"Tolerance for {key} must be a number.") from None
    if not (math.isfinite(minus) and math.isfinite(plus)) or minus < 0 or plus < 0:
        raise ValueError(f"Tolerance for {key} must be zero or positive (given: -{minus} / +{plus}).")
    return minus, plus


def judge(m, calibration, tolerances):
    """Return (verdict, reason) for one Measurement."""
    tol = tolerances.get(m.key)
    if tol is None:
        return UNVERIFIED, "no tolerance defined"
    if calibration is None or not calibration.absolute:
        return UNVERIFIED, "relative scale: absolute size not measured"
    if not m.reliable:
        return UNVERIFIED, m.note or "measurement unreliable"
    if not math.isfinite(m.measured_mm):
        return UNVERIFIED, "no valid measurement"
    minus, plus = tol
    if abs(m.bias_mm) > min(minus, plus):
        return UNVERIFIED, (f"camera looks down on the flask, which adds up to about {m.bias_mm:.0f} mm; "
                            "use ChArUco mode for a tilt-corrected value")
    err = m.measured_mm - m.nominal_mm
    limits = f"{m.nominal_mm:g} -{minus:g}/+{plus:g} mm"
    if -minus - 1e-9 <= err <= plus + 1e-9:
        return PASS, f"{err:+.2f} mm, within {limits}"
    return FAIL, f"{err:+.2f} mm, outside {limits}"


def judge_all(result, tolerances) -> dict:
    return {m.key: judge(m, result.calibration, tolerances) for m in result.measurements}


def overall(verdicts) -> str:
    """One verdict for the flask: any FAIL fails it, and PASS needs every dimension to pass."""
    v = [x[0] if isinstance(x, tuple) else x for x in verdicts]
    if FAIL in v:
        return FAIL
    return PASS if v and all(x == PASS for x in v) else UNVERIFIED
