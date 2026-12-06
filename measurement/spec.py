"""Ground-truth dimensions taken from the engineering drawing (250 ml Erlenmeyer flask).

Drawing callouts (all external, in mm):
    * Overall height ............. 140   (base to top of rim)
    * Rim (lip) outer diameter ... 42    ("42 mm ø ext.")
    * Neck outer diameter ........ 34    ("34 mm ø ext.")
    * Body maximum diameter ...... 85    ("85 mm ø", widest point near the base)
    * Minimum wall thickness ..... 0.9   (not measurable from a silhouette photo)

The drawing itself is NOT to scale (e.g. its 42 mm rim spans ~152 px while its
85 mm body spans ~363 px, ratio 0.42 vs 0.49 expected), so only the numeric
callouts are used, never pixel distances on the drawing.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Dimension:
    key: str
    label: str
    nominal_mm: float
    kind: str  # "diameter" or "length"


DIMENSIONS = {
    "height": Dimension("height", "Overall height", 140.0, "length"),
    "rim_od": Dimension("rim_od", "Rim outer diameter", 42.0, "diameter"),
    "neck_od": Dimension("neck_od", "Neck outer diameter", 34.0, "diameter"),
    "body_od": Dimension("body_od", "Body max outer diameter", 85.0, "diameter"),
}

MIN_WALL_THICKNESS_MM = 0.9

# Dimension used as the in-image scale datum by default. The body diameter is the
# largest horizontal feature (smallest relative pixel error) and, being a width,
# is not foreshortened by camera elevation.
DEFAULT_DATUM = "body_od"
