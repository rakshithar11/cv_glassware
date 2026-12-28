# Flask dimensional measurement: YOLO segmentation + pixel-to-mm calibration

The specimen is a **250 ml Erlenmeyer flask** (not a test tube). The engineering drawing gives
overall height 140 mm, rim OD 42 mm, neck OD 34 mm, body max OD 85 mm and minimum wall 0.9 mm.

## 1. Findings from the provided files

| Item | Finding |
|---|---|
| YOLO model | `runs/glassware/expanded_54/weights/best.pt`. YOLO11n-seg, 2.86 M params, 1 class `flask`, trained on 54 images (val mask mAP50-95 ≈ 0.94). Reused as is, no retraining. |
| Detection | Flask found in every reference photo (conf 0.82–0.98). Masks are tight but YOLO's 640 px mask resolution leaves ±2–3 px boundary error, so edges are refined with OpenCV. |
| Photos | ~150 images, 678–1332 px wide × 1191–1600 px tall, morning and night, front / side / tilted, close / medium / far. Rulers appear only in `measurement_ref/*` (vertical) and `night_with_metadata/ref_calib` (horizontal). The dataset README notes the morning sets have no calibration reference. |
| Drawing | **Not to scale**: its 42 mm rim spans 152 px and its 85 mm body 363 px (ratio 0.42 vs 0.49), so only the numeric callouts are used. |
| Not measurable | **Inner diameter / wall thickness.** Refraction in the glass wall puts the apparent bore at about n·r_inner ≈ 1.47 × 16 mm, which is larger than the 17 mm outer radius, so the inner wall is optically hidden behind the outer silhouette. The dark band near the edge is total internal reflection, not the wall. Measuring wall thickness needs a section, a caliper or a different technique. |

## 2. Pipeline (`measurement/`)

1. `detect.py`: YOLO mask at full resolution; largest component only; holes filled.
2. `geometry.py`
   * **Axis alignment.** PCA of the mask, refined until the per-row midpoints are vertical, then flipped so the narrow end (rim) is on top. Handles any in-plane rotation (validated on the 24 tilted photos).
   * **Sub-pixel edges.** Seeded at the strongest outward gradient within ±6 px of the YOLO boundary, then placed at the **half-level crossing** between the background level and the wall minimum. Unlike the gradient peak, this point does not shift with blur or with the width of the dark wall band.
   * **Symmetry constraint.** The axis is fitted through rows where both edges are sharp. Where the halves disagree (the mask leaked into a shadow or a dark object), the smaller half is used, because a leak can only widen the mask.
   * **Features.** Rim = widest row in the top 10 %. Neck = median width of the cylindrical run (≤ 1.5 % above the minimum) in rows 6–40 %. Body = widest row in the bottom 40 %. Height = rim top to base bottom along the axis.
3. `ruler.py`: automatic metric-ruler reader (see §3).
4. `calibration.py`: ruler, ArUco, fixed-rig and drawing-datum strategies.
5. `pipeline.py` / `annotate.py`: mm values, reliability flags, drawing comparison, annotated image and 4-panel figure.

## 3. Calibration mathematics

**Pinhole camera.** A length L in a plane at depth Z, parallel to the sensor, images to
l = L·f/Z pixels. The scale is therefore

  s = l / L = f / Z  [px/mm],  so  L = l / s.

s changes with camera distance, zoom and resolution, so **it must be measured in each photo**. One
global ratio is wrong: s ranged from 3.2 to 7.8 px/mm across the reference set. Resizing an image
by r multiplies s by r. Because l and s scale together, mm results are resolution-invariant
(verified in `tests/`).

**Perspective (camera pitch).** When the camera looks down, the top of the scene is nearer the
camera and is magnified more. The rulers record this directly: their tick period changes linearly
along their length, by −6 to −17 % per 100 mm in these photos. The model is

  s(y) = s0 + k·(y − y0)

fitted to local tick periods measured every 32 px (RMS fit residual 0.05–0.6 %). Then:

* width at row y: W = w_px / s(y)
* vertical distance: L = ∫ dy / s(y) = ln(s(y2)/s(y1)) / k

**Ruler reading.** The intensity profile along a strip of ticks is periodic with period = px/mm.
It is measured with a zero-padded FFT and parabolic peak interpolation, which resolves ~0.05 % over
70–170 mm of ruler. False rulers are rejected by:

* metric-vs-inch tick hierarchy (long ticks every 5 and 10 periods versus every 2, 4, 8 and 16),
* tick contrast (real ticks 7.8–27 grey levels RMS; screen moiré 0.7–3.5),
* the period being 2-D or present on both sides of the strip (a texture rather than a ruler),
* fit residual and trend limits.

All 41 accepted detections were visually checked against the photos.

**Key assumption.** A ruler gives the scale *in its own plane*. It is valid for the flask only if
the ruler is at the same distance from the camera as the flask's axis. Nothing in a single photo
can verify this.

**Drawing-datum mode (relative).** s = (pixels of one feature) / (its drawing value). This
measures *shape conformance only*: the datum's own error is 0 by construction.

## 4. Validation results (`measure_references.py` → `measurement_outputs/`)

### 4a. Scale-free shape test (no calibration at all)

Within one photo, ratios of pixel lengths do not depend on scale.

| Ratio | Drawing | Photos (n = 99) | Level-camera photos N_CAL_001/002 |
|---|---|---|---|
| height / body | 1.647 | 2.03 ± 0.08 | 1.87–1.91 |
| rim / body | 0.494 | 0.59 ± 0.04 | 0.53–0.55 |
| neck / body | 0.400 | 0.445 ± 0.02 | 0.41 |

The ratios are consistent across every capture set and disagree with the drawing. Part of the
rim/body excess comes from camera pitch (the rim is nearer the camera). The height/body excess
persists even in near-level shots.

### 4b. Absolute, vertical-ruler calibration with perspective correction (32–34 images)

| Dimension | Drawing (mm) | Measured (mm) | Std (mm) | Abs. error (mm) | Error (%) | Verdict |
|---|---|---|---|---|---|---|
| Neck OD | 34 | 33.9 | 1.6 | −0.1 | −0.3 | **Accurate** |
| Body max OD | 85 | 86.3 | 3.1 | +1.3 | +1.5 | **Accurate** (larger spread: base edge often against a dark background) |
| Rim OD | 42 | 43.4 | 2.0 | +1.4 | +3.4 | **Acceptable** (stand/night sets −0.2 to +0.7 %; handheld +7 %) |
| Overall height | 140 | 162.9 | 5.2 | +22.9 | +16.4 | **Not validated**, see below |

Per set (each set spans different zoom levels): stand rim 42.3 / neck 33.6 / body 85.9 mm;
night rim 41.9 / neck 32.7 / body 88.5 mm; handheld rim 45.0 / neck 34.8 / body 85.1 mm.

**Height is unreliable from these photos.** Two effects add to it:
1. *Viewpoint.* Seen from above, the silhouette top is the far edge of the rim ellipse and the
   bottom is the near edge of the base ellipse. That adds ≈ (R_rim + R_base)·sin θ; at
   θ ≈ 10–15° this is +10 to +15 mm.
2. *Specimen vs drawing.* The scale-free height/body ratio is about 1.9 even in near-level shots,
   against 1.647 on the drawing.

These photos cannot separate the two. **Check the specimen's real height with a caliper or ruler**
before treating +16 % as a defect.

**Horizontal ruler set (N_CAL): unreliable.** Only 001/002 have no perspective trend (rim 42.0–42.5,
neck 30.7–31.7, body 77.8–78.8 mm). In the others the ruler leans against the screen *behind* the
flask: its period changes 8–14 % per 100 mm horizontally and the flask comes out 10–40 % too
large. This is the depth assumption failing, as predicted.

### 4c. Drawing-datum mode shows why the drawing alone cannot calibrate this specimen

| Datum assumed | Height | Rim | Neck | Body |
|---|---|---|---|---|
| Body = 85 | +23 % | +21 % | +10 % | 0 (assumed) |
| Rim = 42 | +3 % | 0 (assumed) | −9 % | −16 % |
| Neck = 34 | +11 % | +8 % | 0 (assumed) | −10 % |

Whichever dimension is assumed, the others "fail" by 10–20 %. A single-image self-calibration from
the drawing is therefore not a measurement of this flask, only a shape comparison.

### 4d. Synthetic ground truth (`tests/test_synthetic.py`)

A flask rendered with the exact drawing dimensions plus a mm ruler, at 4.2–7.3 px/mm and rotations
of −7° to +12°, is recovered within **0.8 %** on every dimension, and the result is unchanged when
the image is downscaled. Run with `.venv-measure/Scripts/python.exe -m pytest tests -q`.

## 5. Can each photo be calibrated independently?

* **Photos with a vertical ruler beside the flask: yes, absolutely.** Accuracy is about ±1–2 mm on
  diameters, assuming the ruler and flask are at the same depth.
* **Photos without a reference (all morning/night controlled, distance and tilted sets): no**
  absolute measurement is possible. One photo cannot tell a small flask nearby from a large one far
  away (scale ambiguity). Only relative (datum) shape checks are valid.

**What is needed for reliable absolute measurement of new photos:**
1. A reference **in the flask's axis plane**: an ArUco marker (supported, `aruco` mode) or a ruler
   standing directly behind the axis, not against the backlight screen.
2. Camera **level with the flask's mid-height**, as far away as possible with zoom (≥ 1 m), to
   minimise ellipse and pitch effects on height.
3. For production use, a **fixed rig** (camera on a stand, flask on a marked spot). Calibrate once
   with a ruler or marker photo, then every later photo from that rig is measured automatically:
   the app's "Save as rig calibration" stores s and rescales it for any image resolution.
4. A caliper check of one specimen, to settle the height discrepancy.

## 6. Running

```powershell
# one-time environment (the tracked .venv points at another machine's Python)
python -m venv .venv-measure
.venv-measure\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-measure\Scripts\python.exe -m pip install -r requirements.txt

# validation over every reference photo -> measurement_outputs/
.venv-measure\Scripts\python.exe measure_references.py

# app (upload tab + live camera tab), or just run_app.bat
.venv-measure\Scripts\python.exe -m streamlit run app.py
```

On macOS / Linux use `.venv-measure/bin/python` in place of `.venv-measure\Scripts\python.exe`.

**Live camera tab.** Install *IP Webcam* on an Android phone, tap *Start server*, and enter
the address it shows (e.g. `http://192.168.1.5:8080`; with a login,
`http://user:pass@192.168.1.5:8080`). Set the `IPCAM_URL` environment variable to change the
default address. `https://` addresses work too; the app's self-signed certificate is not verified.
The app polls `/shot.jpg`, runs the same pipeline on
each frame and overlays the result (about 1.6 s/frame on CPU). *Capture & measure* freezes a
frame and gives it the full report and export, same as an uploaded photo. With the phone on a
fixed stand, measure one frame with a ruler/marker, *Save as rig calibration*, then switch to
*Fixed rig* to measure later frames without a ruler.

Outputs per photo: `measurement_outputs/panels/*` (original | YOLO detection | contour | measured)
and `annotated/*` (measurement lines, pixel lengths, px/mm used, mm values, drawing comparison).
Tables: `measurements.csv` / `.xlsx`, `shape_ratios.csv`, `validation_summary.md`.
