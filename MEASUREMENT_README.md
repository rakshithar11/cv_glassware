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
   * **Mask repair.** YOLO sometimes adds screen moiré or background to the flask (a strip above the rim is common when the flask fills the frame). The axis is fitted to the largest consistent set of rows, and a side that breaks the symmetry is cut back, but only where the photo shows a stronger edge at the mirrored position. Otherwise the mask is kept and the result is flagged unreliable.
   * **Axis alignment.** PCA of the mask, refined until the per-row midpoints are vertical, then flipped so the narrow end (rim) is on top. Handles any in-plane rotation (validated on the 24 tilted photos).
   * **Sub-pixel edges.** Seeded at the strongest outward gradient within ±6 px of the YOLO boundary, then placed at the **half-level crossing** between the background level and the wall minimum. Unlike the gradient peak, this point does not shift with blur or with the width of the dark wall band.
   * **Symmetry constraint.** The axis is fitted through rows where both edges are sharp. Where the halves disagree (the mask leaked into a shadow or a dark object), the smaller half is used, because a leak can only widen the mask.
   * **Features.** Rim = widest row in the top 10 %. Neck = median width of the cylindrical run (≤ 1.5 % above the minimum) in rows 6–40 %. Body = widest row in the bottom 40 %. Height = rim top to base bottom along the axis.
3. `ruler.py`: automatic metric-ruler reader (see §3).
4. `calibration.py`: ruler, ArUco, fixed-rig and drawing-datum strategies.
5. `charuco.py`: printed board, camera calibration, board pose and tilt-corrected 3-D fit (see §7).
6. `verify.py` / `tolerances.json`: PASS / FAIL / UNVERIFIED against the drawing (see §8).
7. `pipeline.py` / `annotate.py`: mm values, reliability flags, drawing comparison, annotated image and 4-panel figure.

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

* metric-vs-inch tick hierarchy (long ticks every 5 and 10 periods versus every 2, 4, 8 and 16), searched within 7 mm of the tick strip,
* tick contrast (real ticks 7.8–27 grey levels RMS; screen moiré 0.7–3.5),
* the period being 2-D or present on both sides of the strip (a texture rather than a ruler). For strong printed ticks (over 20 grey levels RMS) only texture at the ruler itself counts, not moiré elsewhere on the screen,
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

| Ratio | Drawing | Photos (n = 97) | Level-camera photos N_CAL_001/002 |
|---|---|---|---|
| height / body | 1.647 | 2.02 ± 0.07 | 1.87–1.90 |
| rim / body | 0.494 | 0.59 ± 0.03 | 0.53–0.55 |
| neck / body | 0.400 | 0.44 ± 0.02 | 0.39–0.40 |

The ratios are consistent across every capture set and disagree with the drawing. Part of the
rim/body excess comes from camera pitch (the rim is nearer the camera). The height/body excess
persists even in near-level shots.

### 4b. Absolute, vertical-ruler calibration with perspective correction (34–37 images)

| Dimension | Drawing (mm) | Measured (mm) | Std (mm) | Abs. error (mm) | Error (%) | Verdict |
|---|---|---|---|---|---|---|
| Neck OD | 34 | 33.9 | 1.5 | −0.1 | −0.3 | **Accurate** |
| Body max OD | 85 | 86.3 | 2.8 | +1.3 | +1.5 | **Accurate** (larger spread: base edge often against a dark background) |
| Rim OD | 42 | 43.3 | 1.9 | +1.3 | +3.1 | **Acceptable** (stand/night sets 0.0 to +0.9 %; handheld +7 %) |
| Overall height | 140 | 162.5 | 4.4 | +22.5 | +16.1 | **Not validated**, see below |

Per set (each set spans different zoom levels): stand rim 42.4 / neck 33.6 / body 86.3 mm;
night rim 42.0 / neck 32.8 / body 88.0 mm; handheld rim 45.0 / neck 34.9 / body 85.0 mm.

**Height is unreliable from these photos.** Two effects add to it:
1. *Viewpoint.* Seen from above, the silhouette top is the far edge of the rim ellipse and the
   bottom is the near edge of the base ellipse. That adds ≈ (R_rim + R_base)·sin θ; at
   θ ≈ 10–15° this is +10 to +15 mm.
2. *Specimen vs drawing.* The scale-free height/body ratio is about 1.9 even in near-level shots,
   against 1.647 on the drawing.

A level-looking rim does not rule out effect 1: a close camera at rim height still looks steeply down
at the base. These photos cannot separate the two. **Check the specimen's real height with a caliper or ruler**
before treating +16 % as a defect.

**Horizontal ruler set (N_CAL): unreliable.** Only 001/002 have no perspective trend (rim 42.0–42.5,
neck 30.7–31.7, body 77.8–78.8 mm). In the others the ruler leans against the screen *behind* the
flask: its period changes 8–14 % per 100 mm horizontally and the flask comes out 10–40 % too
large. This is the depth assumption failing, as predicted.

**Worked example: `night/WhatsApp Image 2026-11-21 at 19.00.53.jpeg`** used to read height 209 mm and
rim 76.6 mm, both "reliable". Three faults added up. (1) YOLO's mask ran into the screen moiré left of the
neck, which turned the fitted axis by 5.7° and cut the body from 743 to 622 px. (2) The ruler was rejected:
its 5 and 10 mm ticks lay outside a search band fixed in pixels, and moiré elsewhere on the screen had
the same period. (3) *Auto* then assumed that wrong body to be 85 mm, and nothing flagged the result. With mask
repair and the ruler fixes it reads rim 42.7, neck 32.9, body 84.5 mm from the ruler. Height reads 159 mm
and is UNVERIFIED, because the camera looks down on the base. Covered by `tests/test_photo_regression.py`.

### 4c. Drawing-datum mode shows why the drawing alone cannot calibrate this specimen

| Datum assumed | Height | Rim | Neck | Body |
|---|---|---|---|---|
| Body = 85 | +23 % | +20 % | +10 % | 0 (assumed) |
| Rim = 42 | +3 % | 0 (assumed) | −9 % | −16 % |
| Neck = 34 | +10 % | +8 % | 0 (assumed) | −10 % |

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

**What is needed for reliable absolute measurement of new photos:** use the ChArUco board (§7). It
is the only mode that corrects camera tilt, and so the only one that can verify the height. Without it:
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
.venv-measure\Scripts\python.exe -m pip install ultralytics opencv-python numpy scipy pandas openpyxl streamlit pytest

# validation over every reference photo -> measurement_outputs/
.venv-measure\Scripts\python.exe measure_references.py

# app (upload tab + live camera tab), or just run_app.bat
.venv-measure\Scripts\python.exe -m streamlit run app.py
```

**Live camera tab.** Install *IP Webcam* on an Android phone, tap *Start server*, and enter
the address it shows (e.g. `http://192.168.1.5:8080`; with a login,
`http://user:pass@192.168.1.5:8080`). The app polls `/shot.jpg`, runs the same pipeline on
each frame and overlays the result (about 1.6 s/frame on CPU). *Capture & measure* freezes a
frame and gives it the full report and export, same as an uploaded photo. With the phone on a
fixed stand, measure one frame with a ruler/marker, *Save as rig calibration*, then switch to
*Fixed rig* to measure later frames without a ruler.

Outputs per photo: `measurement_outputs/panels/*` (original | YOLO detection | contour | measured)
and `annotated/*` (measurement lines, pixel lengths, px/mm used, mm values, drawing comparison).
Tables: `measurements.csv` / `.xlsx`, `shape_ratios.csv`, `validation_summary.md`.

## 7. ChArUco mode: tilt-corrected measurement

A printed board lies flat and the flask stands on it. The board gives the camera's position, so the
flask can be fitted in 3-D and the camera does not have to be level.

**Board.** 7 x 5 squares, 30 mm squares, 22 mm markers, `DICT_5X5_100`, on A4 landscape.

```powershell
.venv-measure\Scripts\python.exe charuco_tool.py board                    # charuco_board.pdf
.venv-measure\Scripts\python.exe charuco_tool.py calibrate <folder>       # measurement\charuco_camera.json
```

1. **Print** at 100 % ("actual size", not "fit to page"). The check line must measure 100.0 mm: a 2 %
   print error is a 2 % measurement error. Glue the sheet to something flat and rigid.
2. **Calibrate the camera once.** Take about 15 sharp photos of the *empty* board (at least 8 usable),
   tilted 30-45 deg in different directions and reaching the corners of the picture. Use the same
   phone, lens, zoom and orientation (portrait or landscape) as for measuring, and lock the focus if
   the camera app can. Send the files uncropped; a photo of another shape is refused.
3. **Measure.** Stand the flask near the middle of the board, with at least 6 board corners visible
   beside it. Look down at 10-30 deg (over 40 deg is not trusted). Use a plain, bright background.
   Then choose *ChArUco board* in the app, or *Auto*.

**Method.** The photo is undistorted. Board corners seen through the glass are refracted, so everything
inside the flask's outline is ignored; the remaining markers give the camera pose. The printed pattern
is subtracted so that only the flask has edges. The flask is modelled as horizontal circles on one
vertical axis. Each outline point is a ray that must just touch that surface, and least squares finds
the axis, the height and the radii. Tilt, perspective and the rim and base ellipses are part of this
model, so nothing has to be corrected afterwards.

**Assumptions**
* **Heel.** The circle touching the board is hidden, so its radius is taken as 0.95 x the body radius.
  Change it in the app or with `measure_image(..., heel_ratio=)`. In the synthetic tests, a heel that is
  really 0.90 or 1.00 shifts the height by about 0.5 mm.
* **Rim.** The top of the lip is taken as flat. A rounded lip (synthetic, 2 mm edge radius) reads up to
  0.5 mm low in height and 0.7 mm low in rim diameter.

**Accuracy on synthetic 3-D photos** (`tests/test_charuco.py`: lens distortion, blur, noise, refracted
board, YOLO-like mask errors, camera calibrated from synthetic board photos; 12 views, 8-35 deg, 450-800 mm,
three flask shapes):

| | Height | Rim OD | Neck OD | Body OD |
|---|---|---|---|---|
| Largest error, reliable results (mm) | 0.16 | 0.13 | 0.18 | 0.90 |
| Mean absolute error, reliable results (mm) | 0.08 | 0.06 | 0.11 | 0.64 |

**Body diameter is the weak one.** In front of a black square the glass has no visible edge, and only
YOLO's rough outline is left. With fewer than 6 sharp edge points at the widest part, the body is marked
unreliable. This happened in 7 of the 12 views, mostly from 20 deg upwards. It also reads about 0.6 mm
high on average. Turning the board or moving the flask by half a square (15 mm) changes what is behind it.

**Not validated on real photos yet.** The project has no photo with this board. Two things need checking
first: that the YOLO model, trained on plain backgrounds, still finds the flask in front of a board, and
the result against a caliper.

## 8. Verdicts and tolerances

| Verdict | Meaning |
|---|---|
| PASS | Trustworthy and within nominal -minus / +plus |
| FAIL | Trustworthy and outside |
| UNVERIFIED | No decision possible: relative scale (drawing datum), unreliable measurement, a known error larger than the tolerance, or no tolerance |

The flask as a whole is FAIL if any dimension fails, and PASS only if all four pass.

`measurement/tolerances.json` holds **placeholders of +/-1 mm**. Replace them with the real limits before
using verdicts for acceptance. They can be edited in the app's sidebar, for the session or saved to the file.
Verdict, reason and tolerances are in the results table and in the CSV / Excel export.

* **Height without ChArUco is normally UNVERIFIED.** The outline of a flask seen from above includes the
  near edge of its base and the far edge of its rim, often 10-25 mm. The pipeline estimates this from
  the curvature of both ends and gives no verdict if it exceeds the tolerance.
* **Ruler, marker and rig diameters are only good to about +/-1-2 mm** (§4b). With a tolerance of +/-1 mm,
  a FAIL in these modes can be the measurement rather than the flask: on the vertical-ruler reference photos,
  all apparently of one flask, 65 of 108 diameter verdicts are FAIL.
