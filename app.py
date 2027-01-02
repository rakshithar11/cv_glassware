"""Flask dimension measurement app.

Run:
    .venv-measure/Scripts/python.exe -m streamlit run app.py
"""

import io
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from measurement import charuco
from measurement.ipcam import grab_frame
from measurement.pipeline import measure_image, result_rows
from measurement.spec import DIMENSIONS
from measurement.verify import check_tolerance, judge, judge_all, load_tolerances, overall, save_tolerances

RIG_FILE = Path(__file__).resolve().parent / "measurement" / "rig_calibration.json"
ROTATIONS = {"0": None, "90 clockwise": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180,
             "90 counter-clockwise": cv2.ROTATE_90_COUNTERCLOCKWISE}

st.set_page_config(page_title="Flask dimensional measurement", layout="wide")
st.title("250 ml Erlenmeyer flask: dimensional measurement")
st.caption("YOLO11-seg detection, sub-pixel OpenCV contour, per-image pixel-to-mm calibration, "
           "compared against the engineering drawing.")



@st.cache_data
def board_file(fmt):
    buf = io.BytesIO()
    charuco.write_board(buf, fmt)
    return buf.getvalue()


rig = json.loads(RIG_FILE.read_text()) if RIG_FILE.exists() else None

with st.sidebar:
    st.header("Calibration")
    mode_label = st.radio(
        "Scale reference",
        ["Auto (ChArUco board, marker, ruler, rig, then datum)", "ChArUco board (tilt-corrected 3-D)",
         "Ruler in photo", "ArUco marker in photo", "Fixed rig (saved calibration)",
         "Drawing datum (relative only)"],
    )
    mode = {"Auto": "auto", "ChArUco": "charuco", "Ruler": "ruler", "ArUco": "aruco",
            "Fixed": "fixed", "Drawing": "datum"}[mode_label.split()[0]]
    aruco_mm = st.number_input("ArUco marker side (mm, DICT_4X4_50)", 5.0, 200.0, 30.0) \
        if mode in ("auto", "aruco") else None
    datum = st.selectbox("Datum dimension (used for datum mode / auto fallback)",
                         ["body_od", "rim_od", "neck_od"],
                         format_func=lambda k: f"{DIMENSIONS[k].label} = {DIMENSIONS[k].nominal_mm:g} mm")

    camera, heel_ratio = None, charuco.HEEL_RATIO
    if mode in ("auto", "charuco"):
        with st.expander("ChArUco board and camera", expanded=mode == "charuco"):
            st.markdown("**Printable board**")
            d1, d2 = st.columns(2)
            d1.download_button("PDF", board_file("PDF"), "charuco_board.pdf", "application/pdf")
            d2.download_button("PNG", board_file("PNG"), "charuco_board.png", "image/png")
            st.caption("Print on A4 at 100 % (not 'fit to page') and check the 100 mm line. Lay it flat and "
                       "stand the flask on it.")
            up_cam = st.file_uploader("Camera calibration (JSON)", type=["json"],
                                      help="Made by: python charuco_tool.py calibrate <folder>")
            try:
                if up_cam is not None:
                    camera = charuco.CameraModel.from_dict(json.loads(up_cam.getvalue().decode("utf-8")))
                elif charuco.CAMERA_FILE.exists():
                    camera = charuco.CameraModel.load()
            except (charuco.CharucoError, ValueError, AttributeError) as e:
                st.error(f"Camera calibration not usable: {e}")
            if camera is not None:
                st.info(f"Camera calibrated at {camera.image_size[0]}x{camera.image_size[1]} px from "
                        f"{camera.n_views} photos, {camera.rms_px:.2f} px RMS")
            elif mode == "charuco":
                st.warning("No camera calibration yet. Photograph the empty board about 15 times from different "
                           "angles, then run: python charuco_tool.py calibrate <folder>")
            heel_ratio = st.number_input("Heel radius / body radius", 0.50, 1.00, charuco.HEEL_RATIO, 0.01,
                                         help="The circle that touches the board is hidden behind the body. "
                                              "Measure it on one flask if you can.")
    if rig:
        st.info(f"Saved rig: {rig['px_per_mm']:.4f} px/mm at {rig['ref_width']} px width "
                f"(from {rig.get('source', '?')})")
    elif mode == "fixed":
        st.warning("No rig calibration saved yet. Measure a photo with a ruler/marker, then "
                   "use 'Save as rig calibration'.")
    st.markdown(
        "**Absolute** modes (ChArUco, ruler, marker, rig) give real millimetres. Only ChArUco corrects "
        "camera tilt, which the height needs.\n\n"
        "**Datum** mode assumes one drawing dimension is exact. It checks *shape*, "
        "not absolute size.")

    st.header("Tolerances")
    try:
        saved_tol = load_tolerances()
    except (OSError, ValueError, KeyError, TypeError) as e:
        st.error(f"tolerances.json is not usable ({e}); results stay UNVERIFIED until you enter values.")
        saved_tol = {}
    tol_table = st.data_editor(
        pd.DataFrame([{"Dimension": f"{k.split('_')[0].capitalize()} {d.nominal_mm:g}",
                       "- mm": saved_tol.get(k, (None, None))[0],
                       "+ mm": saved_tol.get(k, (None, None))[1]} for k, d in DIMENSIONS.items()]),
        hide_index=True, disabled=["Dimension"], key="tolerances",
        column_config={c: st.column_config.NumberColumn(min_value=0.0, step=0.05, format="%.2f", width=60)
                       for c in ("- mm", "+ mm")} | {"Dimension": st.column_config.TextColumn(width=90)})
    tolerances = {}
    for k, minus, plus in zip(DIMENSIONS, tol_table["- mm"], tol_table["+ mm"]):
        try:
            tolerances[k] = check_tolerance(k, minus, plus)
        except ValueError:
            st.warning(f"{DIMENSIONS[k].label}: no valid tolerance, verdict will be UNVERIFIED.")
    st.caption("The values shipped with the project are placeholders (+/-1 mm), not real acceptance limits.")
    if st.button("Save tolerances", disabled=len(tolerances) < len(DIMENSIONS)):
        save_tolerances(tolerances)
        st.success("Saved to measurement/tolerances.json")


def measure(img):
    return measure_image(img, calibration=mode, datum=datum, aruco_mm=aruco_mm,
                         fixed_px_per_mm=rig["px_per_mm"] if rig else None,
                         fixed_ref_width=rig["ref_width"] if rig else None,
                         camera=camera, heel_ratio=heel_ratio)


def measurement_table(res):
    rows = []
    for m in res.measurements:
        verdict, reason = judge(m, res.calibration, tolerances)
        rows.append({
            "Dimension": m.label, "Verdict": verdict, "Measured (mm)": round(m.measured_mm, 2),
            "Drawing (mm)": m.nominal_mm,
            "Abs. error (mm)": round(m.abs_error_mm, 2), "Error (%)": round(m.error_pct, 1),
            "Pixels": round(m.pixels, 1), "px/mm used": round(m.px_per_mm, 3),
            "Reliable": m.reliable, "Why": reason, "Note": m.note})
    return pd.DataFrame(rows)


def show_verdict(res, where=st):
    v = overall(judge_all(res, tolerances).values())
    {"PASS": where.success, "FAIL": where.error, "UNVERIFIED": where.warning}[v](f"Verdict: **{v}**")


def show_result(img, name):
    """Measure one image and render the full report. Returns export rows."""
    st.subheader(name)
    if img is None:
        st.error("Could not read image.")
        return []
    with st.spinner("Measuring..."):
        res = measure(img)
    if not res.ok:
        st.error(res.message)
        return []

    c = res.calibration
    st.image(cv2.cvtColor(res.panels, cv2.COLOR_BGR2RGB), width="stretch")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width="stretch")
    with col2:
        kind = "ABSOLUTE" if c.absolute else "RELATIVE"
        st.markdown(f"**Calibration:** {c.mode} ({kind})  \n{c.description}")
        st.markdown(f"Image {res.image_size[0]}x{res.image_size[1]} px, detection confidence "
                    f"{res.detection_conf:.2f}, in-plane rotation {res.rotation_deg:+.1f} deg")
        show_verdict(res)
        st.dataframe(measurement_table(res), hide_index=True, width="stretch")
        st.markdown("**Shape ratios (scale-free):** " + ", ".join(
            f"{k} = {v:.3f}" for k, v in res.ratios.items()) +
            "  \n(drawing: height/body 1.647, rim/body 0.494, neck/body 0.400)")
        for wmsg in res.warnings:
            st.warning(wmsg)
        ok, png = cv2.imencode(".png", res.annotated)
        st.download_button("Download annotated image", png.tobytes(),
                           file_name=f"{Path(name).stem}_measured.png", mime="image/png",
                           key=f"png_{name}")
        if c.absolute and c.mode not in ("fixed", "charuco"):
            if st.button("Save as rig calibration", key=f"rig_{name}",
                         help="Store this image's px/mm so later images from the SAME camera "
                              "position, distance and zoom can be measured without a ruler."):
                RIG_FILE.write_text(json.dumps({"px_per_mm": c.px_per_mm,
                                                "ref_width": res.image_size[0],
                                                "source": name}, indent=2))
                st.success("Saved. Select 'Fixed rig' for images taken from the same setup.")
    return result_rows(res, name, tolerances)


all_rows = []
tab_upload, tab_live = st.tabs(["Upload photos", "Live camera (IP Webcam)"])

# ---------------------------------------------------------------- upload tab
with tab_upload:
    files = st.file_uploader("Upload photo(s) of the flask",
                             type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    for up in files or []:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        all_rows += show_result(img, up.name)

# ------------------------------------------------------------------ live tab
with tab_live:
    st.markdown(
        "Install **IP Webcam** on an Android phone, tap *Start server*, and enter the address it "
        "shows (phone and PC on the same Wi-Fi). Mount the phone on a fixed stand: with a saved "
        "rig calibration you can then measure without a ruler in view.")
    c1, c2, c3 = st.columns([3, 1, 1])
    cam_url = c1.text_input("IP Webcam address", st.session_state.get("cam_url", "http://192.168.1.5:8080"),
                            help="e.g. http://192.168.1.5:8080. With a login: http://user:pass@192.168.1.5:8080")
    st.session_state.cam_url = cam_url
    rot_label = c2.selectbox("Rotate", list(ROTATIONS), help="Phones often send landscape frames.")
    interval = c3.number_input("Refresh (s)", 0.5, 10.0, 2.0, 0.5,
                               help="Each frame runs YOLO on the CPU; go higher if it lags.")
    t1, t2 = st.columns(2)
    running = t1.toggle("Start live feed", key="live_running")
    live_measure = t2.toggle("Measure every frame", value=True,
                             help="Off: just show the feed, and measure only when you capture.")

    def get_frame():
        frame = grab_frame(cam_url)
        rot = ROTATIONS[rot_label]
        return cv2.rotate(frame, rot) if rot is not None else frame

    @st.fragment(run_every=interval if running else None)
    def live_view():
        if not st.session_state.get("live_running"):
            st.info("Live feed is stopped. Turn on *Start live feed*, or just press *Capture & measure*.")
            return
        t0 = time.perf_counter()
        try:
            frame = get_frame()
        except RuntimeError as e:
            st.error(str(e))
            return
        st.session_state.live_frame = frame
        if not live_measure:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
            return
        res = measure(frame)
        dt = time.perf_counter() - t0
        lc1, lc2 = st.columns([3, 2])
        if res.ok:
            lc1.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width="stretch")
            c = res.calibration
            lc2.markdown(f"**Calibration:** {c.mode} ({'ABSOLUTE' if c.absolute else 'RELATIVE'})  \n"
                         f"Detection confidence {res.detection_conf:.2f} &middot; {dt:.2f} s/frame")
            show_verdict(res, lc2)
            lc2.dataframe(measurement_table(res)[["Dimension", "Verdict", "Measured (mm)", "Drawing (mm)",
                                                  "Abs. error (mm)", "Error (%)", "Reliable"]],
                          hide_index=True, width="stretch")
            for wmsg in res.warnings:
                lc2.warning(wmsg)
        else:
            lc1.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
            lc2.warning(f"{res.message} ({dt:.2f} s)")

    live_view()

    b1, b2 = st.columns([1, 1])
    if b1.button("Capture & measure", type="primary",
                 help="Freeze a frame and give it the full report, downloads and CSV/Excel export."):
        frame = None
        try:
            frame = get_frame()  # fresh frame, so the capture matches what is in front of the camera now
        except RuntimeError as e:
            frame = st.session_state.get("live_frame")
            if frame is None:
                st.error(str(e))
            else:
                st.warning(f"{e} Using the last live frame instead.")
        if frame is not None:
            name = f"capture_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            st.session_state.setdefault("captures", []).append((name, frame))
    if st.session_state.get("captures") and b2.button("Clear captures"):
        st.session_state.captures = []

    for name, frame in reversed(st.session_state.get("captures", [])):
        all_rows += show_result(frame, name)

# -------------------------------------------------------------------- export
if all_rows:
    df = pd.DataFrame(all_rows)
    st.subheader("Export")
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download CSV", df.to_csv(index=False).encode(), "measurements.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        df.to_excel(xw, index=False, sheet_name="measurements")
    st.download_button("Download Excel", buf.getvalue(), "measurements.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
