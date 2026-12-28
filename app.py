"""Flask dimension measurement app.

Run:
    .venv-measure/bin/python -m streamlit run app.py          (macOS / Linux)
    .venv-measure/Scripts/python.exe -m streamlit run app.py  (Windows, or run_app.bat)

The live camera address defaults to the IPCAM_URL environment variable.
"""

import io
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from measurement.ipcam import grab_frame
from measurement.pipeline import measure_image, result_rows
from measurement.spec import DIMENSIONS

RIG_FILE = Path(__file__).resolve().parent / "measurement" / "rig_calibration.json"
DEFAULT_IPCAM_URL = os.environ.get("IPCAM_URL", "https://172.17.7.50:8080")
ROTATIONS = {"0": None, "90 clockwise": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180,
             "90 counter-clockwise": cv2.ROTATE_90_COUNTERCLOCKWISE}

st.set_page_config(page_title="Flask dimensional measurement", layout="wide")
st.title("250 ml Erlenmeyer flask: dimensional measurement")
st.caption("YOLO11-seg detection, sub-pixel OpenCV contour, per-image pixel-to-mm calibration, "
           "compared against the engineering drawing.")

rig = json.loads(RIG_FILE.read_text()) if RIG_FILE.exists() else None

with st.sidebar:
    st.header("Calibration")
    mode_label = st.radio(
        "Scale reference",
        ["Auto (marker, then ruler, then rig, then datum)", "Ruler in photo", "ArUco marker in photo",
         "Fixed rig (saved calibration)", "Drawing datum (relative only)"],
    )
    mode = {"Auto": "auto", "Ruler": "ruler", "ArUco": "aruco", "Fixed": "fixed",
            "Drawing": "datum"}[mode_label.split()[0]]
    aruco_mm = st.number_input("ArUco marker side (mm, DICT_4X4_50)", 5.0, 200.0, 30.0) \
        if mode in ("auto", "aruco") else None
    datum = st.selectbox("Datum dimension (used for datum mode / auto fallback)",
                         ["body_od", "rim_od", "neck_od"],
                         format_func=lambda k: f"{DIMENSIONS[k].label} = {DIMENSIONS[k].nominal_mm:g} mm")
    if rig:
        st.info(f"Saved rig: {rig['px_per_mm']:.4f} px/mm at {rig['ref_width']} px width "
                f"(from {rig.get('source', '?')})")
    elif mode == "fixed":
        st.warning("No rig calibration saved yet. Measure a photo with a ruler/marker, then "
                   "use 'Save as rig calibration'.")
    st.markdown(
        "**Absolute** modes (ruler, marker, rig) give real millimetres.\n\n"
        "**Datum** mode assumes one drawing dimension is exact. It checks *shape*, "
        "not absolute size.")


def measure(img):
    return measure_image(img, calibration=mode, datum=datum, aruco_mm=aruco_mm,
                         fixed_px_per_mm=rig["px_per_mm"] if rig else None,
                         fixed_ref_width=rig["ref_width"] if rig else None)


def measurement_table(res):
    return pd.DataFrame([{
        "Dimension": m.label, "Drawing (mm)": m.nominal_mm,
        "Measured (mm)": round(m.measured_mm, 2), "Abs. error (mm)": round(m.abs_error_mm, 2),
        "Error (%)": round(m.error_pct, 1), "Pixels": round(m.pixels, 1),
        "px/mm used": round(m.px_per_mm, 3), "Reliable": m.reliable, "Note": m.note,
    } for m in res.measurements])


def show_result(img, name, key):
    """Measure one image and render the full report. Returns export rows.

    key must be unique per image: two photos can share a file name.
    """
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
        st.dataframe(measurement_table(res), hide_index=True, width="stretch")
        st.markdown("**Shape ratios (scale-free):** " + ", ".join(
            f"{k} = {v:.3f}" for k, v in res.ratios.items()) +
            "  \n(drawing: height/body 1.647, rim/body 0.494, neck/body 0.400)")
        for wmsg in res.warnings:
            st.warning(wmsg)
        ok, png = cv2.imencode(".png", res.annotated)
        st.download_button("Download annotated image", png.tobytes(),
                           file_name=f"{Path(name).stem}_measured.png", mime="image/png",
                           key=f"png_{key}")
        if c.absolute and c.mode != "fixed":
            if st.button("Save as rig calibration", key=f"rig_{key}",
                         help="Store this image's px/mm so later images from the SAME camera "
                              "position, distance and zoom can be measured without a ruler."):
                RIG_FILE.write_text(json.dumps({"px_per_mm": c.px_per_mm,
                                                "ref_width": res.image_size[0],
                                                "source": name}, indent=2))
                st.success("Saved. Select 'Fixed rig' for images taken from the same setup.")
    return result_rows(res, name)


all_rows = []
tab_upload, tab_live = st.tabs(["Upload photos", "Live camera (IP Webcam)"])

# ---------------------------------------------------------------- upload tab
with tab_upload:
    files = st.file_uploader("Upload photo(s) of the flask",
                             type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    for i, up in enumerate(files or []):
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        all_rows += show_result(img, up.name, f"upload_{i}")

# ------------------------------------------------------------------ live tab
with tab_live:
    st.markdown(
        "Install **IP Webcam** on an Android phone, tap *Start server*, and enter the address it "
        "shows (phone and PC on the same Wi-Fi). Mount the phone on a fixed stand: with a saved "
        "rig calibration you can then measure without a ruler in view.")
    c1, c2, c3 = st.columns([3, 1, 1])
    cam_url = c1.text_input("IP Webcam address", st.session_state.get("cam_url", DEFAULT_IPCAM_URL),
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
            lc2.dataframe(measurement_table(res)[["Dimension", "Drawing (mm)", "Measured (mm)",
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

    for i, (name, frame) in reversed(list(enumerate(st.session_state.get("captures", [])))):
        all_rows += show_result(frame, name, f"capture_{i}")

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
