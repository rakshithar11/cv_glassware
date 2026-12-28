"""Flask dimension measurement app.

Run:
    .venv-measure/bin/python -m streamlit run app.py        (macOS / Linux)
    .venv-measure/Scripts/python.exe -m streamlit run app.py (Windows)

Photos can be uploaded or captured from an Android "IP Webcam" phone camera
(sidebar > IP camera). The camera URL defaults to the IPCAM_URL environment variable.
"""

import io
import json
import os
import time
from pathlib import Path

import requests
import urllib3

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from measurement.pipeline import measure_image, result_rows
from measurement.spec import DIMENSIONS

RIG_FILE = Path(__file__).resolve().parent / "measurement" / "rig_calibration.json"
DEFAULT_IPCAM_URL = os.environ.get("IPCAM_URL", "https://172.17.7.50:8080")

# IP Webcam serves HTTPS with a self-signed certificate.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def grab_ipcam_frame(base_url: str, timeout: float = 8.0) -> bytes:
    """Fetch one full-resolution JPEG from an IP Webcam server (/shot.jpg)."""
    url = base_url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    r = requests.get(url + "/shot.jpg", timeout=timeout, verify=False)
    r.raise_for_status()
    if not r.content.startswith(b"\xff\xd8"):
        raise ValueError(f"{url}/shot.jpg did not return a JPEG image")
    return r.content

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

    st.header("IP camera")
    cam_url = st.text_input("IP Webcam URL", DEFAULT_IPCAM_URL,
                            help="Address shown in the IP Webcam app, e.g. https://172.17.7.50:8080")
    st.session_state.setdefault("captures", [])
    c1, c2 = st.columns(2)
    if c1.button("Capture frame", type="primary"):
        try:
            jpg = grab_ipcam_frame(cam_url)
            st.session_state.captures.append((f"ipcam_{time.strftime('%Y%m%d_%H%M%S')}_{len(st.session_state.captures) + 1}.jpg", jpg))
        except Exception as e:  # network errors, HTTP errors, non-JPEG reply
            st.error(f"Could not get a frame from {cam_url}: {e}\n\n"
                     "Check that IP Webcam is running ('Start server') on the phone and that "
                     "this computer is on the same network.")
    if c2.button("Clear captures", disabled=not st.session_state.captures):
        st.session_state.captures = []
    if st.session_state.captures:
        st.caption(f"{len(st.session_state.captures)} captured frame(s) below.")
    if st.checkbox("Show live preview"):
        try:
            st.image(grab_ipcam_frame(cam_url, timeout=4), caption="Live (refreshes on each rerun)",
                     width="stretch")
        except Exception as e:
            st.error(f"Preview failed: {e}")

files = st.file_uploader("Upload photo(s) of the flask", type=["jpg", "jpeg", "png", "bmp", "webp"],
                         accept_multiple_files=True)

sources = [(up.name, up.read()) for up in files or []] + list(st.session_state.captures)

all_rows = []
for name, raw in sources:
    data = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    st.subheader(name)
    if img is None:
        st.error("Could not read image.")
        continue
    with st.spinner("Measuring..."):
        res = measure_image(img, calibration=mode, datum=datum, aruco_mm=aruco_mm,
                            fixed_px_per_mm=rig["px_per_mm"] if rig else None,
                            fixed_ref_width=rig["ref_width"] if rig else None)
    if not res.ok:
        st.error(res.message)
        continue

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
        table = pd.DataFrame([{
            "Dimension": m.label, "Drawing (mm)": m.nominal_mm,
            "Measured (mm)": round(m.measured_mm, 2), "Abs. error (mm)": round(m.abs_error_mm, 2),
            "Error (%)": round(m.error_pct, 1), "Pixels": round(m.pixels, 1),
            "px/mm used": round(m.px_per_mm, 3), "Reliable": m.reliable, "Note": m.note,
        } for m in res.measurements])
        st.dataframe(table, hide_index=True, width="stretch")
        st.markdown("**Shape ratios (scale-free):** " + ", ".join(
            f"{k} = {v:.3f}" for k, v in res.ratios.items()) +
            "  \n(drawing: height/body 1.647, rim/body 0.494, neck/body 0.400)")
        for wmsg in res.warnings:
            st.warning(wmsg)
        ok, png = cv2.imencode(".png", res.annotated)
        st.download_button("Download annotated image", png.tobytes(),
                           file_name=f"{Path(name).stem}_measured.png", mime="image/png",
                           key=f"png_{name}")
        if c.absolute and c.mode != "fixed":
            if st.button("Save as rig calibration", key=f"rig_{name}",
                         help="Store this photo's px/mm so later photos from the SAME camera "
                              "position, distance and zoom can be measured without a ruler."):
                RIG_FILE.write_text(json.dumps({"px_per_mm": c.px_per_mm,
                                                "ref_width": res.image_size[0],
                                                "source": name}, indent=2))
                st.success("Saved. Select 'Fixed rig' for photos taken from the same setup.")
    all_rows += result_rows(res, name)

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
