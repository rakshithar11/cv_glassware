"""Grab single frames from an Android "IP Webcam" app (or any HTTP JPEG snapshot URL).

IP Webcam serves:
    http://<phone-ip>:8080/shot.jpg   -> one JPEG frame (used here)
    http://<phone-ip>:8080/video      -> MJPEG stream
If the app has a login set, put it in the URL: http://user:pass@<phone-ip>:8080
"""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import requests
import urllib3

# IP Webcam serves HTTPS with a self-signed certificate, so it cannot be verified.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def snapshot_url(url: str) -> tuple[str, tuple | None]:
    """Normalise what the user typed into (snapshot URL, (user, password) or None)."""
    url = url.strip()
    if not url:
        raise ValueError("Enter the IP Webcam address, e.g. http://192.168.1.5:8080")
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    auth = None
    netloc = parts.netloc
    if "@" in netloc:
        cred, netloc = netloc.rsplit("@", 1)
        user, _, pwd = cred.partition(":")
        auth = (user, pwd)
    path = parts.path.rstrip("/")
    # Accept the base address or the stream/page URLs people copy from the app.
    if path in ("", "/video", "/videofeed", "/browserfs.html", "/jsfs.html"):
        path = "/shot.jpg"
    return urlunsplit((parts.scheme, netloc, path, parts.query, "")), auth


def grab_frame(url: str, timeout: float = 5.0) -> np.ndarray:
    """Fetch one frame as a BGR image. Raises RuntimeError with a readable message."""
    try:
        shot, auth = snapshot_url(url)
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    try:
        r = requests.get(shot, auth=auth, timeout=timeout, verify=False)
    except requests.RequestException as e:
        raise RuntimeError(f"Could not reach camera at {shot}: {e.__class__.__name__}. "
                           "Check the phone and PC are on the same Wi-Fi and IP Webcam is running.") from e
    if r.status_code == 401:
        raise RuntimeError("Camera asked for a login: use http://user:password@<ip>:8080")
    if r.status_code != 200:
        raise RuntimeError(f"Camera returned HTTP {r.status_code} for {shot}")
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"{shot} did not return a JPEG image.")
    return img
