"""ChArUco board calibration and tilt-corrected 3-D measurement of the flask.

Set-up: the printed board lies flat and the flask stands on it.

1. Camera. Intrinsics K and lens distortion come from ~15 photos of the board
   (`charuco_tool.py calibrate <folder>`) and are stored as JSON.
2. Pose. Board corners visible beside the flask give the camera position
   relative to the board plane. Corners seen *through* the flask are refracted by
   the glass and are never used.
3. Flask. World frame: board plane is z = 0, z up, millimetres. The flask is a
   stack of horizontal circles on one vertical axis, radius r(z), 0 <= z <= H.
   Every silhouette point back-projects to a ray that must just touch this
   surface. The axis position, H and r(z) are found by least squares on the
   ray-to-surface distances. Camera tilt, perspective and the rim / base ellipses
   are part of the model, so no separate correction is needed.

Two things a silhouette cannot show are supplied as assumptions:
   * Heel. The circle touching the board is smaller than the body's widest
     circle: r(0) = heel_ratio * max r  (default 0.95). It fixes how far the axis
     is from the camera; being 5 % wrong moves the axis by ~2 mm, i.e. a scale
     error of ~0.4 % at 0.5 m.
   * Rim. The top of the lip is flat: the top circle is as wide as the lip.
"""

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 7, 5
SQUARE_MM, MARKER_MM = 30.0, 22.0
DICT_NAME = "DICT_5X5_100"
HEEL_RATIO = 0.95
CAMERA_FILE = Path(__file__).resolve().parent / "charuco_camera.json"
A4_LANDSCAPE_MM = (297.0, 210.0)

MIN_POSE_CORNERS = 6
MAX_POSE_RMS_PX = 1.0         # for a 1600 px photo; scaled with resolution
MAX_ELEVATION_DEG = 40.0      # steeper: the rim hides the lip's side and the fit is ambiguous
MAX_FIT_RMS_MM = 0.5
MIN_SUPPORT = {"height": 8, "rim_od": 8, "neck_od": 8, "body_od": 6}   # sharp outline points
MIN_CALIB_VIEWS = 8
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class CharucoError(RuntimeError):
    """A ChArUco step failed; the message says why and what to do."""


# ----------------------------------------------------------------------------
# Board
# ----------------------------------------------------------------------------

def make_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_MM, MARKER_MM, d)


def board_page(dpi=300):
    """Printable A4 landscape page (grayscale) with the board at true size."""
    px = dpi / 25.4
    W, H = (int(round(v * px)) for v in A4_LANDSCAPE_MM)
    bw, bh = int(round(SQUARES_X * SQUARE_MM * px)), int(round(SQUARES_Y * SQUARE_MM * px))
    page = np.full((H, W), 255, np.uint8)
    x0, y0 = (W - bw) // 2, int(round(18 * px))
    page[y0:y0 + bh, x0:x0 + bw] = make_board().generateImage((bw, bh), marginSize=0, borderBits=1)
    # 100 mm check line: a printer that scales the page is otherwise invisible
    y = y0 + bh + int(14 * px)
    xa, xb = x0, x0 + int(round(100 * px))
    t = max(1, int(0.3 * px))
    cv2.line(page, (xa, y), (xb, y), 0, t)
    for x in (xa, xb):
        cv2.line(page, (x, y - int(3 * px)), (x, y + int(3 * px)), 0, t)
    fs = dpi / 300
    cv2.putText(page, "This line must measure 100.0 mm. Print at 100 % / actual size, not 'fit to page'.",
                (xa, y + int(9 * px)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, 0, max(1, int(2 * fs)), cv2.LINE_AA)
    cv2.putText(page, f"ChArUco {SQUARES_X}x{SQUARES_Y}, square {SQUARE_MM:g} mm, marker {MARKER_MM:g} mm, "
                f"{DICT_NAME}", (xa, y + int(15 * px)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, 0,
                max(1, int(2 * fs)), cv2.LINE_AA)
    return page


def write_board(target, fmt=None, dpi=300):
    """Write the page as PDF or PNG, with its physical size recorded, to a path or file object."""
    from PIL import Image

    fmt = (fmt or Path(target).suffix.lstrip(".")).upper()
    if fmt not in ("PDF", "PNG"):
        raise CharucoError(f"Board format must be PDF or PNG, not '{fmt}'.")
    extra = {"resolution": dpi} if fmt == "PDF" else {"dpi": (dpi, dpi)}
    Image.fromarray(board_page(dpi)).save(target, fmt, **extra)


@dataclass
class BoardDetection:
    corners: np.ndarray       # N x 2 pixel positions
    ids: np.ndarray           # N
    obj: np.ndarray           # N x 3 in the world frame (z = 0)
    hidden: int = 0           # corners discarded because the flask covers them


def _world(board_pts):
    """OpenCV board frame (x right, y down, z into the page) -> world (y up the page, z up)."""
    return np.asarray(board_pts, float).reshape(-1, 3) * [1.0, -1.0, -1.0]


def _find_markers(gray, board):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(board.getDictionary(), params).detectMarkers(gray)
    if ids is None:
        return [], np.zeros(0, int)
    return [np.asarray(c, float).reshape(4, 2) for c in corners], np.asarray(ids).ravel()


def board_visible(image) -> bool:
    """Quick check: are at least three of this board's markers in the photo?"""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    board = make_board()
    _, ids = _find_markers(gray, board)
    return len(set(ids.tolist()) & set(np.asarray(board.getIds()).ravel().tolist())) >= 3


def detect_board(image) -> Optional[BoardDetection]:
    """Corners of an unobstructed board, lens distortion allowed (for calibration)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    board = make_board()
    c, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if cid is None or len(cid) < 4:
        return None
    cid = np.asarray(cid).ravel()
    return BoardDetection(np.asarray(c, float).reshape(-1, 2), cid,
                          _world(board.getChessboardCorners())[cid])


def detect_board_around(image, flask_mask) -> Optional[BoardDetection]:
    """Corners of a board with a flask standing on it, in an UNDISTORTED photo.

    Glass refracts, so markers and corners seen through the flask are in the wrong
    place: everything inside the (slightly enlarged) flask mask is ignored. The
    remaining markers give the board's homography, which predicts every corner; each
    visible one is then located to sub-pixel accuracy and checked to be a genuine
    black/white crossing. This keeps corners whose neighbouring markers are hidden.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    board = make_board()
    k = max(3, int(round(0.006 * max(h, w)))) * 2 + 1
    zone = cv2.dilate(flask_mask, np.ones((k, k), np.uint8)) > 0

    def covered(p):
        x = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
        return zone[y, x]

    layout = dict(zip(np.asarray(board.getIds()).ravel().tolist(), board.getObjPoints()))
    src, dst = [], []
    for c, i in zip(*_find_markers(gray, board)):
        # sample the sides too: a marker can straddle the outline with its corners outside
        ring = np.vstack([c + f * (np.roll(c, -1, axis=0) - c) for f in (0, .25, .5, .75)] + [c.mean(0)])
        if int(i) in layout and not covered(ring).any():
            src.append(np.asarray(layout[int(i)], float).reshape(4, 3)[:, :2])
            dst.append(c)
    if len(src) < 2:
        return None
    H, inliers = cv2.findHomography(np.vstack(src), np.vstack(dst), cv2.RANSAC, 3.0)
    if H is None or inliers.sum() < 8:
        return None

    def to_px(p):
        return cv2.perspectiveTransform(np.asarray(p, float).reshape(-1, 1, 2), H).reshape(-1, 2)

    board_xy = np.asarray(board.getChessboardCorners(), float).reshape(-1, 3)
    guess = to_px(board_xy[:, :2])
    pts, ids, hidden = [], [], 0
    gf = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    for i, (xy, g) in enumerate(zip(board_xy[:, :2], guess)):
        if not (8 <= g[0] < w - 8 and 8 <= g[1] < h - 8):
            continue
        # The white rim around a marker is 4 mm wide: look for the crossing within 3 mm
        arms = to_px(xy + 3.0 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]))
        if covered(np.vstack([g[None], arms])).any():
            hidden += 1
            continue
        win = int(np.clip(np.linalg.norm(arms - g, axis=1).min(), 2, 15))
        c = cv2.cornerSubPix(gray, g.astype(np.float32).reshape(1, 1, 2).copy(), (win, win), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.005)).reshape(2)
        if np.linalg.norm(c - g) > max(2.0, 0.5 * win):
            continue
        quad = to_px(xy + 1.8 * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])) + (c - g)
        v = cv2.remap(gf, quad[:, :1].astype(np.float32), quad[:, 1:].astype(np.float32),
                      cv2.INTER_LINEAR).ravel()
        if max(min(v[0], v[1]) - max(v[2], v[3]), min(v[2], v[3]) - max(v[0], v[1])) < 25:
            continue
        pts.append(c)
        ids.append(i)
    if len(ids) < 4:
        return None
    ids = np.array(ids)
    return BoardDetection(np.array(pts, float), ids, _world(board_xy)[ids], hidden)


# ----------------------------------------------------------------------------
# Camera calibration
# ----------------------------------------------------------------------------

@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple         # (width, height) of the calibration photos
    rms_px: float = 0.0
    n_views: int = 0
    focal_std_pct: float = 0.0
    created: str = ""
    skipped: list = field(default_factory=list)   # [(photo, reason)], not saved

    def save(self, path=CAMERA_FILE):
        Path(path).write_text(json.dumps({
            "camera_matrix": np.asarray(self.K).tolist(),
            "distortion": np.asarray(self.dist).ravel().tolist(),
            "image_width": int(self.image_size[0]), "image_height": int(self.image_size[1]),
            "rms_px": self.rms_px, "n_views": self.n_views, "focal_std_pct": self.focal_std_pct,
            "created": self.created,
            "board": {"squares": [SQUARES_X, SQUARES_Y], "square_mm": SQUARE_MM,
                      "marker_mm": MARKER_MM, "dictionary": DICT_NAME},
        }, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d):
        try:
            K = np.array(d["camera_matrix"], float)
            dist = np.array(d["distortion"], float)
            size = (int(d["image_width"]), int(d["image_height"]))
        except (KeyError, TypeError, ValueError) as e:
            raise CharucoError(f"Not a ChArUco camera calibration file ({e!r}).") from e
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or min(size) <= 0:
            raise CharucoError("Camera calibration file is damaged: invalid camera matrix.")
        return cls(K, dist, size, float(d.get("rms_px", 0)), int(d.get("n_views", 0)),
                   float(d.get("focal_std_pct", 0)), str(d.get("created", "")))

    @classmethod
    def load(cls, path=CAMERA_FILE):
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as e:
            raise CharucoError(f"Cannot read camera calibration {path}: {e}") from e

    def K_for(self, width, height):
        """Camera matrix for a photo of another resolution (same camera, same framing)."""
        w0, h0 = self.image_size
        sx, sy = width / w0, height / h0
        if abs(sx / sy - 1) > 0.01:
            hint = " Hold the phone the same way up as for calibration." \
                if abs((width / h0) / (height / w0) - 1) <= 0.01 else ""
            raise CharucoError(
                f"Photo is {width}x{height} but the camera was calibrated at {w0}x{h0}: different "
                f"shape, so the calibration does not apply (cropped photo or other camera mode).{hint}")
        # pixel centres are at integers, hence the half-pixel shift
        S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
        return S @ self.K


def calibrate_camera(images) -> CameraModel:
    """Calibrate from an iterable of (name, BGR image) showing the board without a flask."""
    views, skipped = [], []
    for name, img in images:
        if img is None:
            skipped.append((name, "not readable"))
            continue
        det = detect_board(img)
        if det is None or len(det.ids) < 8:
            skipped.append((name, f"only {0 if det is None else len(det.ids)} board corners found"))
            continue
        # points on one board row or column do not constrain a view
        if np.linalg.matrix_rank(det.obj[:, :2] - det.obj[:, :2].mean(0), tol=1.0) < 2:
            skipped.append((name, "visible corners are all in one line"))
            continue
        views.append((name, (img.shape[1], img.shape[0]), det))
    if views:
        sizes = [v[1] for v in views]
        size = max(set(sizes), key=sizes.count)
        skipped += [(n, f"size {s[0]}x{s[1]} differs from {size[0]}x{size[1]}")
                    for n, s, _ in views if s != size]
        views = [v for v in views if v[1] == size]
    while True:
        if len(views) < MIN_CALIB_VIEWS:
            detail = "".join(f"\n  {n}: {why}" for n, why in skipped)
            raise CharucoError(f"Only {len(views)} usable board photos; at least {MIN_CALIB_VIEWS} are "
                               f"needed (15 or more recommended).{detail}")
        obj = [v[2].obj.astype(np.float32).reshape(-1, 1, 3) for v in views]
        pix = [v[2].corners.astype(np.float32).reshape(-1, 1, 2) for v in views]
        rms, K, dist, _, _, std, _, per_view = cv2.calibrateCameraExtended(
            obj, pix, size, None, None, flags=cv2.CALIB_FIX_K3)
        per_view = np.asarray(per_view).ravel()
        worst = int(np.argmax(per_view))
        if per_view[worst] <= max(1.0, 3 * np.median(per_view)):
            break
        skipped.append((views[worst][0], f"reprojection error {per_view[worst]:.2f} px (blurred or bent board?)"))
        views.pop(worst)
    f_std = 100 * float(np.max(np.asarray(std).ravel()[:2])) / float(K[0, 0])
    return CameraModel(np.asarray(K, float), np.asarray(dist, float).ravel(), size, float(rms), len(views),
                       f_std, datetime.now().isoformat(timespec="seconds"), skipped)


def calibrate_folder(folder, out=CAMERA_FILE) -> CameraModel:
    folder = Path(folder)
    if not folder.is_dir():
        raise CharucoError(f"Folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not files:
        raise CharucoError(f"No photos ({', '.join(sorted(IMAGE_TYPES))}) in {folder}")
    cam = calibrate_camera((p.name, cv2.imread(str(p))) for p in files)
    cam.save(out)
    return cam


def undistort(image, cam: CameraModel):
    """Return (image without lens distortion, its camera matrix)."""
    K = cam.K_for(image.shape[1], image.shape[0])
    return cv2.undistort(image, K, cam.dist, None, K), K


# ----------------------------------------------------------------------------
# Board pose
# ----------------------------------------------------------------------------

@dataclass
class BoardPose:
    R: np.ndarray             # world -> camera
    t: np.ndarray
    K: np.ndarray
    rms_px: float
    n_corners: int

    @property
    def center(self):
        return -self.R.T @ self.t

    def elevation_deg(self, target):
        """Angle of the line of sight to `target` above the board plane."""
        v = self.center - np.asarray(target, float)
        return float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))

    def project(self, pts):
        p = np.asarray(pts, float).reshape(-1, 3) @ self.R.T + self.t
        q = p @ self.K.T
        return q[:, :2] / q[:, 2:]

    def rays(self, pix):
        """Unit directions in the world frame through (undistorted) pixels."""
        pix = np.asarray(pix, float).reshape(-1, 2)
        d = np.linalg.solve(self.K, np.column_stack([pix, np.ones(len(pix))]).T).T @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def board_pose(det: BoardDetection, K) -> BoardPose:
    """Camera pose from board corners in an undistorted image."""
    if len(det.ids) < MIN_POSE_CORNERS:
        raise CharucoError(f"Only {len(det.ids)} board corners are visible beside the flask; "
                           f"at least {MIN_POSE_CORNERS} are needed.")
    spread = np.linalg.svd(det.obj[:, :2] - det.obj[:, :2].mean(0), compute_uv=False)
    if spread[1] < SQUARE_MM:
        raise CharucoError("The visible board corners are nearly in one line; show more of the board.")
    best = None
    # a plane seen at an angle has two near-equal solutions: take the better one above the board
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(det.obj, det.corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    for rv, tv in zip(rvecs, tvecs):
        rv, tv = cv2.solvePnPRefineLM(det.obj, det.corners, K, None, rv.copy(), tv.copy())
        R = cv2.Rodrigues(rv)[0]
        pose = BoardPose(R, np.asarray(tv, float).ravel(), np.asarray(K, float), 0.0, len(det.ids))
        if pose.center[2] <= 0:
            continue
        pose.rms_px = float(np.sqrt(np.mean(np.sum((pose.project(det.obj) - det.corners) ** 2, axis=1))))
        if best is None or pose.rms_px < best.rms_px:
            best = pose
    if best is None:
        raise CharucoError("Board pose could not be determined.")
    return best


# ----------------------------------------------------------------------------
# Silhouette points
# ----------------------------------------------------------------------------

def remove_board(gray, pose: BoardPose, flask_mask):
    """Paint the printed pattern white, so only the flask has edges.

    The pose tells what the empty board looks like in this photo. Its dark parts are
    lifted by the local white-to-black difference. Beside the flask this leaves plain
    paper; the flask's dark edge stays visible in front of white paper and, as in the
    photo itself, has no contrast in front of black squares.

    Returns (float image, ink): ink is 1 where the board prints black, 0 on paper.
    """
    s = 8                                                           # template px per mm
    w_mm, h_mm, m = SQUARES_X * SQUARE_MM, SQUARES_Y * SQUARE_MM, 4.0
    tpl = np.zeros((int((h_mm + 2 * m) * s), int((w_mm + 2 * m) * s)), np.uint8)
    k = int(m * s)
    tpl[k:k + int(h_mm * s), k:k + int(w_mm * s)] = \
        255 - make_board().generateImage((int(w_mm * s), int(h_mm * s)), marginSize=0, borderBits=1)
    # template pixel -> board mm (y up) -> photo
    A = np.array([[1 / s, 0, 0.5 / s - m], [0, -1 / s, m - 0.5 / s], [0, 0, 1]])
    H = pose.K @ np.column_stack([pose.R[:, 0], pose.R[:, 1], pose.t]) @ A
    h, w = gray.shape
    up = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1.0]])          # 2x supersampled, then averaged
    ink = cv2.warpPerspective(tpl, up @ H, (2 * w, 2 * h), flags=cv2.INTER_LINEAR)
    ink = cv2.GaussianBlur(cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.7)
    ink = ink.astype(np.float32) / 255.0
    g = gray.astype(np.float32)
    away = cv2.dilate(flask_mask, np.ones((9, 9), np.uint8)) == 0
    on = cv2.warpPerspective(np.full_like(tpl, 255), H, (w, h)) > 0
    black, white = away & (ink > 0.98), away & on & (ink < 0.02)
    if black.sum() < 50 or white.sum() < 50:
        return g, ink
    return g + ink * float(np.median(g[white]) - np.median(g[black])), ink


def silhouette_points(gray, mask, ink=None, n=420, search=7.0):
    """Sub-pixel outline points and weights from the flask mask.

    The mask outline is resampled evenly. Along each outward normal the point is
    moved to the half-level crossing between the background and the dark glass
    edge. Where there is none (glass in front of a black square) the mask outline
    is kept at low weight, shifted by the offset the sharp points show between the
    mask and the true edge. `ink` (from remove_board) marks where the board prints
    black; an edge counts as sharp only with plain paper just outside it, because the
    borders of the printed squares never cancel perfectly. Points on the photo border are dropped: there the
    outline is the crop, not the flask.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    step = np.linalg.norm(np.diff(c, axis=0, append=c[:1]), axis=1)
    s = np.concatenate([[0], np.cumsum(step)])
    closed = np.vstack([c, c[:1]])
    u = np.arange(0, s[-1], 1.0)
    dense = np.column_stack([np.interp(u, s, closed[:, k]) for k in (0, 1)])
    sig = max(1.5, 0.0015 * s[-1])
    r = int(4 * sig)
    ker = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    ker /= ker.sum()
    smooth = np.column_stack([np.convolve(np.pad(dense[:, k], r, mode="wrap"), ker, "valid") for k in (0, 1)])
    tan = np.roll(smooth, -2, axis=0) - np.roll(smooth, 2, axis=0)
    nrm = np.column_stack([tan[:, 1], -tan[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    x, y = smooth.T
    if 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:   # make the normals point outwards
        nrm = -nrm
    idx = np.linspace(0, len(dense), min(n, len(dense)), endpoint=False).astype(int)
    p, nr = dense[idx], nrm[idx]
    # findContours returns the outermost ON pixels; the boundary is half a pixel further out
    p = p + 0.5 * nr
    h, w = gray.shape
    inside = (p[:, 0] > 3) & (p[:, 0] < w - 4) & (p[:, 1] > 3) & (p[:, 1] < h - 4)
    clipped = bool(np.mean(~inside) > 0.005)
    p, nr = p[inside], nr[inside]

    off = np.arange(-search - 4, search + 7.01, 0.5)                # + = outwards
    gx = (p[:, :1] + nr[:, :1] * off).astype(np.float32)
    gy = (p[:, 1:] + nr[:, 1:] * off).astype(np.float32)
    prof = cv2.remap(gray.astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inked = np.zeros_like(prof) if ink is None else \
        cv2.remap(ink, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sm = cv2.GaussianBlur(prof, (0, 0), 1.6, sigmaY=0.01)
    grad = np.zeros_like(sm)
    grad[:, 1:-1] = sm[:, 2:] - sm[:, :-2]                          # per px: bright outside is positive
    ok = np.abs(off) <= search
    shift = np.full(len(p), np.nan)
    for i in range(len(p)):
        g = np.where(ok, grad[i], -np.inf)
        if g.max() < 6.0:
            continue
        # outermost clear step: anything further in is seen through the glass
        j = int(np.nonzero(g >= 0.5 * g.max())[0][-1])
        while j > 0 and g[j - 1] > g[j]:
            j -= 1
        bg = float(np.median(prof[i, j + 6:j + 13]))
        dk = float(prof[i, max(0, j - 7):j + 1].min())
        if bg - dk < 12 or inked[i, max(0, j - 2):j + 11].max() > 0.05:
            continue
        lev = 0.5 * (bg + dk)
        for k in range(min(j + 7, len(off) - 1), max(j - 7, 0), -1):
            a, b = prof[i, k], prof[i, k - 1]
            if a >= lev > b:
                shift[i] = off[k] - 0.5 * (a - lev) / (a - b)
                break
    sharp = np.isfinite(shift)
    usual = float(np.median(shift[sharp])) if sharp.sum() >= 20 else 0.0
    pts = p + nr * np.where(sharp, shift, usual)[:, None]
    return pts, np.where(sharp, 1.0, 0.15), clipped


# ----------------------------------------------------------------------------
# 3-D fit
# ----------------------------------------------------------------------------

# Where (fraction of the height) the fitted profile may bend away from straight sides
BEND = np.array([0.0, 0.04, 0.09, 0.16, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93])


@dataclass
class FlaskFit:
    axis_xy: np.ndarray       # where the flask's axis meets the board, mm
    height: float
    z: np.ndarray             # heights of the fitted circles, mm
    r: np.ndarray             # their radii, mm
    rim_od: float
    neck_od: float
    body_od: float
    rim_z: float
    neck_z: float
    body_z: float
    rms_mm: float             # RMS distance of the sharp silhouette rays from the surface
    support: dict             # feature -> number of sharp rays that touch it
    elevation_deg: float
    pose: BoardPose

    def circle(self, z, r, n=90):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return self.pose.project(np.column_stack([self.axis_xy[0] + r * np.cos(a),
                                                  self.axis_xy[1] + r * np.sin(a), np.full(n, z)]))

    def diameter_ends(self, z, r):
        """Image points of the diameter that faces the camera squarely."""
        v = self.axis_xy - self.pose.center[:2]
        side = np.array([v[1], -v[0]]) / np.linalg.norm(v)
        p = self.pose.project([[*(self.axis_xy - r * side), z], [*(self.axis_xy + r * side), z]])
        p = p[np.argsort(p[:, 0])]
        return tuple(map(float, p[0])), tuple(map(float, p[1]))


def _ray_gaps(C, d, x0, y0, zk, rk):
    """Signed distance (mm) from the solid to each ray's closest point, and its height.

    The solid is the stack of circles (zk, rk) joined by straight sides, with a flat
    top and base. Zero = the ray just touches it; negative = the ray cuts into it.
    """
    H = zk[-1]
    dh2 = np.maximum(d[:, 0] ** 2 + d[:, 1] ** 2, 1e-9)
    tc = ((x0 - C[0]) * d[:, 0] + (y0 - C[1]) * d[:, 1]) / dh2        # passes the axis here
    reach = 1.6 * rk.max() / np.sqrt(dh2)
    t = tc[:, None] + reach[:, None] * np.linspace(-1, 1, 81)[None]
    # plus the exact crossing of every circle's plane, where the surface has its edges
    dz = np.where(np.abs(d[:, 2]) < 1e-6, 1e-6, d[:, 2])
    tk = (zk[None] - C[2]) / dz[:, None]
    t = np.hstack([t, np.clip(tk, tc[:, None] - 3 * reach[:, None], tc[:, None] + 3 * reach[:, None])])
    z = C[2] + t * d[:, 2:3]
    rho = np.hypot(C[0] + t * d[:, :1] - x0, C[1] + t * d[:, 1:2] - y0)
    side = rho - np.interp(z, zk, rk)
    cap = np.maximum(z - H, -z)
    cap = np.where(np.abs(cap) < 1e-7, 0.0, cap)    # rounding must not put an edge point outside
    # Inside, depth counts sideways. The plain distance to the surface would be tiny
    # anywhere in a thin lip, and a far too wide but paper-thin lip would then fit.
    gap = np.where(cap > 0, np.where(side > 0, np.hypot(side, cap), cap), np.maximum(side, 5.0 * cap))
    j = np.argmin(gap, axis=1)
    i = np.arange(len(d))
    return gap[i, j], z[i, j]


def _profile(q, heel, bend=None):
    """Shape parameters -> circles (z, r).

    q = H, body radius, body height/H, shoulder height/H, neck radius, lip radius,
        lip edge thickness, lip underside height.
    The top circle equals the lip: without that, a lip closing into a cone towards
    the camera has the same silhouette as a flat rim but is several mm taller.
    """
    H, rb, ub, us, rn, rl, edge, under = q
    z = np.array([0, ub * H, us * H, H - edge - under, H - edge, H])
    r = np.array([heel * rb, rb, rn, rn, rl, rl])
    if bend is None:
        return z, r
    zb = BEND[1:] * H
    zz = np.unique(np.concatenate([z, zb[zb < z[3]]]))
    rr = np.interp(zz, z, r)
    below = zz <= z[3]                              # the lip has its own parameters
    rr[below] += np.interp(zz[below] / H, BEND, bend)
    rr = np.maximum(rr, 1.0)
    rr[0] = heel * rr[1:][zz[1:] < 0.5 * H].max()
    return zz, rr


def fit_flask(points, weights, pose: BoardPose, heel_ratio=HEEL_RATIO) -> FlaskFit:
    """Fit the flask standing on the board to its (undistorted) outline points."""
    from scipy.optimize import least_squares

    if not 0.5 <= heel_ratio <= 1.0:
        raise CharucoError("Heel ratio must be between 0.5 and 1.")
    if len(points) < 60:
        raise CharucoError("Too little of the flask outline is visible.")
    C, d = pose.center, pose.rays(points)
    w = np.asarray(weights, float)

    # --- start values: the rays that meet the board nearest the camera touch the
    #     front of the heel; the widest rays give the body radius, which puts the axis
    #     behind that point; then the outline is read off in the plane of the axis.
    down = d[:, 2] < -1e-3
    hit = C[:2] + d[:, :2] * (-C[2] / np.where(down, d[:, 2], -1e-3))[:, None]
    dist = np.where(down, np.linalg.norm(hit - C[:2], axis=1), np.inf)
    near = np.argsort(dist)[:max(5, len(dist) // 60)]
    if not np.isfinite(dist[near]).all():
        raise CharucoError("The flask's base is not visible on the board.")
    front = np.median(hit[near], axis=0)
    away = (front - C[:2]) / np.linalg.norm(front - C[:2])
    dh = np.linalg.norm(d[:, :2], axis=1)
    rb = 40.0
    for _ in range(5):
        x0, y0 = front + heel_ratio * rb * away
        off = np.abs((x0 - C[0]) * d[:, 1] - (y0 - C[1]) * d[:, 0]) / dh
        rb = float(np.percentile(off, 98))
    zc = C[2] + ((x0 - C[0]) * d[:, 0] + (y0 - C[1]) * d[:, 1]) / dh ** 2 * d[:, 2]
    H = float(np.percentile(zc, 99))
    if not (5 < rb < 400 and 10 < H < 1000):
        raise CharucoError("The outline does not look like a flask standing on the board.")

    def near_z(f, pct):
        sel = np.abs(zc / H - f) < 0.03
        return float(np.percentile(off[sel], pct)) if sel.sum() >= 3 else 0.45 * rb

    rn = min(near_z(f, 50) for f in (0.68, 0.74, 0.80, 0.86))
    top = zc > 0.9 * H
    rl = float(np.clip(np.percentile(off[top], 97) if top.any() else rn, 1.02 * rn, 1.5 * rn))
    lo = np.array([-np.inf, -np.inf, 0.6 * H, 0.6 * rb, 0.02, 0.40, 0.4 * rn, 0.8 * rn, 0.8, 0.3])
    hi = np.array([np.inf, np.inf, 1.3 * H, 1.4 * rb, 0.38, 0.88, 1.7 * rn, 2.2 * rl, 0.05 * H, 0.10 * H])
    opts = dict(loss="soft_l1", f_scale=0.25, x_scale="jac", max_nfev=60)

    # Stage 1: straight-sided flask; the best of a few shoulder heights and lip widths
    half = slice(None, None, 2)

    def res1(p):
        return w[half] * _ray_gaps(C, d[half], p[0], p[1], *_profile(p[2:], heel_ratio))[0]

    best = None
    for us, lip in ((0.62, 1.0), (0.75, 1.0), (0.75, 1.2), (0.68, 0.9)):
        p0 = np.clip([x0, y0, H, rb, 0.12, us, rn, lip * rl, 0.018 * H, 0.02 * H], lo + 1e-6, hi - 1e-6)
        sol = least_squares(res1, p0, bounds=(lo, hi), **opts)
        if best is None or sol.cost < best.cost:
            best = sol

    # Stage 2: let the sides curve. Small smooth departures only, so that radii no ray
    # touches (just below the lip, when looking down) stay with the stage 1 shape.
    n1, scale = len(best.x), np.sqrt(len(points) / 400.0)
    D2 = np.diff(np.eye(len(BEND)), 2, axis=0)

    def res2(p):
        b = p[n1:]
        gap = _ray_gaps(C, d, p[0], p[1], *_profile(p[2:n1], heel_ratio, b))[0]
        return np.concatenate([w * gap, 0.10 * scale * b, 0.25 * scale * (D2 @ b)])

    lim = np.full(len(BEND), 0.25 * rb)
    sol = least_squares(res2, np.concatenate([np.clip(best.x, lo + 1e-6, hi - 1e-6), np.zeros(len(BEND))]),
                        bounds=(np.concatenate([lo, -lim]), np.concatenate([hi, lim])), **opts)
    x, y = sol.x[:2]
    z, r = _profile(sol.x[2:n1], heel_ratio, sol.x[n1:])
    H = float(z[-1])

    u = np.linspace(0, 1, 561)
    ru = np.interp(u * H, z, r)
    low, mid = u <= 0.40, (u >= 0.60) & (u * H <= z[-3] + 1e-6)
    i_body = int(np.argmax(np.where(low, ru, 0)))
    cyl = mid & (ru <= 1.015 * ru[mid].min() + 0.1)                 # same neck definition as geometry.py

    gap, zg = _ray_gaps(C, d, x, y, z, r)
    sharp = w > 0.5
    touch = sharp & (np.abs(gap) < 1.0)
    u_g = zg / H
    support = {
        "rim_od": int(np.sum(touch & (zg >= z[-2] - 1.0) & (zg <= H - 1e-3))),
        "neck_od": int(np.sum(touch & (u_g >= u[cyl].min() - .02) & (u_g <= u[cyl].max() + .02))),
        "body_od": int(np.sum(touch & (np.abs(u_g - u[i_body]) < .08))),
        "height": int(np.sum(touch & (zg > H - 1e-3))),
    }
    rms = float(np.sqrt(np.mean(gap[sharp] ** 2))) if sharp.any() else float("inf")
    return FlaskFit(np.array([x, y]), H, z, r, 2 * float(r[-1]), 2 * float(np.median(ru[cyl])),
                    2 * float(ru[i_body]), float((z[-1] + z[-2]) / 2), float(np.median(u[cyl]) * H),
                    float(u[i_body] * H), rms, support, pose.elevation_deg([x, y, H / 2]), pose)


def fit_problems(fit: FlaskFit, image_size) -> dict:
    """Why each dimension should not be trusted: key -> list of reasons (empty = fine)."""
    out = {k: [] for k in MIN_SUPPORT}
    every = []
    limit = MAX_POSE_RMS_PX * max(1.0, max(image_size) / 1600.0)
    if fit.pose.rms_px > limit:
        every.append(f"board pose is poor ({fit.pose.rms_px:.1f} px): board not flat, wrong print or wrong camera file")
    if fit.elevation_deg > MAX_ELEVATION_DEG:
        every.append(f"camera looks down at {fit.elevation_deg:.0f} deg; keep it below {MAX_ELEVATION_DEG:.0f}")
    if fit.rms_mm > MAX_FIT_RMS_MM:
        every.append(f"outline does not fit an upright round flask ({fit.rms_mm:.2f} mm RMS)")
    x, y = fit.axis_xy
    if not (0 <= x <= SQUARES_X * SQUARE_MM and -SQUARES_Y * SQUARE_MM <= y <= 0):
        every.append("flask is not standing on the board")
    for k in out:
        out[k] += every
        if fit.support[k] < MIN_SUPPORT[k]:
            tip = ("; move the flask or turn the board so that white paper is behind the widest part"
                   if k == "body_od" else "")
            out[k].append(f"only {fit.support[k]} sharp edge points here{tip}")
    if out["rim_od"] and not out["height"]:
        out["height"].append("rim is not reliable, and the height depends on it")
    return out
