"""Synthetic 3-D photographs of the ChArUco board, with and without a flask on it.

Written independently of measurement/charuco.py's fit: the board is ray-traced
through the distorted lens, and the flask is drawn as filled hulls of its projected
circles (cv2.projectPoints). Through the glass the board is shown shifted and
magnified, as refraction does, so corners seen there are wrong on purpose.
"""

import cv2
import numpy as np

from measurement import charuco as ch

SIZE = (1200, 1600)
K_TRUE = np.array([[1510.0, 0, 607.0], [0, 1504.0, 790.0], [0, 0, 1]])
DIST_TRUE = np.array([0.09, -0.16, 0.0008, -0.0006, 0.0])

# (height above the board, radius) in mm: the drawing's flask, heel = 0.95 x body
NOMINAL = [(0, 40.375), (6, 41.8), (18, 42.5), (105, 17), (135, 17), (137.5, 21), (140, 21)]
CENTER = (105.0, -75.0)       # middle of the board


def flask(height=140.0, rim=42.0, neck=34.0, body=85.0, heel=0.95):
    b, k = body / 2, height / 140.0
    return [(0, heel * b), (6, b * (heel + 0.7 * (1 - heel))), (18, b), (105 * k, neck / 2),
            (height - 5, neck / 2), (height - 2.5, rim / 2), (height, rim / 2)]


def look_at(azimuth, elevation, distance, target, roll=0.0):
    """World -> camera rotation and translation."""
    a, e = np.radians([azimuth, elevation])
    eye = np.array(target) + distance * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
    f = np.array(target) - eye
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.vstack([right, np.cross(f, right), f])
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ eye


def _texture(px_per_mm=12):
    w, h = int(ch.SQUARES_X * ch.SQUARE_MM * px_per_mm), int(ch.SQUARES_Y * ch.SQUARE_MM * px_per_mm)
    m = 12 * px_per_mm
    img = np.full((h + 2 * m, w + 2 * m), 245, np.uint8)
    b = ch.make_board().generateImage((w, h), marginSize=0, borderBits=1)
    img[m:m + h, m:m + w] = np.where(b > 127, 245, 25)
    return img, px_per_mm, m


_TEX = None


def render(R, t, profile=None, center=CENTER, size=SIZE, K=K_TRUE, dist=DIST_TRUE,
           noise=2.0, blur=0.7, seed=0):
    """Return (BGR photo, true flask mask or None)."""
    global _TEX
    if _TEX is None:
        _TEX = _texture()
    tex, s, m = _TEX
    w, h = size
    ss = 2                                                   # supersampling
    gx, gy = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5, (np.arange(h * ss) + 0.5) / ss - 0.5)
    und = cv2.undistortPoints(np.stack([gx, gy], -1).reshape(-1, 1, 2).astype(np.float64), K, dist,
                              None, None, None).reshape(-1, 2)
    d = np.column_stack([und, np.ones(len(und))]) @ R
    C = -R.T @ t
    k = -C[2] / np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
    X, Y = C[0] + k * d[:, 0], C[1] + k * d[:, 1]
    X[k < 0] = Y[k < 0] = 1e6

    def paper(x, y):
        u, v = (x * s + m - 0.5).astype(np.float32), (-y * s + m - 0.5).astype(np.float32)
        return cv2.remap(tex, u.reshape(h * ss, w * ss), v.reshape(h * ss, w * ss), cv2.INTER_LINEAR,
                         borderValue=215).astype(np.float32)

    img = paper(X, Y)
    mask = None
    if profile is not None:
        z = np.unique(np.concatenate([np.linspace(0, profile[-1][0], 180), [p[0] for p in profile]]))
        r = np.interp(z, [p[0] for p in profile], [p[1] for p in profile])
        a = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        # fillConvexPoly also paints the pixels its border touches, half a pixel too wide:
        # draw much finer than needed so that this stays below 0.1 px
        fine = 3
        big = np.zeros((h * ss * fine, w * ss * fine), np.uint8)
        rings = []
        for zi, ri in zip(z, r):
            pts = np.column_stack([center[0] + ri * np.cos(a), center[1] + ri * np.sin(a), np.full(240, zi)])
            uv = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], t, K, dist)[0].reshape(-1, 2)
            rings.append((uv + 0.5) * ss * fine - 0.5)
        for p, q in zip(rings[:-1], rings[1:]):
            hull = cv2.convexHull(np.vstack([p, q]).astype(np.float32))
            cv2.fillConvexPoly(big, np.round(hull * 16).astype(np.int32), 255, cv2.LINE_8, 4)
        big = big[fine // 2::fine, fine // 2::fine]
        glass = paper(center[0] + 0.8 * (X - center[0]) + 9, center[1] + 0.8 * (Y - center[1]) - 6)
        depth = cv2.distanceTransform(big, cv2.DIST_L2, 5) / ss   # px inside the outline
        wall = np.clip(1 - depth / 9.0, 0, 1) ** 0.6              # dark band at the glass edge
        glass = (0.75 * glass + 45) * (1 - 0.8 * wall)
        img = np.where(big > 0, glass, img)
        mask = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        mask = (mask > 127).astype(np.uint8) * 255
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), mask


def yolo_like(mask, seed=0):
    """The true mask with the kind of boundary error YOLO makes: dilated and wavy by 1-3 px."""
    noise = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, mask.shape), (0, 0), 12)
    noise *= 1.2 / noise.std()
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5) - cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return (dist < 1.5 + noise).astype(np.uint8) * 255


def calibration_views():
    """15 hand-held looking photos of the empty board."""
    rng = np.random.default_rng(3)
    for i in range(15):
        az, el = rng.uniform(-180, 180), rng.uniform(38, 85)
        R, t = look_at(az, el, rng.uniform(330, 480), (rng.uniform(70, 140), rng.uniform(-100, -50), 0),
                       rng.uniform(-25, 25))
        yield f"view{i:02d}", render(R, t, seed=100 + i)[0]
