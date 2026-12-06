"""Silhouette geometry: axis alignment, sub-pixel edge refinement, width profile
and extraction of the drawing features (rim, neck, body, height) in pixels.

All measurements are made in an *axis-aligned frame*: the image is rotated so the
flask's symmetry axis is vertical with the rim at the top. Rotation preserves
distances, so pixel lengths in this frame equal pixel lengths in the photo.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Axis alignment
# ----------------------------------------------------------------------------

def _rotate(img, angle_deg, center, out_size, interp):
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    # translate so the rotated content is centred in out_size
    M[0, 2] += out_size[0] / 2 - center[0]
    M[1, 2] += out_size[1] / 2 - center[1]
    # Masks must get a zero border: replicating would smear a mask that touches
    # the image edge across the whole canvas.
    border = cv2.BORDER_CONSTANT if interp == cv2.INTER_NEAREST else cv2.BORDER_REPLICATE
    return cv2.warpAffine(img, M, out_size, flags=interp, borderMode=border,
                          borderValue=0), M


def _row_extents(mask):
    """Left/right mask extents per row (NaN where the row is empty)."""
    h, w = mask.shape
    on = mask > 0
    any_on = on.any(axis=1)
    left = np.where(any_on, on.argmax(axis=1), np.nan).astype(float)
    right = np.where(any_on, w - 1 - on[:, ::-1].argmax(axis=1), np.nan).astype(float)
    return left, right


@dataclass
class AlignedFlask:
    gray: np.ndarray          # rotated grayscale image
    mask: np.ndarray          # rotated mask
    M: np.ndarray             # 2x3 affine: original -> aligned
    Minv: np.ndarray          # 2x3 affine: aligned -> original
    angle_deg: float          # rotation applied (deg, CCW positive as in OpenCV)
    border_clipped: dict = field(default_factory=dict)  # which flask ends touch the image border


def align_flask(image_bgr, mask):
    """Rotate so the symmetry axis is vertical and the rim (narrow end) is on top."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()

    # 1) PCA of mask pixels gives the long axis.
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, np.argmax(evals)]
    angle = np.degrees(np.arctan2(major[1], major[0]))  # angle of major axis vs +x
    rot = angle - 90.0  # rotate so the major axis is vertical

    diag = int(np.ceil(np.hypot(h, w))) + 4
    size = (diag, diag)

    # 2) Refine with the mid-line: for a solid of revolution the per-row midpoints
    #    lie on a straight vertical line once aligned.
    for _ in range(3):
        m_r, _ = _rotate(mask, rot, (cx, cy), size, cv2.INTER_NEAREST)
        l, r = _row_extents(m_r)
        valid = np.isfinite(l)
        rows = np.nonzero(valid)[0]
        if len(rows) < 20:
            break
        lo, hi = rows[0], rows[-1]
        sel = np.arange(lo + int(0.1 * (hi - lo)), hi - int(0.1 * (hi - lo)))
        sel = sel[valid[sel]]
        mid = (l[sel] + r[sel]) / 2
        slope = np.polyfit(sel, mid, 1)[0]  # d(mid_x)/dy
        corr = np.degrees(np.arctan(slope))
        rot -= corr  # OpenCV positive angle = CCW
        if abs(corr) < 0.02:
            break

    m_r, M = _rotate(mask, rot, (cx, cy), size, cv2.INTER_NEAREST)
    # 3) Rim must be on top: the top quarter is narrower than the bottom quarter.
    l, r = _row_extents(m_r)
    rows = np.nonzero(np.isfinite(l))[0]
    lo, hi = rows[0], rows[-1]
    q = max(1, (hi - lo) // 4)
    top_w = np.nanmean((r - l)[lo:lo + q])
    bot_w = np.nanmean((r - l)[hi - q:hi])
    if top_w > bot_w:
        rot += 180.0
        m_r, M = _rotate(mask, rot, (cx, cy), size, cv2.INTER_NEAREST)

    g_r, _ = _rotate(gray, rot, (cx, cy), size, cv2.INTER_CUBIC)
    Minv = cv2.invertAffineTransform(M)

    # Which ends of the flask touch the original image border (clipped)?
    border = np.zeros((h, w), np.uint8)
    border[:2, :] = border[-2:, :] = 255
    border[:, :2] = border[:, -2:] = 255
    touch = cv2.bitwise_and(mask, border)
    clipped = {"rim": False, "base": False}
    if touch.any():
        ty, tx = np.nonzero(touch)
        pts = np.hstack([tx[:, None], ty[:, None], np.ones((len(tx), 1))]) @ M.T
        l, r = _row_extents(m_r)
        rows = np.nonzero(np.isfinite(l))[0]
        lo, hi = rows[0], rows[-1]
        span = hi - lo
        clipped["rim"] = bool(np.any(pts[:, 1] < lo + 0.08 * span))
        clipped["base"] = bool(np.any(pts[:, 1] > hi - 0.08 * span))
        clipped["side"] = bool(np.any((pts[:, 1] >= lo + 0.08 * span) & (pts[:, 1] <= hi - 0.08 * span)))

    return AlignedFlask(g_r, m_r, M, Minv, rot, clipped)


# ----------------------------------------------------------------------------
# Sub-pixel edge refinement
# ----------------------------------------------------------------------------

def refine_edges(gray, mask, search=6, min_grad=3.0):
    """Snap each row's left/right mask boundary to the true image edge.

    Against a bright background the glass wall is a dark band; the outer
    silhouette is the outermost bright->dark transition.
      1. Seed: maximum of the outward intensity gradient within +-`search` px
         of the YOLO boundary.
      2. Sub-pixel position: the half-level crossing between the local
         background level and the wall's minimum, by linear interpolation.
         Unlike the gradient peak, the half-level point of a blurred step does
         not shift with blur width or with the width of the dark wall band.
    Rows without a clear edge (gradient < min_grad, e.g. glass in front of a
    dark object) keep the YOLO boundary and are flagged.
    """
    l0, r0 = _row_extents(mask)
    gf = gray.astype(np.float32)
    g = cv2.GaussianBlur(gf, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    h, w = gray.shape
    # mask indices are pixel centres of the first/last ON pixel; the boundary
    # lies half a pixel outside
    left = l0 - 0.5
    right = r0 + 0.5
    lq = np.zeros(h, bool)
    rq = np.zeros(h, bool)

    def half_level(row, i, direction):
        """direction=+1: background on the left of i (left edge); -1: on the right."""
        n = len(row)
        bg_idx = [i - direction * k for k in range(3, 7)]
        dk_idx = [i + direction * k for k in range(0, 4)]
        if min(bg_idx + dk_idx) < 0 or max(bg_idx + dk_idx) >= n:
            return None
        bg = float(np.median(row[bg_idx]))
        dk = float(np.min(row[dk_idx]))
        if bg - dk < 2 * min_grad:
            return None
        lev = 0.5 * (bg + dk)
        # walk from the background side towards the wall, find first crossing
        x = i - direction * 3
        for _ in range(7):
            x2 = x + direction
            v1, v2 = row[x], row[x2]
            if v1 >= lev > v2:
                return x + direction * (v1 - lev) / (v1 - v2)
            x = x2
        return None

    for y in np.nonzero(np.isfinite(l0))[0]:
        row = gf[y]
        xl = int(l0[y])
        a, b = max(1, xl - search), min(w - 2, xl + search)
        seg = -gx[y, a:b + 1]
        if seg.size >= 3:
            i = int(np.argmax(seg))
            if seg[i] > min_grad:
                x = half_level(row, a + i, +1)
                if x is not None:
                    left[y] = x
                    lq[y] = True
        xr = int(r0[y])
        a, b = max(1, xr - search), min(w - 2, xr + search)
        seg = gx[y, a:b + 1]
        if seg.size >= 3:
            i = int(np.argmax(seg))
            if seg[i] > min_grad:
                x = half_level(row, a + i, -1)
                if x is not None:
                    right[y] = x
                    rq[y] = True
    return left, right, lq, rq


# ----------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------

@dataclass
class PixelFeatures:
    top: float                # y of rim top (aligned frame)
    bottom: float             # y of base bottom
    height_px: float
    rim_od_px: float
    rim_row: int
    neck_od_px: float
    neck_rows: tuple          # (start, end) rows of the neck cylinder
    body_od_px: float
    body_row: int
    rim_sagitta_px: float     # depth of the rim's top arc (ellipse semi-minor)
    base_sagitta_px: float
    view_elev_deg: float      # camera elevation estimated from the rim ellipse
    height_corr_px: float     # height corrected for viewing elevation
    left: np.ndarray          # refined edges per row
    right: np.ndarray
    edge_ok: np.ndarray       # rows where both edges were snapped to an image edge
    edge_ok_frac: dict        # fraction of refined rows per feature region
    axis_x: float


def _smooth(v, k=5):
    v = v.copy()
    good = np.isfinite(v)
    if good.sum() < k:
        return v
    idx = np.arange(len(v))
    v[~good] = np.interp(idx[~good], idx[good], v[good])
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    return np.array([np.median(vp[i:i + k]) for i in range(len(v))])


def _arc_sagitta(mask, xc, half, top=True):
    """Fit y = y0 -/+ b*sqrt(1-((x-xc)/a)^2) to the top (or bottom) mask boundary
    over the central part of the arc and return (b, y0). a = `half`."""
    on = mask > 0
    xs = np.arange(int(xc - 0.85 * half), int(xc + 0.85 * half) + 1)
    xs = xs[(xs >= 0) & (xs < mask.shape[1])]
    ys, us = [], []
    for x in xs:
        col = np.nonzero(on[:, x])[0]
        if len(col) == 0:
            continue
        y = col[0] if top else col[-1]
        u = np.sqrt(max(0.0, 1 - ((x - xc) / half) ** 2))
        ys.append(y)
        us.append(u)
    if len(ys) < 10:
        return 0.0, np.nan
    A = np.vstack([np.ones(len(us)), us]).T
    sol, *_ = np.linalg.lstsq(A, np.array(ys, float), rcond=None)
    y0, coef = sol
    b = -coef if top else coef
    return float(max(0.0, b)), float(y0)


def extract_features(af: AlignedFlask) -> PixelFeatures:
    left, right, lq, rq = refine_edges(af.gray, af.mask)
    ok = lq & rq
    raw_width = right - left
    rows = np.nonzero(np.isfinite(raw_width))[0]
    top_i, bot_i = rows[0], rows[-1]
    H = bot_i - top_i

    # Symmetry constraint. A solid of revolution has equal half-widths about its
    # axis. The axis is fitted as a line through rows where both edges are sharp
    # (upper 10-60 % of the height, away from the base and its background).
    # Where the mask leaks into a shadow / dark object, that side widens and the
    # halves disagree; a leak can only widen the mask, so the smaller half is used.
    mid = (left + right) / 2
    ys_all = np.arange(len(mid))
    clean = np.arange(top_i + int(0.1 * H), top_i + int(0.6 * H))
    clean = clean[ok[clean]]
    if len(clean) < 10:
        clean = np.arange(top_i + int(0.1 * H), top_i + int(0.6 * H))
    a1, a0 = np.polyfit(clean, mid[clean], 1)
    axis_line = a0 + a1 * ys_all
    lh, rh = axis_line - left, right - axis_line
    disagree = np.abs(lh - rh) > (0.02 * (right - left) + 3.0)
    half = np.where(disagree, np.minimum(lh, rh), (lh + rh) / 2)
    width = np.where(disagree, 2 * half, right - left)
    left = np.where(disagree & (lh > rh), axis_line - half, left)
    right = np.where(disagree & (rh > lh), axis_line + half, right)
    # a corrected row is trusted only if the kept side was a sharp edge
    kept_sharp = np.where(lh > rh, rq, lq)
    ok = np.where(disagree, kept_sharp, ok)
    axis_x = float(np.nanmedian(axis_line[rows]))
    ws = _smooth(width, 5)

    def region(a, b):
        return np.arange(top_i + int(a * H), top_i + int(b * H) + 1)

    # Rim: widest row in the top 10 %
    rr = region(0.0, 0.10)
    rr_ok = rr[ok[rr]]
    if len(rr_ok) >= 3:
        rr = rr_ok
    rim_row = int(rr[np.nanargmax(ws[rr])])
    rim_od = float(ws[rim_row])

    # Neck: the narrowest, near-constant part between the rim bead and the cone.
    nr = region(0.06, 0.40)
    wmin = np.nanmin(ws[nr])
    neck_sel = nr[ws[nr] <= wmin * 1.015 + 1.0]  # cylinder rows only (exclude bead / cone transitions)
    # keep the longest contiguous run
    runs = np.split(neck_sel, np.nonzero(np.diff(neck_sel) > 2)[0] + 1)
    neck_run = max(runs, key=len)
    neck_od = float(np.median(width[neck_run]))

    # Body: widest row in the bottom 40 %
    br = region(0.60, 1.0)
    br_ok = br[ok[br]]
    if len(br_ok) >= 5:          # prefer rows with at least one sharp edge
        br = br_ok
    body_row = int(br[np.nanargmax(ws[br])])
    body_od = float(ws[body_row])


    # Sub-pixel top/bottom: use the arc fits' extreme points
    rim_b, _ = _arc_sagitta(af.mask, axis_x, rim_od / 2, top=True)
    base_half = body_od / 2 * 0.75  # central part of the flat base only
    base_b, _ = _arc_sagitta(af.mask, axis_x, base_half, top=False)

    sin_e = np.clip(rim_b / (rim_od / 2), 0, 0.99)
    elev = float(np.degrees(np.arcsin(sin_e)))
    # Height between rim plane centre and base plane centre, de-foreshortened.
    # Apparent height = H*cos(e) + rim_sagitta + base_sagitta
    h_corr = (H - rim_b - base_b) / max(np.cos(np.radians(elev)), 1e-3)

    def frac(rr):
        rr = rr[(rr >= 0) & (rr < len(ok))]
        return float(ok[rr].mean()) if len(rr) else 0.0

    return PixelFeatures(
        top=float(top_i), bottom=float(bot_i), height_px=float(H),
        rim_od_px=rim_od, rim_row=rim_row,
        neck_od_px=neck_od, neck_rows=(int(neck_run[0]), int(neck_run[-1])),
        body_od_px=body_od, body_row=body_row,
        rim_sagitta_px=rim_b, base_sagitta_px=base_b,
        view_elev_deg=elev, height_corr_px=float(h_corr),
        left=left, right=right, edge_ok=ok,
        edge_ok_frac={"rim": frac(np.arange(rim_row - 3, rim_row + 4)),
                      "neck": frac(neck_run),
                      "body": frac(np.arange(body_row - 3, body_row + 4))},
        axis_x=axis_x,
    )
