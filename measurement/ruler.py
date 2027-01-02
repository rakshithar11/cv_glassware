"""Automatic ruler scale estimation: an independent px/mm reference.

A millimetre scale is a periodic signal. Averaging intensity across a narrow
strip laid along the ruler gives a 1-D profile whose dominant spatial period is
the number of pixels per millimetre. The method:

  1. Scan narrow strips (both orientations) outside the flask silhouette and
     score each segment by its spectral peak-to-background ratio for periods
     of 2.5-12 px.
  2. Reject periodic textures that are not rulers:
       * a display pixel grid / moire is periodic in BOTH orientations with the
         same period; a ruler is periodic along one axis only;
       * inch scales (1/16") have a binary tick hierarchy (long ticks every
         2, 4, 8, 16 periods); metric scales have long ticks every 5 and 10.
  3. Grow the winning strip into the longest run with a consistent period,
     and measure the local period every 32 px along it.
  4. Fit a linear model  p(s) = p0 + k*(s - s0)  of local px/mm against the
     position s along the ruler. A non-zero k is perspective (the ruler, and
     anything beside it, gets nearer to or farther from the camera along its
     length). Distance between two positions s1, s2 in mm is then
         L = integral ds / p(s) = ln(p(s2)/p(s1)) / k      (k != 0)

The scale applies to the plane of the ruler. It equals the flask's scale only
if the ruler is at the same distance from the camera as the flask's axis.
That is an assumption of the photograph and is reported, not hidden.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

PMIN, PMAX = 2.5, 12.0


@dataclass
class RulerScale:
    px_per_mm: float              # mean scale over the measured run
    p0: float                     # local px/mm at s0
    k: float                      # d(px/mm)/d(px) along the ruler
    s0: float                     # reference position (px) along the ruler axis
    orientation: str              # "vertical" (s = y) or "horizontal" (s = x)
    strip: tuple                  # (x0, y0, x1, y1) of the measured strip
    length_mm: float
    snr: float
    metric_score: float
    fit_resid_pct: float          # RMS residual of the local-scale fit, %
    local: list = field(default_factory=list)  # [(s, px_per_mm)]

    @property
    def trend_pct_per_100mm(self) -> float:
        """Relative change of px/mm over 100 mm of ruler, in %.
        (k is per px; 100 mm = 100*p0 px; relative to p0 -> 100*k, x100 for %)."""
        return 100.0 * self.k * 100.0

    def scale_at(self, s: float) -> float:
        return float(self.p0 + self.k * (s - self.s0))

    def mm_between(self, s1: float, s2: float) -> float:
        a, b = self.scale_at(s1), self.scale_at(s2)
        if abs(self.k) < 1e-7 or a <= 0 or b <= 0:
            return abs(s2 - s1) / self.px_per_mm
        return abs(np.log(b / a) / self.k)


# ----------------------------------------------------------------------------
def _highpass(profile, k=15):
    ker = np.ones(k) / k
    base = np.convolve(np.pad(profile, k, mode="edge"), ker, mode="same")[k:-k]
    return profile - base


def _spectrum(sig, nfft=8192):
    sig = (sig - sig.mean()) * np.hanning(len(sig))
    P = np.abs(np.fft.rfft(sig, nfft)) ** 2
    return np.fft.rfftfreq(nfft), P


def _peak(f, P, pmin=PMIN, pmax=PMAX):
    band = (f >= 1 / pmax) & (f <= 1 / pmin)
    if not band.any():
        return None, 0.0
    idx = np.nonzero(band)[0]
    i = idx[np.argmax(P[idx])]
    if i in (idx[0], idx[-1]):  # peak on the band edge = leakage, not a ruler
        return None, 0.0
    a, b, c = np.log(P[i - 1:i + 2] + 1e-12)
    den = a - 2 * b + c
    di = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    return f[i] + di * (f[1] - f[0]), float(P[i] / (np.median(P[idx]) + 1e-12))


def _power_at(f, P, f0, tol=0.04):
    sel = np.abs(f - f0) <= tol * f0 + (f[1] - f[0])
    return float(P[sel].max()) if sel.any() else 0.0


def _metric_score(img, x0, strip_w, a, b, fpk, band_mm=7.0):
    """log((P5+P10)/P2) over strips within +-band_mm of the tick strip (>0 = metric).

    The 5 and 10 mm ticks are longer than the 1 mm ticks, so they have to be
    looked for a few millimetres to the side. The search band is therefore set in
    mm (never below 30 px): a fixed 30 px covers 7 mm at 4.4 px/mm but only 3 mm
    at 9.5 px/mm, which made close-up rulers look non-metric.
    """
    band = max(30, int(round(band_mm / fpk)))  # 1/fpk = px per mm
    p2 = p5 = p10 = 0.0
    W = img.shape[1]
    for xo in range(max(0, x0 - band), min(W - 6, x0 + band), 4):
        prof = img[a:b, xo:xo + 6].mean(axis=1)
        f, P = _spectrum(_highpass(prof, 61), 1 << 15)
        p2 += _power_at(f, P, fpk / 2)
        p5 += _power_at(f, P, fpk / 5)
        p10 += _power_at(f, P, fpk / 10)
    return float(np.log((p5 + p10 + 1e-9) / (p2 + 1e-9)))


def _is_texture(img, x0, strip_w, a, b, fpk, offset_mm=15.0, rel=0.2):
    """True if the same period is also strong ~15 mm away on BOTH sides of the
    strip. Ruler ticks are only a few mm long, so at least one side (the
    background beyond the ruler edge) must be aperiodic; a display pixel grid,
    moire or fabric repeats everywhere."""
    W = img.shape[1]
    d = int(round(offset_mm / fpk))  # 1/fpk = px per mm

    def power(xs):
        if xs < 0 or xs + strip_w > W:
            return 0.0
        f, P = _spectrum(_highpass(img[a:b, xs:xs + strip_w].mean(axis=1)), 1 << 15)
        return _power_at(f, P, fpk, tol=0.02)

    main = power(x0)
    if main <= 0:
        return True
    return power(x0 - d) > rel * main and power(x0 + d) > rel * main


def _local_periods(prof, exs, fpk, min_snr, win=128, step=32):
    out = []
    H = len(prof)
    for c in range(win // 2, H - win // 2, step):
        lo, hi = c - win // 2, c + win // 2
        if exs[lo:hi].any():
            continue
        f, P = _spectrum(_highpass(prof[lo:hi]), 1 << 14)
        fl, s = _peak(f, P)
        if fl is not None and s > min_snr / 3 and abs(fl / fpk - 1) < 0.06:
            out.append((c, 1 / fl))
    return out


def _grow_run(local, seed, step=32):
    if not local:
        return []
    centers = np.array([c for c, _ in local])
    runs = np.split(np.arange(len(centers)), np.nonzero(np.diff(centers) > 2 * step)[0] + 1)
    run = min(runs, key=lambda r: 0 if centers[r[0]] <= seed <= centers[r[-1]]
              else np.min(np.abs(centers[r] - seed)))
    return [local[i] for i in run]


def _scan(gray, excl, strip_w, seg_len, min_snr):
    cands = []
    for orient in ("vertical", "horizontal"):
        img = gray if orient == "vertical" else gray.T
        ex = excl if orient == "vertical" else excl.T
        H, W = img.shape
        for x0 in range(0, W - strip_w, strip_w // 2):
            prof = img[:, x0:x0 + strip_w].mean(axis=1)
            exs = ex[:, x0:x0 + strip_w].max(axis=1) > 0
            for y0 in range(0, H - seg_len + 1, seg_len // 4):
                if exs[y0:y0 + seg_len].any():
                    continue
                f, P = _spectrum(_highpass(prof[y0:y0 + seg_len]), 4096)
                fpk, snr = _peak(f, P)
                if fpk is not None and snr >= min_snr:
                    cands.append((snr, orient, x0, y0, fpk))
    cands.sort(key=lambda c: -c[0])
    return cands


def estimate_ruler_scale(image_bgr, exclude_mask=None, strip_w=10, seg_len=160,
                         min_snr=25.0, min_len_mm=35.0, top_k=40,
                         max_resid_pct=1.0, max_trend_pct=20.0, min_metric=1.2,
                         min_tick_rms=5.0, strong_tick_rms=20.0):
    """Return a RulerScale or None if no trustworthy metric ruler is found.

    Quality gates (all must pass): metric tick structure score >= min_metric,
    RMS residual of the local-scale fit <= max_resid_pct, and perspective trend
    |dp/p| <= max_trend_pct per 100 mm (larger values were only ever produced
    by false detections on the reference set), and tick contrast RMS >=
    min_tick_rms grey levels (real ticks measured 7.8-27; screen moire 0.7-3.5).
    A strip whose period also occurs in the other orientation anywhere in the photo
    is rejected as a texture, unless its ticks exceed strong_tick_rms (close-up
    rulers measure 27-47, moire and other false locks at most 11).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    excl = np.zeros((h, w), np.uint8) if exclude_mask is None else \
        cv2.dilate(exclude_mask, np.ones((25, 25), np.uint8))

    cands = _scan(gray, excl, strip_w, seg_len, min_snr)

    # Periods found in both orientations = 2-D texture (screen grid / moire).
    # Rows: period, start along the strip's own axis, strip position across it.
    pv = np.array([(1 / c[4], c[3], c[2]) for c in cands if c[1] == "vertical"]).reshape(-1, 3)
    ph = np.array([(1 / c[4], c[3], c[2]) for c in cands if c[1] == "horizontal"]).reshape(-1, 3)

    def is_grid(p, orient, x0, y0, tick_rms):
        other = ph if orient == "vertical" else pv
        same = np.abs(other[:, 0] / p - 1) < 0.015
        if same.sum() < 3:
            return False
        if tick_rms < strong_tick_rms:
            return True
        # Printed ticks this strong are never moire, and a screen behind the flask can
        # match their period by chance: count only texture at the strip itself.
        centred = np.abs(other[:, 1] + seg_len / 2 - (x0 + strip_w / 2)) <= 0.4 * seg_len
        alongside = (other[:, 2] >= y0 - strip_w) & (other[:, 2] <= y0 + seg_len)
        return np.sum(same & centred & alongside) >= 3

    best = None
    tried = set()
    for snr, orient, x0, y0, fpk in cands:
        key = (orient, x0 // 20, round(1 / fpk, 1))
        if key in tried:
            continue
        tried.add(key)
        if len(tried) > top_k:
            break
        img = gray if orient == "vertical" else gray.T
        seg = _highpass(img[y0:y0 + seg_len, x0:x0 + strip_w].mean(axis=1))
        if is_grid(1 / fpk, orient, x0, y0, seg.std()):
            continue
        ex = excl if orient == "vertical" else excl.T
        prof = img[:, x0:x0 + strip_w].mean(axis=1)
        exs = ex[:, x0:x0 + strip_w].max(axis=1) > 0
        run = _grow_run(_local_periods(prof, exs, fpk, min_snr), y0 + seg_len // 2)
        if len(run) < 4:
            continue
        a, b = int(run[0][0] - 64), int(run[-1][0] + 64)
        sig = _highpass(prof[a:b])
        if sig.std() < min_tick_rms:      # low-amplitude ripple: screen moire, not ticks
            continue
        f, P = _spectrum(sig, 1 << 15)
        fpk2, snr2 = _peak(f, P)
        if fpk2 is None:
            continue
        p = 1 / fpk2
        length_mm = (b - a) / p
        if length_mm < min_len_mm:
            continue
        metric = _metric_score(img, x0, strip_w, a, b, fpk2)
        if metric < min_metric or _is_texture(img, x0, strip_w, a, b, fpk2):
            continue
        cs_ = np.array([c for c, _ in run], float)
        ps_ = np.array([q for _, q in run], float)
        k_, p0_ = np.polyfit(cs_ - cs_.mean(), ps_, 1)
        res_ = 100 * np.sqrt(np.mean((ps_ - (p0_ + k_ * (cs_ - cs_.mean()))) ** 2)) / p0_
        if res_ > max_resid_pct or abs(1e4 * k_) > max_trend_pct:  # 1e4*k = trend % per 100 mm
            continue
        score = length_mm * np.log(snr2) * min(metric, 3.0)
        if best is None or score > best[0]:
            best = (score, orient, x0, a, b, p, snr2, run, metric)
    if best is None:
        return None

    _, orient, x0, a, b, p, snr2, run, metric = best
    cs = np.array([c for c, _ in run], float)
    ps = np.array([q for _, q in run], float)
    s0 = float(cs.mean())
    k, p0 = np.polyfit(cs - s0, ps, 1)
    resid = ps - (p0 + k * (cs - s0))
    rect = (x0, a, x0 + strip_w, b) if orient == "vertical" else (a, x0, b, x0 + strip_w)
    return RulerScale(px_per_mm=float(p), p0=float(p0), k=float(k), s0=s0,
                    orientation=orient, strip=rect, length_mm=float((b - a) / p),
                    snr=float(snr2), metric_score=float(metric),
                    fit_resid_pct=float(100 * np.sqrt(np.mean(resid ** 2)) / p0),
                    local=[(float(c), float(q)) for c, q in run])
