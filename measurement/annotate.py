"""Visualisation: measurement lines, labels and a 4-panel summary."""

import cv2
import numpy as np

COLORS = {"height": (255, 120, 0), "rim_od": (0, 200, 255), "neck_od": (0, 255, 0),
          "body_od": (255, 0, 255)}


def _text(img, txt, org, scale, color, thick):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _arrow_line(img, p1, p2, color, t):
    p1 = tuple(int(round(v)) for v in p1)
    p2 = tuple(int(round(v)) for v in p2)
    cv2.arrowedLine(img, p1, p2, color, t, cv2.LINE_AA, tipLength=0.04)
    cv2.arrowedLine(img, p2, p1, color, t, cv2.LINE_AA, tipLength=0.04)
    for p in (p1, p2):
        cv2.circle(img, p, t + 2, (0, 0, 255), -1, cv2.LINE_AA)


def annotate_result(image_bgr, res):
    img = image_bgr.copy()
    h, w = img.shape[:2]
    s = max(h, w) / 1280.0
    t = max(1, int(round(2 * s)))
    fs = 0.7 * s
    cv2.drawContours(img, [res.contour], -1, (0, 0, 255), t, cv2.LINE_AA)

    c = res.calibration
    if c is not None and c.ruler is not None:
        x0, y0, x1, y1 = c.ruler.strip
        cv2.rectangle(img, (x0 - 4, y0), (x1 + 4, y1), (0, 255, 255), t)
    if c is not None and c.marker_corners is not None:
        cv2.polylines(img, [c.marker_corners.astype(np.int32)], True, (0, 255, 255), t)

    fit = c.flask_fit if c is not None else None
    if fit is not None:
        for x, y in c.board_corners:
            cv2.circle(img, (int(round(x)), int(round(y))), 3 * t, (0, 255, 255), t, cv2.LINE_AA)
        for z, d, key in ((fit.height, fit.rim_od, "height"), (fit.neck_z, fit.neck_od, "neck_od"),
                          (fit.body_z, fit.body_od, "body_od"), (0.0, 2 * fit.r[0], "height")):
            cv2.polylines(img, [np.round(fit.circle(z, d / 2)).astype(np.int32)], True, COLORS[key],
                          max(1, t - 1), cv2.LINE_AA)

    for m in res.measurements:
        col = COLORS[m.key]
        p1, p2 = m.p1, m.p2
        if m.key == "height":
            # dimension line parallel to the axis, just left of the silhouette (kept in frame)
            xmin = float(res.contour[:, 0, 0].min())
            xl = max(12 * s, xmin - 25 * s)
            off = xl - min(p1[0], p2[0])
            q1, q2 = (p1[0] + off, p1[1]), (p2[0] + off, p2[1])
            cv2.line(img, tuple(map(int, p1)), tuple(map(int, q1)), col, 1, cv2.LINE_AA)
            cv2.line(img, tuple(map(int, p2)), tuple(map(int, q2)), col, 1, cv2.LINE_AA)
            _arrow_line(img, q1, q2, col, t)
            lab_org = (int(q1[0] + 8 * s), int((q1[1] + q2[1]) / 2))
        else:
            _arrow_line(img, p1, p2, col, t)
            lab_org = (int(p2[0] + 8 * s), int(p2[1] + 5 * s))
        flag = "" if m.reliable else " (!)"
        _text(img, f"{m.measured_mm:.1f} mm{flag}", lab_org, fs, col, t)
        _text(img, f"{m.pixels:.0f}px @ {m.px_per_mm:.2f}px/mm",
              (lab_org[0], lab_org[1] + int(22 * s)), fs * 0.75, col, max(1, t - 1))

    # Info footer (kept outside the photo so it never hides the part)
    lines = []
    if c is not None:
        lines.append(f"Calibration: {c.mode.upper()} ({'absolute' if c.absolute else 'RELATIVE - datum assumed'})"
                     f"   mean {c.px_per_mm:.3f} px/mm   image {w}x{h}")
    for m in res.measurements:
        lines.append(f"{m.label}: {m.measured_mm:.1f} mm   drawing {m.nominal_mm:g} mm   "
                     f"error {m.abs_error_mm:+.1f} mm ({m.error_pct:+.1f}%)"
                     f"{'' if m.reliable else '   UNRELIABLE'}")
    lh = int(30 * s)
    footer = np.zeros((lh * len(lines) + int(14 * s), w, 3), np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(footer, ln, (int(10 * s), lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62 * s, (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    img = np.vstack([img, footer])
    return img


def make_panels(image_bgr, res, height=640):
    """Original | YOLO detection | contour overlay | annotated."""
    det = image_bgr.copy()
    overlay = det.copy()
    overlay[res.mask > 0] = (0, 255, 0)
    det = cv2.addWeighted(det, 0.65, overlay, 0.35, 0)
    if res.box is not None:
        x1, y1, x2, y2 = res.box.astype(int)
        cv2.rectangle(det, (x1, y1), (x2, y2), (255, 0, 0), 3)
        _text(det, f"flask {res.detection_conf:.2f}", (x1, max(20, y1 - 8)), 0.9, (255, 255, 255), 2)
    cont = image_bgr.copy()
    cv2.drawContours(cont, [res.contour], -1, (0, 0, 255), 3, cv2.LINE_AA)
    panels = [image_bgr, det, cont, res.annotated]
    titles = ["1 Original", "2 YOLO detection", "3 Contour", "4 Measurements"]
    out = []
    for p, ttl in zip(panels, titles):
        sc = height / p.shape[0]
        q = cv2.resize(p, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        _text(q, ttl, (8, 26), 0.8, (255, 255, 255), 2)
        out.append(q)
    return np.hstack(out)
