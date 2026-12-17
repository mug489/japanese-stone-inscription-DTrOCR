"""Locate columns and candidate characters by counting stroke pixels along each axis."""

import cv2
import numpy as np


LOG_STROKE = False  # Enable for the shadow-aware experiments.


def stroke_map_big(gray, k, polarity=None):
    """Highlight dark grooves or bright strokes using a window wider than a stroke."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    if LOG_STROKE:
        blurred = np.log(blurred.astype(np.float32) + 4)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dark = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    bright = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
    if polarity == 'dark':
        strokes = dark
    elif polarity == 'bright':
        strokes = bright
    else:
        strokes = dark if np.percentile(dark, 97) >= np.percentile(bright, 97) else bright

    strokes = cv2.GaussianBlur(strokes, (0, 0), 1.0)
    low, high = np.percentile(strokes, 50), np.percentile(strokes, 99.5)
    return np.clip((strokes - low) / (high - low + 1e-6), 0, 1)


def binarize(m, min_area):
    """Keep connected stroke regions with at least min_area pixels."""
    threshold, _ = cv2.threshold(
        (m * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask = (m > max(0.3, threshold / 255)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # Label zero represents the background.
    return keep[labels].astype(np.uint8)


def runs(mask):
    """Return each contiguous run of True values as a half-open interval."""
    changes = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(changes == 1)[0], np.where(changes == -1)[0]))


def smooth(v, w):
    """Smooth a projection with a moving average of width w."""
    width = max(1, int(w))
    return np.convolve(v, np.ones(width) / width, mode="same")


def segment(gray, work_w=900):
    """Return the working image, stroke map, mask, columns, boxes and kernel size.

    Columns are (left, right) pairs. Boxes are (left, top, right, bottom).
    All coordinates refer to the resized working image.
    """
    scale = work_w / gray.shape[1]
    working = cv2.resize(
        gray, (work_w, int(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA
    )
    # Try several stroke widths because the distance to the stone varies.
    best = None
    for kernel_size in (11, 15, 21, 29):
        strokes = stroke_map_big(working, kernel_size)
        mask = binarize(strokes, min_area=max(12, kernel_size * 2))
        columns = find_columns(mask)
        boxes = []
        for left, right in columns:
            boxes.extend(split_column(mask, left, right))
        score = column_score(mask, columns, boxes)
        if best is None or score > best[0]:
            best = (score, strokes, mask, columns, boxes, kernel_size)
    return (working, *best[1:])


def find_columns(bw):
    H, W = bw.shape
    prof = smooth(bw.sum(0).astype(np.float32), W / 150)
    if prof.max() <= 0: return []
    on = prof > max(0.12 * np.percentile(prof, 95), 0.02 * H)
    cols = []
    for x0, x1 in runs(on):
        w = x1 - x0
        if w < W * 0.025 or w > W * 0.35: continue            # Reject narrow cracks and broad background regions
        cols.append((int(x0), int(x1)))
    return cols

def split_column(bw, x0, x1):
    H = bw.shape[0]; w = x1 - x0
    sub = bw[:, x0:x1]
    prof = smooth(sub.sum(1).astype(np.float32), max(2, w / 12))
    on = prof > 0.06 * w
    segs = [(a, b) for a, b in runs(on) if b - a >= 0.25 * w]   # Discard tiny fragments
    # Join nearby character components
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] < 0.15 * w and (b - merged[-1][0]) < 1.25 * w:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    boxes = []
    for a, b in merged:
        h = b - a; n = int(round(h / (0.95 * w)))
        if n >= 2:                                   # Split tall regions using column width as a height estimate
            cuts = [a]
            for i in range(1, n):
                c = a + i * h / n; lo, hi = int(c - 0.25 * w), int(c + 0.25 * w)
                lo, hi = max(lo, a + 1), min(hi, b - 1)
                cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else int(c))
            cuts.append(b)
            pieces = list(zip(cuts[:-1], cuts[1:]))
        else:
            pieces = [(a, b)]
        for p0, p1 in pieces:
            if p1 - p0 < 0.35 * w: continue
            ys = np.where(sub[p0:p1].any(1))[0]; xs = np.where(sub[p0:p1].any(0))[0]
            if len(ys) == 0: continue
            boxes.append((int(x0 + xs[0]), int(p0 + ys[0]), int(x0 + xs[-1] + 1), int(p0 + ys[-1] + 1)))
    return boxes

def column_score(bw, cols, boxes):
    """Score glyph candidates by shape and stroke structure."""
    if len(boxes) < 3: return -1e9
    wh = np.array([(b[2] - b[0], b[3] - b[1]) for b in boxes], np.float32)
    ar = np.minimum(wh[:, 0], wh[:, 1]) / np.maximum(wh[:, 0], wh[:, 1])
    size = np.sqrt(wh[:, 0] * wh[:, 1])
    return len(boxes) * np.mean(ar) / (1 + np.std(size) / (np.mean(size) + 1e-6))

def draw(g, cols, boxes):
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for x0, x1 in cols: cv2.rectangle(vis, (x0, 0), (x1, g.shape[0] - 1), (255, 160, 0), 1)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)
    return vis

def segment_region(gray, region, work_h=900):
    """Segment a rectangular image region and map boxes back to image coordinates."""
    H, W = gray.shape
    x0, y0, x1, y1 = int(region[0] * W), int(region[1] * H), int(region[2] * W), int(region[3] * H)
    crop = gray[y0:y1, x0:x1]
    s = work_h / crop.shape[0]
    g = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), work_h), interpolation=cv2.INTER_AREA)
    best = None
    for k in (11, 15, 21, 29, 39):
        m = stroke_map_big(g, k)
        bw = binarize(m, min_area=max(12, k * 2))
        # Remove elongated borders and cracks
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        bad = (np.maximum(st[:, 2], st[:, 3]) > 0.5 * max(g.shape)) | (st[:, cv2.CC_STAT_AREA] > 0.08 * g.size); bad[0] = True
        bw = (~bad[lab] & (lab > 0)).astype(np.uint8)
        cols = find_columns_rel(bw)
        boxes = []
        for c0, c1 in cols: boxes += split_column(bw, c0, c1)
        sc = column_score(bw, cols, boxes)
        if best is None or sc > best[0]: best = (sc, k, g, m, bw, cols, boxes)
    _, k, g, m, bw, cols, boxes = best
    # Map back to source coordinates
    boxes_full = [(x0 + int(a / s), y0 + int(b / s), x0 + int(c / s), y0 + int(d / s)) for a, b, c, d in boxes]
    return g, bw, cols, boxes, boxes_full, k

def find_columns_rel(bw):
    H, W = bw.shape
    prof = smooth(bw.sum(0).astype(np.float32), max(3, W / 60))
    if prof.max() <= 0: return []
    on = prof > 0.15 * np.percentile(prof[prof > 0], 90)
    cols = []
    for a, b in runs(on):
        # Split adjacent columns at projection minima
        seg = prof[a:b]; med = np.median(seg)
        valley = seg < 0.35 * med
        cuts = [a] + [a + (p + q) // 2 for p, q in runs(valley) if p > 0 and q < len(seg) and q - p >= 2] + [b]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if (c1 - c0) >= 0.02 * H and (c1 - c0) <= 0.6 * H: cols.append((int(c0), int(c1)))
    return cols

def column_quality(bw, x0, x1, boxes):
    """Estimate how closely a column resembles a sequence of characters."""
    w = x1 - x0
    bb = [b for b in boxes if b[0] >= x0 - 2 and b[2] <= x1 + 2]
    if len(bb) < 3: return 0.0
    wh = np.array([(b[2] - b[0], b[3] - b[1]) for b in bb], np.float32)
    ar = np.minimum(wh[:, 0], wh[:, 1]) / np.maximum(wh[:, 0], wh[:, 1])
    size = np.sqrt(wh[:, 0] * wh[:, 1])
    cv_size = np.std(size) / (np.mean(size) + 1e-6)
    fill_w = np.median(wh[:, 0]) / max(1, w)                     # Horizontal coverage of each character
    # Stroke density helps reject foliage
    dens = np.median([bw[b[1]:b[3], b[0]:b[2]].mean() for b in bb])
    ok_dens = 1.0 if 0.12 <= dens <= 0.55 else 0.3
    return float(np.mean(ar) * max(0, 1 - cv_size) * min(1, fill_w / 0.5) * ok_dens * min(1, len(bb) / 4))

def auto_region(gray, work_w=900, q_min=0.25):
    """Locate a plausible text region without a manually drawn box."""
    s = work_w / gray.shape[1]
    g = cv2.resize(gray, (work_w, int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    H, W = g.shape
    good = []
    for k in (11, 15, 21, 29, 39):
        m = stroke_map_big(g, k)
        bw = binarize(m, min_area=max(12, k * 2))
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        bad = (np.maximum(st[:, 2], st[:, 3]) > 0.5 * max(g.shape)) | (st[:, cv2.CC_STAT_AREA] > 0.08 * g.size); bad[0] = True
        bw = (~bad[lab] & (lab > 0)).astype(np.uint8)
        for c0, c1 in find_columns_rel(bw):
            bx = split_column(bw, c0, c1)
            q = column_quality(bw, c0, c1, bx)
            if q >= q_min:
                ys = [b[1] for b in bx] + [b[3] for b in bx]
                good.append((q, k, c0, min(ys), c1, max(ys)))
    if not good: return None
    # Keep columns near the best window size
    kbest = max(good)[1]
    sel = [g_ for g_ in good if g_[1] == kbest]
    x0 = min(g_[2] for g_ in sel); x1 = max(g_[4] for g_ in sel); y0 = min(g_[3] for g_ in sel); y1 = max(g_[5] for g_ in sel)
    pad = 0.02
    return (max(0, x0 / W - pad), max(0, y0 / H - pad), min(1, x1 / W + pad), min(1, y1 / H + pad)), len(sel)
