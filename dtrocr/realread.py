"""Locate vertical columns in cropped CLAHE photos, split them into groups or characters, and compare strokes with reference glyphs."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from segment import stroke_map_big, binarize, find_columns_rel, split_column, column_quality, runs
from synth import stroke_map_rect, to_strip, STRIP_H

# Locate columns and split into four-character regions
def _column_extent(bw, c0, c1):
    """Find the vertical bounds of the strokes within a column."""
    w = c1 - c0
    prof = bw[:, c0:c1].sum(1).astype(np.float32)
    on = prof > 0.04 * w
    rs = runs(on); merged = []
    for a, b in rs:
        if merged and a - merged[-1][1] < 0.6 * w: merged[-1] = (merged[-1][0], b)
        else: merged.append((a, b))
    return max(merged, key=lambda t: t[1] - t[0]) if merged else None, prof

def _split_by_length(prof, y0, y1, w, max_chars):
    """Estimate connected character heights from the column width."""
    n = max(1, int(round((y1 - y0) / (1.05 * w))))
    cuts = [y0]
    step = max_chars * (y1 - y0) / n
    c = y0 + step
    while c < y1 - 0.5 * w:
        lo, hi = int(max(y0 + 1, c - 0.4 * w)), int(min(y1 - 1, c + 0.4 * w))
        cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else int(c)); c = cuts[-1] + step
    cuts.append(y1)
    return [(a, b, max(1, int(round((b - a) / (1.05 * w))))) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 0.4 * w]

POLARITY_SEARCH = False   # Enable both stroke polarities
def detect_columns(gray, work_w=900, q_min=0.25):
    """Detect vertical columns automatically."""
    s = work_w / gray.shape[1]
    g = cv2.resize(gray, (work_w, int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    best = None
    pols = ('dark', 'bright') if POLARITY_SEARCH else (None,)
    for k, pol in [(k, p) for k in (11, 15, 21, 29, 39) for p in pols]:
        m = stroke_map_big(g, k, pol)
        bw = binarize(m, min_area=max(12, k * 2))
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        bad = (np.maximum(st[:, 2], st[:, 3]) > 0.5 * max(g.shape)) | (st[:, cv2.CC_STAT_AREA] > 0.08 * g.size); bad[0] = True
        bw = (~bad[lab] & (lab > 0)).astype(np.uint8)
        cols = []
        for c0, c1 in find_columns_rel(bw):
            w = c1 - c0
            bx = sorted(split_column(bw, c0, c1), key=lambda b: b[1])
            q = column_quality(bw, c0, c1, bx)
            if q >= q_min: cols.append((q, c0, c1, bx, '楷書型')); continue
            ext, prof = _column_extent(bw, c0, c1)
            if ext is None: continue
            y0, y1 = ext; dens = bw[y0:y1, c0:c1].mean()
            filled = (prof[y0:y1] > 0.04 * w).mean()
            if w <= 0.2 * g.shape[1] and (y1 - y0) >= 2.5 * w and 0.06 <= dens <= 0.35 and filled >= 0.55:   # Tall connected writing may form one long region
                cols.append((0.5 * filled, c0, c1, (y0, y1, prof), '続け書き型'))
        tot = sum(c[0] for c in cols)
        if best is None or tot > best[0]: best = (tot, k, cols)
    if best is None: return s, g.shape, [], None
    return s, g.shape, sorted(best[2], key=lambda c: -c[1]), best[1]          # Visit columns from right to left

def find_stele_columns(gray, work_w=900, q_min=0.25, max_chars=4):
    """Find vertical columns and split them into groups of up to max_chars characters."""
    s, shp, cols, k = detect_columns(gray, work_w, q_min)
    out = []
    for i, (q, c0, c1, info, kind) in enumerate(cols):
        w = c1 - c0; pad = int(0.08 * w)
        if kind == '楷書型':
            pieces = []
            for j in range(0, len(info), max_chars):
                grp = info[j:j + max_chars]; pieces.append((min(b[1] for b in grp), max(b[3] for b in grp), len(grp)))
        else:
            y0, y1, prof = info; pieces = _split_by_length(prof, y0, y1, w, max_chars)
        for j, (y0, y1, ne) in enumerate(pieces):
            if (y1 - y0) > 5.5 * w or (y1 - y0) < 0.5 * w: continue   # Reject implausible lengths for a four-character group
            box = (int(max(0, c0 - pad) / s), int(max(0, y0 - pad) / s), int(min(shp[1], c1 + pad) / s), int(min(shp[0], y1 + pad) / s))
            out.append({'col': i, 'chunk': j, 'box': box, 'n_est': ne, 'quality': round(float(q), 3), 'kind': kind, 'k': k})
    return out

# Single-character detection
def split_equal_valleys(prof, y0, y1, w, pitch=1.05):
    """Estimate character pitch from column width and split near projection minima."""
    n = max(1, int(round((y1 - y0) / (pitch * w))))
    cuts = [y0]
    for i in range(1, n):
        c = y0 + i * (y1 - y0) / n
        lo, hi = int(max(cuts[-1] + 0.5 * w, c - 0.3 * w)), int(min(y1 - 0.5 * w, c + 0.3 * w))
        cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else int(c))
    cuts.append(y1)
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 0.3 * w]

def _square(cx, cy, side, W, H):
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return (max(0, x0), max(0, y0), min(W, x0 + int(side)), min(H, y0 + int(side)))

def find_stele_chars(gray, work_w=900, q_min=0.25, margin=1.12):
    """Find individual characters in a photograph without manual boxes."""
    s, shp, cols, k = detect_columns(gray, work_w, q_min)
    H, W = gray.shape[:2]; out = []
    for i, (q, c0, c1, info, kind) in enumerate(cols):
        w = c1 - c0; cx = (c0 + c1) / 2
        if kind == '楷書型': spans = [(b[1], b[3], b[2] - b[0]) for b in info]
        else:
            y0, y1, prof = info; spans = [(a, b, w) for a, b in split_equal_valleys(prof, y0, y1, w)]
        for j, (a, b, bw_) in enumerate(spans):
            side = margin * max(b - a, bw_, 0.8 * w)
            if (b - a) > 2.2 * w: continue                           # Too tall for a single character
            out.append({'col': i, 'idx': j, 'box': _square(cx / s, (a + b) / 2 / s, side / s, W, H), 'kind': kind, 'quality': round(float(q), 3)})
    return out

def split_single_column(gray, k=15, margin=1.12):
    """Split an isolated vertical column into individual characters."""
    H0, W0 = gray.shape[:2]; s = 96 / W0
    g = cv2.resize(gray, (96, max(8, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    bw = binarize(stroke_map_big(g, k), min_area=30)
    boxes = sorted(split_column(bw, 0, 96), key=lambda b: b[1])
    out = []
    for x0, y0, x1, y1 in boxes:
        side = margin * max(y1 - y0, x1 - x0, 0.8 * 96)
        out.append(_square(48 / s, (y0 + y1) / 2 / s, side / s, W0, H0))
    return out

# Compare recognized glyphs with stroke templates
_font_cache = {}
def _font(path, size):
    key = (path, size)
    if key not in _font_cache:
        try: _font_cache[key] = ImageFont.truetype(path, size, index=0)
        except Exception: _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]

def render_char(ch, font_path, cell=96):
    """Render a clean reference character using the specified font."""
    im = Image.new('L', (cell, cell), 0); d = ImageDraw.Draw(im); f = _font(font_path, int(cell * 0.85))
    bb = d.textbbox((0, 0), ch, font=f)
    if bb[2] - bb[0] <= 0: return None
    d.text(((cell - (bb[0] + bb[2])) / 2, (cell - (bb[1] + bb[3])) / 2), ch, fill=255, font=f)
    return np.asarray(im)

def _norm(a):
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2.0)
    a = a - a.mean(); n = np.linalg.norm(a)
    return a / n if n > 1e-6 else a

def _shift_ncc(real, ref, max_shift=4):
    """Compare shapes while allowing small spatial shifts."""
    best = -1.0; R = _norm(real)
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            best = max(best, float((R * _norm(cv2.warpAffine(ref, M, (ref.shape[1], ref.shape[0])))).sum()))
    return best

def match_score(col_gray, text, refs_for, cell=96, k=15, clean=True):
    """Compare the strokes of a grayscale column against the predicted glyph sequence."""
    if not text: return 0.0, []
    sm = stroke_map_rect(col_gray, cell=cell, k=k, clean=clean)       # Vertical crop with a fixed cell width
    n = len(text); h = sm.shape[0] / n
    scores = []
    for i, ch in enumerate(text):
        cellimg = sm[int(i * h):int((i + 1) * h)]
        cellimg = cv2.resize(cellimg, (cell, cell), interpolation=cv2.INTER_AREA)
        refs = refs_for(ch)
        scores.append(max([_shift_ncc(cellimg, r) for r in refs], default=0.0))
    return float(np.mean(scores)), [round(x, 3) for x in scores]


def char_score(stroke96, ch, refs_for):
    """Score the extracted strokes of one character against reference templates."""
    return max([_shift_ncc(stroke96, r) for r in refs_for(ch)], default=0.0) if ch else 0.0


# Assemble the transcription
def assemble_transcript(rows, t_mid):
    """Assemble regions from one photograph in reading order."""
    cols = {}
    for r in rows:
        if r.get('col') is None or not r.get('reading'): continue
        cols.setdefault(r['col'], []).append(r)
    parts = []
    for c in sorted(cols):
        txt = ''
        for r in sorted(cols[c], key=lambda r: r['chunk']):
            per = r.get('per_char_score') or [None] * len(r['reading'])
            for ch, sc in zip(r['reading'], per):
                txt += ch if (sc is not None and sc >= t_mid) else f'［{ch}?］'
        parts.append(txt)
    return '／'.join(parts)

# Multiscale detection
from segment import smooth


SCALES = (12, 16, 22, 30, 42, 58, 80, 110, 150)   # Candidate character sizes in working pixels
POLS = ('dark', 'bright')   # Dark incisions and bright relief
BLUR = 0.05                 # Smooth at a scale proportional to character size
MIN_FILL = 0.6              # Minimum fraction of column height covered by character boxes
ISOLATED_MIN = 4            # Support required for an isolated column
ISOLATED_Q = 0.45           # Quality required for an isolated column
ADD_Q = 0.6                 # Check overlap before adding another scale
SIDE_RATIO = 0.5            # Compare with the gaps on either side
ADD_SAME_POL = True         # Keep only candidates near the best score

def _odd(x): x = int(round(x)); return x + 1 - x % 2

def _stroke(g, s, k, pol):
    """Compute the stroke map for this scale and polarity."""
    gg = cv2.GaussianBlur(g, (0, 0), max(1.0, BLUR * s))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(gg, cv2.MORPH_BLACKHAT if pol == 'dark' else cv2.MORPH_TOPHAT, se).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    lo, hi = np.percentile(m, 50), np.percentile(m, 99.5)
    return np.clip((m - lo) / (hi - lo + 1e-6), 0, 1)

def _strips(bw, s):
    """Join white strokes vertically to locate candidate column bands."""
    m = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(0.3 * s)), 1)))   # Gap within a character
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, int(0.7 * s)))))   # Gap between characters
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 0.8 * s or w < 0.4 * s: continue
        if w <= 1.7 * s: out.append((x, y, x + w, y + h)); continue
        if w > 8 * s: continue
        prof = smooth(bw[y:y + h, x:x + w].sum(0).astype(np.float32), max(2, s / 8))   # Split joined columns at projection valleys
        on = prof > 0.08 * prof.max()
        for a0, a1 in runs(on):
            if 0.4 * s <= a1 - a0 <= 1.7 * s: out.append((x + a0, y, x + a1, y + h))
    return out

def _supported(cols):
    """Check whether neighboring columns support this candidate."""
    keep = []
    for i, a in enumerate(cols):
        wa = a[2] - a[1]; ya = a[5]; xa = (a[1] + a[2]) / 2; sup = 0
        for j, b in enumerate(cols):
            if i == j: continue
            wb = b[2] - b[1]; yb = b[5]
            if not (0.6 <= wb / max(1, wa) <= 1.6) or abs((b[1] + b[2]) / 2 - xa) > 3.0 * max(wa, wb): continue
            if min(ya[1], yb[1]) - max(ya[0], yb[0]) >= 0.4 * min(ya[1] - ya[0], yb[1] - yb[0]): sup += 1
        if sup >= 1 or (len(a[3]) >= ISOLATED_MIN and a[0] >= ISOLATED_Q): keep.append(a)
    return keep

def _columns_at(g, s, pol, q_min):
    k = _odd(max(5, 0.45 * s))
    bw = binarize(_stroke(g, s, k, pol), min_area=max(4, int(0.004 * s * s)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    big = (st[:, 2] > 2.0 * s) | ((st[:, 3] > 6 * s) & (st[:, 2] > 0.9 * s)) | (np.maximum(st[:, 2], st[:, 3]) < 0.08 * s); big[0] = True
    bw = (~big[lab] & (lab > 0)).astype(np.uint8)
    cols = []
    for x0, y0, x1, y1 in _strips(bw, s):
        sub = np.zeros_like(bw); sub[y0:y1, x0:x1] = bw[y0:y1, x0:x1]
        bx = sorted(split_column(sub, x0, x1), key=lambda b: b[1])
        q = column_quality(sub, x0, x1, bx)
        if q < q_min or len(bx) < 2: continue
        if sum(b[3] - b[1] for b in bx) / max(1, y1 - y0) < MIN_FILL: continue
        if SIDE_RATIO:
            d_in = bw[y0:y1, x0:x1].mean(); sw = max(2, int(0.2 * s))
            sides = [bw[y0:y1, max(0, x0 - sw):x0], bw[y0:y1, x1:x1 + sw]]
            d_side = np.mean([t.mean() for t in sides if t.size]) if any(t.size for t in sides) else 0
            if d_side > SIDE_RATIO * d_in: continue
        cols.append((q, x0, x1, bx, '楷書型', (y0, y1), s))
    cols = _supported(cols)
    return sum(c[0] * np.sqrt(len(c[3])) for c in cols), k, cols

def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[1], b[1])); iy = max(0, min(a[5][1], b[5][1]) - max(a[5][0], b[5][0]))
    return ix * iy / max(1, min((a[2] - a[1]) * (a[5][1] - a[5][0]), (b[2] - b[1]) * (b[5][1] - b[5][0])))

def detect_columns_v2(gray, work_w=None, q_min=0.25, max_w=1600):
    """Return the same column representation as the original detector."""
    W0 = gray.shape[1]; work_w = work_w or min(W0, max_w); s_ = work_w / W0
    g = cv2.resize(gray, (work_w, int(gray.shape[0] * s_)), interpolation=cv2.INTER_AREA) if work_w != W0 else gray
    H, W = g.shape
    res = [(sc, s, k, cols, pol) for s in SCALES if s <= 0.5 * min(H, W) for pol in POLS for sc, k, cols in [_columns_at(g, s, pol, q_min)]]
    if not res: return s_, g.shape, [], None
    res.sort(key=lambda t: -t[0])
    _, s_best, k_best, chosen, pol_best = res[0]; chosen = list(chosen)
    for _, s, k, cols, pol in res[1:]:
        if ADD_SAME_POL and pol != pol_best: continue                    # Suppress duplicate columns across scales and polarities
        for c in sorted(cols, key=lambda c: -c[0]):
            if c[0] >= ADD_Q and len(c[3]) >= 3 and all(_overlap(c, d) < 0.2 for d in chosen): chosen.append(c)
    chosen.sort(key=lambda c: (-(c[1] + c[2]) / 2, c[5][0]))       # Visit columns from right to left
    return s_, g.shape, [c[:5] for c in chosen], k_best

# Choose a detector
DETECT = 'v1'   # v1 uses the whole-image projection
_detect_columns_v1 = detect_columns
def detect_columns(gray, work_w=900, q_min=0.25):
    if DETECT == 'v1': return _detect_columns_v1(gray, work_w, q_min)
    s2, shp2, cols2, k2 = detect_columns_v2(gray, q_min=q_min)
    if DETECT == 'v2': return s2, shp2, cols2, k2
    s1, shp1, cols1, k1 = _detect_columns_v1(gray, work_w, q_min)
    f = s1 / s2; out = list(cols1)
    def yr(c): return (min(b[1] for b in c[3]), max(b[3] for b in c[3])) if c[4] == '楷書型' and c[3] else (c[3][0], c[3][1])
    def ov(a, b):
        (a0, a1), (b0, b1) = yr(a), yr(b)
        ix = max(0, min(a[2], b[2]) - max(a[1], b[1])); iy = max(0, min(a1, b1) - max(a0, b0))
        return ix * iy / max(1, min((a[2] - a[1]) * (a1 - a0), (b[2] - b[1]) * (b1 - b0)))
    for q, c0, c1, bx, kind in cols2:
        c = (q, int(c0 * f), int(c1 * f), [tuple(int(v * f) for v in b) for b in bx], kind)
        if c[2] - c[1] >= 2 and all(ov(c, d) < 0.2 for d in out): out.append(c)
    out.sort(key=lambda c: (-(c[1] + c[2]) / 2, yr(c)[0]))
    return s1, shp1, out, k1
