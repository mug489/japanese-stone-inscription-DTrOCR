"""Generate inscriptions from stone patches and glyph masks. Measure realism by nearest-neighbor distance to real character crops."""
import glob, os, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

# Stone texture bank
def build_texture_bank(img_paths, per_image=40, sizes=(40, 48, 56), seed=0, keep_frac=0.25):
    """Sample random patches and keep those most likely to contain bare stone."""
    rng = np.random.default_rng(seed)
    allc = []
    for p in img_paths:
        im = cv2.imread(p)
        if im is None: continue
        g_all = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = g_all.shape
        cands = []
        for _ in range(per_image * 6):
            s = int(rng.choice(sizes)) * max(1, round(min(h, w) / 1000))
            if s >= min(h, w): continue
            y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
            g = g_all[y:y + s, x:x + s]
            if g.std() < 8 or g.mean() < 35 or g.mean() > 225: continue      # Reject sky, shadows and clipped highlights
            b1 = cv2.GaussianBlur(g, (0, 0), 1.0); b4 = cv2.GaussianBlur(g, (0, 0), 4.0)
            fine = (g - b1).std() + 1e-3                                       # Surface roughness
            mid = (b1 - b4).std()                                              # Strong strokes, leaves and outlines
            low = cv2.GaussianBlur(g, (0, 0), s / 8)
            grad_low = (low.max() - low.min()) / (g.std() + 1e-3)              # Abrupt changes in illumination
            edges = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 2).astype(np.uint8), 20, 50).mean() / 255
            # Threshold after slight smoothing to find glyph-like blobs
            gb = cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.uint8)
            blob = 0.0
            k = max(6.0, 0.9 * float(g.std()))
            for inv, C in ((cv2.THRESH_BINARY, -k), (cv2.THRESH_BINARY_INV, k)):   # Bright and dark components
                bw = cv2.adaptiveThreshold(gb, 255, cv2.ADAPTIVE_THRESH_MEAN_C, inv, (s // 3) | 1, C)
                n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
                a = st[1:, cv2.CC_STAT_AREA]
                bw_ = st[1:, cv2.CC_STAT_WIDTH]; bh_ = st[1:, cv2.CC_STAT_HEIGHT]
                ok = (a > s * s * 0.004) & (np.maximum(bw_, bh_) > s * 0.12)
                blob = max(blob, a[ok].sum() / (s * s))
            cands.append((mid / fine + 2 * edges + 0.3 * grad_low + 8 * blob, im[y:y + s, x:x + s], (os.path.basename(p), y, x, s)))
        cands.sort(key=lambda t: t[0])
        allc += cands[:per_image * 2]          # Limit the contribution of each image
    allc.sort(key=lambda t: t[0])              # Rank patches by resemblance to bare stone
    allc = allc[:int(len(allc) * keep_frac)]
    return [c[1] for c in allc], [c[2] + (round(float(c[0]), 3),) for c in allc]


def group_by_source(bank, meta, min_patches=4):
    from collections import defaultdict
    d = defaultdict(list)
    for b, m in zip(bank, meta): d[m[0]].append(b)
    return {k: v for k, v in d.items() if len(v) >= min_patches}

def quilt_texture(patches, S, rng, p=48):
    """Quilt patches from the same photograph to form a background."""
    o = p // 4; step = p - o
    n = (S - o) // step + 2
    acc = np.zeros((n * step + o, n * step + o, 3), np.float32); wsum = np.zeros(acc.shape[:2] + (1,), np.float32)
    ramp = np.minimum(np.minimum(np.arange(p) + 1, p - np.arange(p)) / o, 1.0).astype(np.float32)
    win = (ramp[:, None] * ramp[None, :])[..., None]
    mu = np.mean([pt.mean() for pt in patches])
    for i in range(n):
        for j in range(n):
            t = cv2.resize(patches[rng.integers(len(patches))], (p, p), interpolation=cv2.INTER_AREA).astype(np.float32)
            t = np.rot90(t, int(rng.integers(4)))
            if rng.random() < 0.5: t = t[:, ::-1]
            t = t - t.mean() + mu + (t.mean() - mu) * 0.3     # Match brightness to reduce visible seams
            acc[i * step:i * step + p, j * step:j * step + p] += t * win
            wsum[i * step:i * step + p, j * step:j * step + p] += win
    tex = acc / np.maximum(wsum, 1e-6)
    y, x = rng.integers(0, acc.shape[0] - S + 1), rng.integers(0, acc.shape[1] - S + 1)
    return np.clip(tex[y:y + S, x:x + S], 0, 255).astype(np.uint8)

# Render a character mask
def char_mask(ch, font_path, size=128, rng=None, fill=0.9, neighbors=()):
    """Draw a white glyph on a zero-valued mask."""
    rng = rng or np.random.default_rng()
    canvas = Image.new('L', (size * 2, size * 2), 0)
    fs = int(size * fill * rng.uniform(0.85, 1.08))
    try:
        font = ImageFont.truetype(font_path, fs, index=0)
    except Exception:
        font = ImageFont.truetype(font_path, fs)
    d = ImageDraw.Draw(canvas)
    bb = d.textbbox((0, 0), ch, font=font)
    if bb[2] - bb[0] <= 0: return None
    x = size - (bb[0] + bb[2]) / 2 + rng.uniform(-0.05, 0.05) * size
    y = size - (bb[1] + bb[3]) / 2 + rng.uniform(-0.05, 0.05) * size
    d.text((x, y), ch, fill=255, font=font)
    pitch = fs * rng.uniform(1.02, 1.25)
    for k, nb in zip((-1, 1), neighbors):
        if nb: d.text((x, y + k * pitch), nb, fill=255, font=font)
    m = np.asarray(canvas)[size // 2: size // 2 + size, size // 2: size // 2 + size].astype(np.float32) / 255
    return m if m.sum() > 10 else None

def lowfreq_noise(shape, scale, rng):
    h, w = shape
    n = rng.normal(0, 1, (max(2, h // scale + 2), max(2, w // scale + 2))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return (n - n.mean()) / (n.std() + 1e-6)

# Simulate carving
def carve(texture_bgr, mask, rng, style=None, relief_v2=False, style_p=(0.35, 0.2, 0.25, 0.2)):
    """Use a texture and glyph mask to simulate incised, filled or raised lettering."""
    Hm, Wm = mask.shape[:2]; S = min(Hm, Wm)          # Support square characters and tall columns
    tex = cv2.resize(texture_bgr, (Wm, Hm), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if rng.random() < 0.5: tex = tex[:, ::-1]
    if rng.random() < 0.5: tex = tex[::-1]
    style = style or rng.choice(['incised', 'incised', 'painted', 'relief'], p=list(style_p))
    # Wear roughens edges and removes small pieces
    m = (mask > 0.5).astype(np.float32)
    rough = cv2.GaussianBlur(m, (0, 0), S / 120) + 0.12 * lowfreq_noise(m.shape, max(2, S // 24), rng)
    m = (rough > 0.5).astype(np.float32)
    wear = np.clip(1 - rng.uniform(0, 0.6) * np.clip(lowfreq_noise(m.shape, max(4, S // 6), rng), 0, None), 0.15, 1)
    # V-shaped cuts deepen toward the centerline
    dt = cv2.distanceTransform((m * 255).astype(np.uint8), cv2.DIST_L2, 3)
    w = max(1.0, np.percentile(dt[m > 0], 90)) if m.sum() else 1.0
    depth = np.clip(dt / w, 0, 1) ** rng.uniform(0.5, 1.0) * wear
    depth = cv2.GaussianBlur(depth, (0, 0), max(0.6, S / 160))
    H = -depth if style != 'relief' else depth
    if style == 'relief':
        H = cv2.GaussianBlur(m, (0, 0), S / (150 if relief_v2 else 90)) * wear   # Use a steeper edge and flatter face
    # Shade under a random light direction
    gy, gx = np.gradient(H * rng.uniform(4, 10))
    ang = rng.uniform(0, 2 * np.pi); elev = rng.uniform(0.4, 0.9)
    L = np.array([np.cos(ang) * np.cos(elev), np.sin(ang) * np.cos(elev), np.sin(elev)])
    nz = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    shade = (-gx * L[0] - gy * L[1] + L[2]) * nz / L[2]
    shade = np.clip(shade, 0.25, 1.8)[..., None]
    inside = depth[..., None] if style != 'relief' else 0
    # Recessed surfaces are smoother and darker
    tex_in = cv2.GaussianBlur(tex, (0, 0), 1.2)
    base = tex * (1 - inside * 0.6) + tex_in * inside * 0.6
    out = base * shade * (1 - 0.6 * inside * rng.uniform(0.3, 1))
    if style == 'relief' and relief_v2:
        # Carve around the glyph for raised lettering
        ring = np.clip(cv2.GaussianBlur(m, (0, 0), S / 25) * 1.6 - m, 0, 1)[..., None]
        top = m[..., None] * wear[..., None]
        out = out * (1 - rng.uniform(0.25, 0.5) * ring)
        out = out * (1 - 0.5 * top) + cv2.GaussianBlur(out, (0, 0), 1.5) * (1 + rng.uniform(0.05, 0.2)) * 0.5 * top
    if style == 'painted':   # White or black paint
        col = np.array([0.95, 0.95, 0.93]) if rng.random() < 0.5 else np.array([0.08, 0.08, 0.08])
        paint = (m * wear * rng.uniform(0.6, 1.0))[..., None]
        paint *= (lowfreq_noise(m.shape, max(2, S // 20), rng)[..., None] > -1.2)
        out = out * (1 - paint) + col * paint * (0.85 + 0.15 * shade)
    # Moss and dirt
    if rng.random() < 0.5:
        st = np.clip(lowfreq_noise(m.shape, max(4, S // 5), rng) - 0.8, 0, None)[..., None]
        moss = np.array([0.22, 0.22, 0.22]) * rng.uniform(0.6, 1.4)   # Simulate moss and mineral deposits in grayscale
        out = out * (1 - 0.5 * np.clip(st, 0, 1)) + moss * 0.5 * np.clip(st, 0, 1)
    # Uneven illumination
    out *= (1 + 0.15 * lowfreq_noise(m.shape, S, rng))[..., None]
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8), style

def camera(img, rng, out_size=96):
    S = img.shape[0]
    # Mild perspective distortion
    j = S * 0.06
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (S, S), borderMode=cv2.BORDER_REFLECT)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 1.0))
    small = int(out_size * rng.uniform(0.55, 1.0))       # Loss of detail at a distance
    img = cv2.resize(cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA), (out_size, out_size))
    img = img.astype(np.float32)
    if rng.random() < 0.7:   # Camera sharpening
        img = img + rng.uniform(0.3, 1.2) * (img - cv2.GaussianBlur(img, (0, 0), 1.0))
    img = img + rng.normal(0, rng.uniform(2, 8), img.shape[:2])[..., None]
    ok, buf = cv2.imencode('.jpg', np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 92))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def make_synthetic(ch, font_path, sources, rng, S=160, out_size=96, style=None, src=None, neighbors=(), relief_v2=False, style_p=(0.35, 0.2, 0.25, 0.2)):
    """Generate a synthetic character from grouped stone patches and a font."""
    m = char_mask(ch, font_path, S, rng, neighbors=neighbors)
    if m is None: return None, None, None, None
    keys = sorted(sources)
    src = src or keys[rng.integers(len(keys))]
    p = int(rng.choice([32, 40, 48])) * S // 160      # Vary apparent grain with camera distance
    tex = quilt_texture(sources[src], S, rng, p=max(24, p))
    img, st = carve(tex, m, rng, style, relief_v2=relief_v2, style_p=style_p)
    return camera(img, rng, out_size), st, src, cv2.resize(m, (out_size, out_size), interpolation=cv2.INTER_AREA)

def legibility(img_bgr, mask):
    """Estimate legibility by comparing the resulting contours with the mask."""
    g = CLAHE.apply(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    def edge(a, s):
        a = cv2.GaussianBlur(a, (0, 0), s)
        return np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    eg = cv2.GaussianBlur(edge(g, 1.5), (0, 0), 2); em = cv2.GaussianBlur(edge(mask.astype(np.float32) * 255, 1.0), (0, 0), 2)
    return float(np.corrcoef(eg.ravel(), em.ravel())[0, 1])

# Compare synthetic and real patches
def trim_flat_border(img):
    """Trim constant gray margins from a montage."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = np.where(g.std(1) > 2)[0]; cols = np.where(g.std(0) > 2)[0]
    if len(rows) < 20 or len(cols) < 20: return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

def lbp_hist(g):
    c = g[1:-1, 1:-1]; code = np.zeros_like(c, dtype=np.uint8)
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= ((g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.uint8) << k)
    bits = np.unpackbits(code[..., None], axis=-1)
    trans = (bits != np.roll(bits, 1, axis=-1)).sum(-1)
    lab = np.where(trans <= 2, bits.sum(-1).astype(np.int64), 9).astype(np.int64)   # Ten rotation-invariant uniform patterns
    h = np.bincount(lab.ravel(), minlength=10).astype(np.float32)
    return h / h.sum()

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2))

def features(img_bgr):
    g = cv2.cvtColor(cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = CLAHE.apply(g).astype(np.float32)   # Use the same representation for real and synthetic crops
    f = []
    f += list(np.histogram(g, 16, (0, 255))[0] / g.size)                    # Intensity distribution
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    f += list(np.histogram(np.log1p(mag), 12, (0, 7))[0] / g.size)         # Edge strength distribution
    f += list(lbp_hist(g.astype(np.uint8)))                                 # Fine texture measured with LBP
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    yy, xx = np.indices(F.shape); r = np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2)
    rad = np.array([F[(r >= a) & (r < a + 4)].mean() for a in range(0, 32, 4)])
    f += list(np.log1p(rad) / np.log1p(rad).sum())                          # Spatial frequency distribution
    f += [g.mean() / 255, g.std() / 128, mag.mean() / 200]
    return np.array(f, np.float32)

def sample_photo_patches(img_paths, per_image=40, sizes=(64, 96, 128, 160), seed=0):
    """Sample real photograph patches for the realism comparison."""
    rng = np.random.default_rng(seed); out = []
    for p in img_paths:
        im = cv2.imread(p)
        if im is None: continue
        h, w = im.shape[:2]; got = 0
        for _ in range(per_image * 5):
            s = int(rng.choice(sizes))
            if s >= min(h, w): continue
            y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
            pt = im[y:y + s, x:x + s]
            if cv2.cvtColor(pt, cv2.COLOR_BGR2GRAY).std() < 8: continue      # Discard sky and nearly black regions
            out.append((os.path.basename(p), pt)); got += 1
            if got >= per_image: break
    return out

class PhotoRealismScorer:
    """Compare synthetic features with nearby real inscription features."""
    def __init__(self, patches, k=5, seed=0):
        names = sorted({n for n, _ in patches}); rng = np.random.default_rng(seed); rng.shuffle(names)
        half = set(names[:len(names) // 2])
        A = np.stack([features(p) for n, p in patches if n in half]); B = np.stack([features(p) for n, p in patches if n not in half])
        self.mu, self.sd = B.mean(0), B.std(0) + 1e-6
        self.B = (B - self.mu) / self.sd; self.k = k
        self.real_ref = self._knn((A - self.mu) / self.sd)
    def _knn(self, X):
        out = []
        for i in range(0, len(X), 256):
            d = np.sqrt(((X[i:i + 256, None] - self.B[None]) ** 2).sum(-1))
            out.append(np.sort(d, 1)[:, :self.k].mean(1))
        return np.concatenate(out)
    def score(self, imgs):
        return -self._knn((np.stack([features(x) for x in imgs]) - self.mu) / self.sd)

class RealismScorer:
    """Use real character crops as the reference feature distribution."""
    def __init__(self, real_imgs, k=5):
        R = np.stack([features(trim_flat_border(x)) for x in real_imgs])
        self.mu, self.sd = R.mean(0), R.std(0) + 1e-6
        self.R = (R - self.mu) / self.sd; self.k = k
        d = np.sqrt(((self.R[:, None] - self.R[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
        self.real_ref = np.sort(d, 1)[:, :k].mean(1)   # Estimate a threshold from distances between real samples
    def score(self, imgs):
        X = (np.stack([features(x) for x in imgs]) - self.mu) / self.sd
        d = np.sqrt(((X[:, None] - self.R[None]) ** 2).sum(-1))
        return -np.sort(d, 1)[:, :self.k].mean(1)

# Stroke extraction
LOG_STROKE = False   # Use log intensity to reduce illumination differences
def _hat_input(g):
    return np.log(g.astype(np.float32) + 4) if LOG_STROKE else g

def cast_shadow(h, w, rng, cell):
    """Generate a multiplicative shadow map for v8."""
    kind = rng.choice(['dapple', 'band', 'both'], p=[0.5, 0.25, 0.25])
    shade = rng.uniform(0.3, 0.65)
    sm = np.ones((h, w), np.float32)
    if kind in ('dapple', 'both'):
        lit_bg = rng.random() < 0.5                      # Dappled shadows or light
        base = np.full((h, w), 1.0 if lit_bg else shade, np.float32)
        n = int(rng.integers(6, 30) * h * w / (cell * cell * 4))
        for _ in range(max(3, n)):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            a, b = rng.uniform(0.08, 0.6) * cell, rng.uniform(0.05, 0.35) * cell
            cv2.ellipse(base, (int(cx), int(cy)), (int(a), int(b)), rng.uniform(0, 180), 0, 360, shade if lit_bg else 1.0, -1)
        sm = np.minimum(sm, base)
    if kind in ('band', 'both'):
        ang = rng.uniform(0, np.pi); bw = rng.uniform(0.15, 0.8) * cell
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.abs((xx - rng.uniform(0, w)) * np.cos(ang) + (yy - rng.uniform(0, h)) * np.sin(ang))
        sm = np.where(d < bw / 2, np.minimum(sm, shade), sm)
    return cv2.GaussianBlur(sm, (0, 0), rng.uniform(0.5, 3.0) * cell / 96)

def stroke_map(gray, size=96, k=15, clean=False):
    """Convert a grayscale crop into white strokes on a black background."""
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA) if gray.shape[:2] != (size, size) else gray
    g = _hat_input(cv2.GaussianBlur(g, (0, 0), 1.0))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se).astype(np.float32)
    m = bh if np.percentile(bh, 97) >= np.percentile(th, 97) else th
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    lo, hi = np.percentile(m, 50), np.percentile(m, 99.5)
    m = np.clip((m - lo) / (hi - lo + 1e-6), 0, 1)
    if clean:   # Remove small specks from stone texture
        bw = (m > 0.3).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if n > 1:
            big = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
            keep = (big >= 0.07 * size) & (st[:, cv2.CC_STAT_AREA] >= 0.002 * size * size); keep[0] = False
            m = m * cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    return (m * 255).astype(np.uint8)


# Vertical columns
def column_mask(chars, font_path, cell=128, rng=None, gap=(1.0, 1.25), edge_neighbors=()):
    """Build a vertical character mask with one cell per glyph."""
    rng = rng or np.random.default_rng()
    pitch = int(cell * rng.uniform(*gap)); n = len(chars)
    fs = int(cell * 0.9 * rng.uniform(0.85, 1.05))
    try: font = ImageFont.truetype(font_path, fs, index=0)
    except Exception: font = ImageFont.truetype(font_path, fs)
    H = pitch * n; canvas = Image.new('L', (cell * 2, H + pitch * 2), 0); d = ImageDraw.Draw(canvas)
    seq = [(i, c) for i, c in enumerate(chars)]
    if edge_neighbors:
        if edge_neighbors[0]: seq.append((-1, edge_neighbors[0]))
        if len(edge_neighbors) > 1 and edge_neighbors[1]: seq.append((n, edge_neighbors[1]))
    drew = False
    for i, c in seq:
        bb = d.textbbox((0, 0), c, font=font)
        if bb[2] - bb[0] <= 0: continue
        x = cell - (bb[0] + bb[2]) / 2 + rng.uniform(-0.04, 0.04) * cell
        y = pitch + i * pitch + pitch / 2 - (bb[1] + bb[3]) / 2 + rng.uniform(-0.04, 0.04) * cell
        d.text((x, y), c, fill=255, font=font); drew = drew or 0 <= i < n
    m = np.asarray(canvas)[pitch:pitch + H, cell // 2:cell // 2 + cell].astype(np.float32) / 255
    return m if drew and m.sum() > 10 else None

def camera_rect(img, rng, out_w=96, out_h=96):
    """Apply camera effects to a rectangular column."""
    H, W = img.shape[:2]; j = min(H, W) * 0.06
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, H), borderMode=cv2.BORDER_REFLECT)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 1.0))
    f = rng.uniform(0.55, 1.0)
    img = cv2.resize(cv2.resize(img, (max(4, int(out_w * f)), max(4, int(out_h * f))), interpolation=cv2.INTER_AREA), (out_w, out_h))
    img = img.astype(np.float32)
    if rng.random() < 0.7: img = img + rng.uniform(0.3, 1.2) * (img - cv2.GaussianBlur(img, (0, 0), 1.0))
    img = img + rng.normal(0, rng.uniform(2, 8), img.shape[:2])[..., None]
    ok, buf = cv2.imencode('.jpg', np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 92))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def make_synthetic_column(chars, font_path, sources, rng, cell=128, out_cell=64, style=None, src=None,
                          edge_neighbors=(), relief_v2=False, style_p=(0.35, 0.2, 0.25, 0.2)):
    """Generate a synthetic stone with several vertically arranged characters."""
    m = column_mask(chars, font_path, cell, rng, edge_neighbors=edge_neighbors)
    if m is None: return None, None, None, None
    keys = sorted(sources); src = src or keys[rng.integers(len(keys))]
    H, W = m.shape
    p = int(rng.choice([32, 40, 48])) * cell // 160
    tex = quilt_texture(sources[src], max(H, W), rng, p=max(24, p))[:H, :W]
    img, st = carve(tex, m, rng, style, relief_v2=relief_v2, style_p=style_p)
    oh = int(round(out_cell * H / W))
    return camera_rect(img, rng, out_cell, oh), st, src, cv2.resize(m, (out_cell, oh), interpolation=cv2.INTER_AREA)

def stroke_map_rect(gray, cell=64, k=11, clean=True):
    """Extract strokes from a rectangular column."""
    h, w = gray.shape[:2]
    g = cv2.resize(gray, (cell, max(cell // 4, int(round(h * cell / w)))), interpolation=cv2.INTER_AREA)
    g = _hat_input(cv2.GaussianBlur(g, (0, 0), 1.0))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se).astype(np.float32)
    m = bh if np.percentile(bh, 97) >= np.percentile(th, 97) else th
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    lo, hi = np.percentile(m, 50), np.percentile(m, 99.5)
    m = np.clip((m - lo) / (hi - lo + 1e-6), 0, 1)
    if clean:
        bw = (m > 0.3).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if n > 1:
            big = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
            keep = (big >= 0.07 * cell) & (st[:, cv2.CC_STAT_AREA] >= 0.002 * cell * cell); keep[0] = False
            m = m * cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    return (m * 255).astype(np.uint8)

STRIP_H, STRIP_W, STRIP_CHARS = 32, 128, 4
def to_strip(col_img, n_cells=None):
    """Rotate a vertical column left and pad it so the first character is leftmost."""
    r = cv2.rotate(col_img, cv2.ROTATE_90_COUNTERCLOCKWISE)          # Top becomes left
    h, w = r.shape[:2]
    n = n_cells or max(1, w / h)
    tw = int(min(STRIP_W, round(STRIP_H * n)))
    r = cv2.resize(r, (max(1, tw), STRIP_H), interpolation=cv2.INTER_AREA)
    out = np.zeros((STRIP_H, STRIP_W), np.uint8); out[:, :r.shape[1]] = r[:, :STRIP_W]
    return out

def char_to_strip(char_img):
    """Place one white-on-black character in a recognition strip."""
    c = cv2.resize(char_img, (STRIP_H, STRIP_H), interpolation=cv2.INTER_AREA)
    return to_strip(c, n_cells=1)

# Mix printed and cursive glyphs
def column_mask_items(items, cell=128, rng=None, gap=(1.0, 1.25), edge_neighbors=(), edge_font=None):
    """Build a column mask from a sequence of glyphs and their rendering modes."""
    rng = rng or np.random.default_rng()
    pitch = int(cell * rng.uniform(*gap)); n = len(items)
    H = pitch * n
    canvas = np.zeros((H + pitch * 2, cell * 2), np.float32)
    def put_font(i, ch, path):
        fs = int(cell * 0.9 * rng.uniform(0.85, 1.05))
        try: font = ImageFont.truetype(path, fs, index=0)
        except Exception: font = ImageFont.truetype(path, fs)
        im = Image.new('L', (cell * 2, pitch * 3), 0); d = ImageDraw.Draw(im)
        bb = d.textbbox((0, 0), ch, font=font)
        if bb[2] - bb[0] <= 0: return False
        x = cell - (bb[0] + bb[2]) / 2 + rng.uniform(-0.04, 0.04) * cell
        y = 1.5 * pitch - (bb[1] + bb[3]) / 2 + rng.uniform(-0.04, 0.04) * cell
        d.text((x, y), ch, fill=255, font=font)
        y0 = pitch + i * pitch - pitch
        a = np.asarray(im).astype(np.float32) / 255
        ys, ye = max(0, y0), min(canvas.shape[0], y0 + a.shape[0])
        canvas[ys:ye] = np.maximum(canvas[ys:ye], a[ys - y0:ye - y0]); return True
    def put_img(i, img):
        s = int(cell * rng.uniform(0.8, 1.0))
        a = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        cx = cell + int(rng.uniform(-0.04, 0.04) * cell); cy = pitch + i * pitch + pitch // 2 + int(rng.uniform(-0.04, 0.04) * cell)
        y0, x0 = cy - s // 2, cx - s // 2
        canvas[y0:y0 + s, x0:x0 + s] = np.maximum(canvas[y0:y0 + s, x0:x0 + s], a); return True
    drew = False
    for i, (ch, kind, payload) in enumerate(items):
        drew = (put_font(i, ch, payload) if kind == 'font' else put_img(i, payload)) or drew
    if edge_neighbors and edge_font:
        if edge_neighbors[0]: put_font(-1, edge_neighbors[0], edge_font)
        if len(edge_neighbors) > 1 and edge_neighbors[1]: put_font(n, edge_neighbors[1], edge_font)
    m = canvas[pitch:pitch + H, cell // 2:cell // 2 + cell]
    return m if drew and m.sum() > 10 else None

def make_synthetic_column_items(items, sources, rng, cell=128, out_cell=96, style=None, src=None, edge_neighbors=(), edge_font=None,
                                relief_v2=False, style_p=(0.35, 0.2, 0.25, 0.2), shadow=False):
    """Generate a column combining printed and cursive glyphs."""
    m = column_mask_items(items, cell, rng, edge_neighbors=edge_neighbors, edge_font=edge_font)
    if m is None: return None, None, None, None
    keys = sorted(sources); src = src or keys[rng.integers(len(keys))]
    H, W = m.shape
    p = int(rng.choice([32, 40, 48])) * cell // 160
    tex = quilt_texture(sources[src], max(H, W), rng, p=max(24, p))[:H, :W]
    img, st = carve(tex, m, rng, style, relief_v2=relief_v2, style_p=style_p)
    if shadow: img = np.clip(img.astype(np.float32) * cast_shadow(H, W, rng, cell)[..., None], 0, 255).astype(np.uint8)   # Add shadows in v8
    oh = int(round(out_cell * H / W))
    return camera_rect(img, rng, out_cell, oh), st, src, cv2.resize(m, (out_cell, oh), interpolation=cv2.INTER_AREA)
