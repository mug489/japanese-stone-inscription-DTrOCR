"""本物の石碑を列ごとに読むための補助
1) 石碑写真(Crop+CLAHE済み)から縦の列を自動で見つけ、4字分ずつの「かたまり」(v6)、または1字ずつ(v7)に分ける(人手なし)
2) 読み取り結果の『一致の点数』: 読んだ字の見本(フォントで描いた楷書・くずし字データの画像)と、石碑の刻線がどれだけ重なるか
"""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from segment import stroke_map_big, binarize, find_columns_rel, split_column, column_quality, runs
from synth import stroke_map_rect, to_strip, STRIP_H

# ---------------- 1) 列を見つけて、4字分ずつに分ける ----------------
def _column_extent(bw, c0, c1):
    """列の中で字(線)がある縦の範囲。小さなすき間はつなぎ、一番長い範囲を返す"""
    w = c1 - c0
    prof = bw[:, c0:c1].sum(1).astype(np.float32)
    on = prof > 0.04 * w
    rs = runs(on); merged = []
    for a, b in rs:
        if merged and a - merged[-1][1] < 0.6 * w: merged[-1] = (merged[-1][0], b)
        else: merged.append((a, b))
    return max(merged, key=lambda t: t[1] - t[0]) if merged else None, prof

def _split_by_length(prof, y0, y1, w, max_chars):
    """続け書き用: 字の高さ≒列の幅 として、max_chars 字分ごとに、投影の谷の近くで区切る"""
    n = max(1, int(round((y1 - y0) / (1.05 * w))))
    cuts = [y0]
    step = max_chars * (y1 - y0) / n
    c = y0 + step
    while c < y1 - 0.5 * w:
        lo, hi = int(max(y0 + 1, c - 0.4 * w)), int(min(y1 - 1, c + 0.4 * w))
        cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else int(c)); c = cuts[-1] + step
    cuts.append(y1)
    return [(a, b, max(1, int(round((b - a) / (1.05 * w))))) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 0.4 * w]

POLARITY_SEARCH = False   # v8: True にすると「暗い線(彫り込み)」「明るい線(浮き彫り・白い塗り)」の両方で列を探し、字の並びらしさが高い方を使う
def detect_columns(gray, work_w=900, q_min=0.25):
    """人手なしで縦の列を見つける。戻り値: (縮小率 s, 縮小後の形, 列[(質, x0, x1, 情報, 種類)] 右の列から, 窓k)
    楷書型の列の情報 = 字の四角のリスト、続け書き型 = (y0, y1, 縦の投影)"""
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
            if w <= 0.2 * g.shape[1] and (y1 - y0) >= 2.5 * w and 0.06 <= dens <= 0.35 and filled >= 0.55:   # 続け書きの列らしい: 縦に長く、線が途切れず、密度がほどほど
                cols.append((0.5 * filled, c0, c1, (y0, y1, prof), '続け書き型'))
        tot = sum(c[0] for c in cols)
        if best is None or tot > best[0]: best = (tot, k, cols)
    if best is None: return s, g.shape, [], None
    return s, g.shape, sorted(best[2], key=lambda c: -c[1]), best[1]          # 右の列から(縦書きの読む順)

def find_stele_columns(gray, work_w=900, q_min=0.25, max_chars=4):
    """人手なしで縦の列を見つけ、max_chars 字分ずつの『かたまり』に分ける。
    楷書の列(字の四角がそろう)は四角を max_chars 個ずつ、続け書き(くずし字)の列は長さで分ける。
    戻り値: [{'col','chunk','box'(元画像の座標),'n_est','quality','kind'('楷書型'/'続け書き型')}]"""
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
            if (y1 - y0) > 5.5 * w or (y1 - y0) < 0.5 * w: continue   # 4字分にしては長すぎる/短すぎる(字の並びでない)
            box = (int(max(0, c0 - pad) / s), int(max(0, y0 - pad) / s), int(min(shp[1], c1 + pad) / s), int(min(shp[0], y1 + pad) / s))
            out.append({'col': i, 'chunk': j, 'box': box, 'n_est': ne, 'quality': round(float(q), 3), 'kind': kind, 'k': k})
    return out

# ---------------- v7: 列の中を1字ずつに分ける(人手なし) ----------------
def split_equal_valleys(prof, y0, y1, w, pitch=1.05):
    """字の高さ≒列の幅×pitch として字数を見積もり、等間隔の位置に近い投影の谷で区切る。戻り値: [(y0, y1)]"""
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
    """石碑写真から、人手なしで1字ずつの四角を探す(右の列から、上→下の順)。
    楷書型の列は字の四角そのもの、続け書き型の列は『字の高さ≒列の幅』として投影の谷で区切る。
    戻り値: [{'col','idx','box'(元画像の座標・正方形),'kind','quality'}]"""
    s, shp, cols, k = detect_columns(gray, work_w, q_min)
    H, W = gray.shape[:2]; out = []
    for i, (q, c0, c1, info, kind) in enumerate(cols):
        w = c1 - c0; cx = (c0 + c1) / 2
        if kind == '楷書型': spans = [(b[1], b[3], b[2] - b[0]) for b in info]
        else:
            y0, y1, prof = info; spans = [(a, b, w) for a, b in split_equal_valleys(prof, y0, y1, w)]
        for j, (a, b, bw_) in enumerate(spans):
            side = margin * max(b - a, bw_, 0.8 * w)
            if (b - a) > 2.2 * w: continue                           # 1字にしては長すぎる
            out.append({'col': i, 'idx': j, 'box': _square(cx / s, (a + b) / 2 / s, side / s, W, H), 'kind': kind, 'quality': round(float(q), 3)})
    return out

def split_single_column(gray, k=15, margin=1.12):
    """1本の列だけが写った画像(縦長、合成石碑のテスト用)を1字ずつに分ける。石碑写真と同じ考え方(刻線→投影→谷)。
    戻り値: 元画像の座標の正方形 [(x0, y0, x1, y1)](上→下)"""
    H0, W0 = gray.shape[:2]; s = 96 / W0
    g = cv2.resize(gray, (96, max(8, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    bw = binarize(stroke_map_big(g, k), min_area=30)
    boxes = sorted(split_column(bw, 0, 96), key=lambda b: b[1])
    out = []
    for x0, y0, x1, y1 in boxes:
        side = margin * max(y1 - y0, x1 - x0, 0.8 * 96)
        out.append(_square(48 / s, (y0 + y1) / 2 / s, side / s, W0, H0))
    return out

# ---------------- 2) 一致の点数 ----------------
_font_cache = {}
def _font(path, size):
    key = (path, size)
    if key not in _font_cache:
        try: _font_cache[key] = ImageFont.truetype(path, size, index=0)
        except Exception: _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]

def render_char(ch, font_path, cell=96):
    """フォントで1字をきれいに描く(黒地に白、cell×cell)"""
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
    """位置の小さなずれを許して、形の重なり(正規化相関)の最大値"""
    best = -1.0; R = _norm(real)
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            best = max(best, float((R * _norm(cv2.warpAffine(ref, M, (ref.shape[1], ref.shape[0])))).sum()))
    return best

def match_score(col_gray, text, refs_for, cell=96, k=15, clean=True):
    """col_gray: 列(縦長)の灰色画像、text: 読み取り結果。
    refs_for(ch) → その字の見本画像のリスト(黒地に白)。戻り値: (平均点, 1字ごとの点)"""
    if not text: return 0.0, []
    sm = stroke_map_rect(col_gray, cell=cell, k=k, clean=clean)       # 縦長(幅 cell)
    n = len(text); h = sm.shape[0] / n
    scores = []
    for i, ch in enumerate(text):
        cellimg = sm[int(i * h):int((i + 1) * h)]
        cellimg = cv2.resize(cellimg, (cell, cell), interpolation=cv2.INTER_AREA)
        refs = refs_for(ch)
        scores.append(max([_shift_ncc(cellimg, r) for r in refs], default=0.0))
    return float(np.mean(scores)), [round(x, 3) for x in scores]


def char_score(stroke96, ch, refs_for):
    """1字の刻線画像(96×96、黒地に白)と、読んだ字の見本との形の重なり(最大の正規化相関)"""
    return max([_shift_ncc(stroke96, r) for r in refs_for(ch)], default=0.0) if ch else 0.0


# ---------------- 3) 碑ごとの全文 ----------------
def assemble_transcript(rows, t_mid):
    """rows: 1枚の写真のかたまり(列番号・かたまり番号・読み・1字ごとの点数)。右の列から上→下の順につなぎ、
    1字の一致の点数が t_mid 未満の字は［字?］として印を付ける。列の区切りは「／」"""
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

# ---------------- 列の見つけ方 v2: 字の大きさを何通りか仮定し、字の線を縦につないだ「列の帯」を、写真の中の場所ごとに探す ----------------
from segment import smooth


SCALES = (12, 16, 22, 30, 42, 58, 80, 110, 150)   # 仮定する字の大きさ(作業サイズでの px)
POLS = ('dark', 'bright')   # 彫り込み(暗い線) / 浮き彫り・白い塗り(明るい線)
BLUR = 0.05                 # 字の大きさに合わせたぼかし(石のざらつきを消す)。sigma = BLUR × 字の大きさ
MIN_FILL = 0.6              # 列の帯の高さのうち、字の四角が占める割合の下限
ISOLATED_MIN = 4            # となりに列が無い(1列だけの)場合に必要な字数
ISOLATED_Q = 0.45           # 〃 必要な列の質
ADD_Q = 0.6                 # ほかの大きさで見つかった列を加えるときに必要な列の質
SIDE_RATIO = 0.5            # 列のすぐ左右(列の間のすき間)の線の密度 ÷ 列の中の密度 の上限。草木・石のざらつきは左右も同じように混んでいる
ADD_SAME_POL = True         # 加えるのは、いちばん良かったのと同じ向き(暗い線/明るい線)のものだけ(刻み方は碑全体で同じ)

def _odd(x): x = int(round(x)); return x + 1 - x % 2

def _stroke(g, s, k, pol):
    """segment.stroke_map_big と同じ考え方(ブラックハット/トップハット)。字が大きいときは先にぼかして石のざらつきを消す"""
    gg = cv2.GaussianBlur(g, (0, 0), max(1.0, BLUR * s))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(gg, cv2.MORPH_BLACKHAT if pol == 'dark' else cv2.MORPH_TOPHAT, se).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    lo, hi = np.percentile(m, 50), np.percentile(m, 99.5)
    return np.clip((m - lo) / (hi - lo + 1e-6), 0, 1)

def _strips(bw, s):
    """字の線(白)を縦につないで列の帯にする。戻り値: [(x0, y0, x1, y1)]"""
    m = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(0.3 * s)), 1)))   # へん・つくりのすき間
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, int(0.7 * s)))))   # 字と字の間
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 0.8 * s or w < 0.4 * s: continue
        if w <= 1.7 * s: out.append((x, y, x + w, y + h)); continue
        if w > 8 * s: continue
        prof = smooth(bw[y:y + h, x:x + w].sum(0).astype(np.float32), max(2, s / 8))   # 隣の列とつながった帯: 縦の投影の谷で分ける
        on = prof > 0.08 * prof.max()
        for a0, a1 in runs(on):
            if 0.4 * s <= a1 - a0 <= 1.7 * s: out.append((x + a0, y, x + a1, y + h))
    return out

def _supported(cols):
    """本物の文の列は、となりに同じ幅・同じ高さの範囲の列が並ぶ。1列だけのものは字数が多く質が高いときだけ残す"""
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
    """戻り値は realread.detect_columns と同じ形: (縮小率, 縮小後の形, 列[(質, x0, x1, 字の四角, '楷書型')] 右から, 窓k)"""
    W0 = gray.shape[1]; work_w = work_w or min(W0, max_w); s_ = work_w / W0
    g = cv2.resize(gray, (work_w, int(gray.shape[0] * s_)), interpolation=cv2.INTER_AREA) if work_w != W0 else gray
    H, W = g.shape
    res = [(sc, s, k, cols, pol) for s in SCALES if s <= 0.5 * min(H, W) for pol in POLS for sc, k, cols in [_columns_at(g, s, pol, q_min)]]
    if not res: return s_, g.shape, [], None
    res.sort(key=lambda t: -t[0])
    _, s_best, k_best, chosen, pol_best = res[0]; chosen = list(chosen)
    for _, s, k, cols, pol in res[1:]:
        if ADD_SAME_POL and pol != pol_best: continue                    # 他の大きさ・向きで見つかった列(題字・名前など)も、重ならなければ加える
        for c in sorted(cols, key=lambda c: -c[0]):
            if c[0] >= ADD_Q and len(c[3]) >= 3 and all(_overlap(c, d) < 0.2 for d in chosen): chosen.append(c)
    chosen.sort(key=lambda c: (-(c[1] + c[2]) / 2, c[5][0]))       # 右の列から(縦書きの読む順)
    return s_, g.shape, [c[:5] for c in chosen], k_best

# ---------------- v2(11/12): 列の見つけ方 v2 と、v1 との組み合わせ ----------------
DETECT = 'v1'   # 'v1' = これまでの方法(写真全体の投影) / 'v2' = 字の大きさごとに列の帯を探す / 'v1+v2' = v1 に、重ならない v2 の列を足す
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
