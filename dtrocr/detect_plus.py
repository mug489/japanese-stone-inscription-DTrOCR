"""12/12: 評価のときだけ使う列の検出の改良(学習し直し不要)
1) CLUSTER: 本物の碑文の列は、となり合って並ぶ「かたまり(群)」になる。小さな群(木・台座の模様など)は捨てる
2) ORDER: 同じ縦の線上にある列(上下に分かれて見つかった列)をまとめて、右の線から・上から下の順に並べ直す(LCS は順番で数えるため)
realread.detect_columns を包む。MIN_FILL は realread.MIN_FILL をそのまま使う"""
import numpy as np
import realread as _rr
CLUSTER = False
CL_MIN_COLS, CL_MIN_CHARS = 3, 10      # これ未満の群は捨てる(ただし一番大きい群は必ず残す)
CL_GAP = 2.5                           # 列どうしの横のすき間が「列の幅 × これ」以内ならつながる
ORDER = False

def _yr(c):
    return (min(b[1] for b in c[3]), max(b[3] for b in c[3])) if c[4] == '楷書型' and c[3] else (c[3][0], c[3][1])

def _clusters(cols):
    n = len(cols); par = list(range(n))
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        a = cols[i]; ya = _yr(a); wa = a[2] - a[1]
        for j in range(i + 1, n):
            b = cols[j]; yb = _yr(b); wb = b[2] - b[1]; w = max(wa, wb)
            gx = max(0, max(a[1], b[1]) - min(a[2], b[2]))
            gy = max(0, max(ya[0], yb[0]) - min(ya[1], yb[1]))
            if gx <= CL_GAP * w and gy <= 3.0 * w and 0.5 <= wa / max(1, wb) <= 2.0: par[f(i)] = f(j)
    groups = {}
    for i in range(n): groups.setdefault(f(i), []).append(i)
    return list(groups.values())

def _filter(cols):
    if not cols: return cols
    gs = _clusters(cols)
    size = lambda g: sum(len(cols[i][3]) if cols[i][4] == '楷書型' else 1 for i in g)
    big = max(gs, key=size)
    keep = [i for g in gs if g is big or (len(g) >= CL_MIN_COLS or size(g) >= CL_MIN_CHARS) for i in g]
    return [cols[i] for i in sorted(keep)]

def _order(cols):
    """x の範囲が半分以上重なる列を同じ『線』にまとめ、線は右から、線の中は上から"""
    lines = []
    for c in sorted(cols, key=lambda c: -(c[1] + c[2]) / 2):
        for L in lines:
            d = L[0]; ov = max(0, min(c[2], d[2]) - max(c[1], d[1])) / max(1, min(c[2] - c[1], d[2] - d[1]))
            if ov >= 0.5: L.append(c); break
        else: lines.append([c])
    out = []
    for L in sorted(lines, key=lambda L: -np.mean([(c[1] + c[2]) / 2 for c in L])):
        out += sorted(L, key=lambda c: _yr(c)[0])
    return out

_orig = _rr.detect_columns
def detect_columns(gray, work_w=900, q_min=0.25):
    s, shp, cols, k = _orig(gray, work_w, q_min)
    if CLUSTER: cols = _filter(list(cols))
    if ORDER: cols = _order(list(cols))
    return s, shp, cols, k
_rr.detect_columns = detect_columns     # find_stele_columns / find_stele_chars もこれを使う
