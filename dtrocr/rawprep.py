"""新しく撮った写真(生のJPG)を、元の60枚と同じ形(石碑の切り出し + CLAHE、長辺1600以下)にする"""
import os, cv2, numpy as np
def detect_box(img, margin_ratio=0.05):
    """detect_crop_prototype.detect_stele_region と同じ方法(緑・青を背景として除き、残った大きな塊を石碑とする)"""
    h, w = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bg = cv2.bitwise_or(cv2.inRange(hsv, (35, 40, 30), (95, 255, 255)), cv2.inRange(hsv, (90, 20, 100), (130, 255, 255)))
    m = cv2.morphologyEx(cv2.bitwise_not(bg), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)), iterations=2)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ctr = np.array([w / 2, h / 2]); A = w * h; best, bs = None, -1
    for c in cs:
        x, y, cw, ch = cv2.boundingRect(c); ca = cv2.contourArea(c)
        if cw * ch == 0 or ca < 0.02 * A or ca > 0.85 * A: continue
        fill = ca / (cw * ch); asp = cw / ch
        if fill < 0.35 or asp < 0.15 or asp > 3.0: continue
        d = np.linalg.norm(np.array([x + cw / 2, y + ch / 2]) - ctr) / np.linalg.norm(ctr)
        s = 0.5 * ca / A + 0.3 * (1 - min(d, 1)) + 0.2 * fill
        if s > bs: bs, best = s, (x, y, cw, ch)
    if best is None: return None
    x, y, cw, ch = best; mx, my = int(cw * margin_ratio), int(ch * margin_ratio)
    return max(0, x - mx), max(0, y - my), min(w, x + cw + mx), min(h, y + ch + my)

def prep_raw(path, work_long=2000, out_long=1600):
    """戻り値: (CLAHE済みの灰色画像, 切り出しの枠(作業サイズの座標)または None, 作業サイズのカラー画像)
    石碑の場所は作業サイズ(長辺 work_long)で探し、切り出しは元の解像度から行う(小さな字をつぶさないため)。最後に長辺 out_long 以下にする"""
    full = cv2.imread(path)                                   # EXIF の向きは自動で直る
    if full is None: return None, None, None
    s = min(1.0, work_long / max(full.shape[:2]))
    img = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full
    box = detect_box(img)
    if box:
        x0, y0, x1, y1 = [int(round(v / s)) for v in box]
        crop = full[y0:y1, x0:x1]
    else: crop = full
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    s2 = min(1.0, out_long / max(g.shape[:2]))
    if s2 < 1: g = cv2.resize(g, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
    return g, box, img
