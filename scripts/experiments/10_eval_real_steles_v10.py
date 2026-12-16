# 本物の石碑を v10 で読む(元の大きさの写真に置き換え)
# Original Kaggle notebook; exported cells.
# セルを順に並べたもの。!pip などのシェルコマンドは「pass  # !pip ...」の形でコメントにしてある(手で実行する)。
# 部品(synth.py / segment.py / realread.py / rawprep.py)を埋め込んだセルは省略。中身は dtrocr/ にある。
# 実際に動かすときは、元の .ipynb を Kaggle で開くのが確実(パスや Input の設定が入っている)。

# # 本物の石碑を v9 で全部読んで、正解(石碑入力)で採点する
# 学習はしません(読むだけ)。**GPU T4 で 30〜40分**(列・字を見つける部分が CPU で約15分)。CPU だけだと数時間かかります。
# 
# **Input に入れるもの**(右側の「+ Add Input」)
# 1. `model_strip_v9.pt` の入ったデータセット(v9 の GPU 版の Output。v9 が無ければ正しい v8 でも読める)
# 2. `stele_synth_inputs`(元の60枚。これまでと同じ)
# 3. **新しい写真**: Drive の写真フォルダを丸ごとダウンロード(zip のままで可)→ New Dataset でアップロード。元の60枚の生写真が混ざっていても、自動で重複を除きます
# 4. (あれば)**正解**: Google スプレッドシート「石碑入力_1111」→ ファイル → ダウンロード → Microsoft Excel(.xlsx)→ New Dataset。無ければ読むだけ行い、採点はあとで Claude が行います
# 
# **設定**: Accelerator = GPU T4 x1(無ければ None でも可)、Internet = On(トークナイザの取得)
# 
# **出力**: `results_real.zip`(読み取り・採点の表、図、写真ごとの重ね描き、新しい写真の切り出し+CLAHE画像)

# ---------- [セル 1] ----------
# ===== 0. 設定 =====
import os, glob, re, json, time, unicodedata
RESULT_DIR = '/kaggle/working/results_real'
def gin(pat): return sorted(glob.glob(f'/kaggle/input/**/{pat}', recursive=True))
MID = 'rinna/japanese-gpt2-small'    # v8・v9 と同じデコーダ(トークナイザだけ取得。重みは v9 のファイルから)
MAX_TEXT_TOKENS = 16; GEN_STEPS = 12
V8_H, V8_W, V8_PATCH = 64, 256, (8, 8)
CELL, STROKE_K, STROKE_CLEAN, MAX_CHARS = 96, 15, True, 4
# 列・字の見つけ方の比較(正解で良い方を決める)
#   det: 'v1'=これまでの方法(写真全体の投影) / 'v2'=字の大きさごとに列の帯を探す(11/12、小さい字・多い列に強い) / 'v1+v2'=v1 に重ならない v2 の列を足す
#   pol=明暗両方で列を探す / log=明るさの対数で列を探す(影に強い)。どちらも v1 の設定
VARIANTS = [('v1', dict(det='v1', pol=False, log=False)), ('v1+v2', dict(det='v1+v2', pol=False, log=False)),
            ('v2', dict(det='v2', pol=False, log=False)), ('v1・対数', dict(det='v1', pol=False, log=True))]
READ_CHARS = True        # 1字ずつの読み方も行う(かたまり=4字ずつ と比べる)
CONF_T = -0.5            # 「確信度が高い」読みだけの版に使う(選んだトークンの平均対数確率)
RAW_WORK_LONG, OUT_LONG = 2000, 4032   # 新しい写真: 長辺2000で石碑の場所を探し、元の解像度で切り出し → CLAHE(11/21: 長辺1600に縮めると小さな字がつぶれるので、元の解像度のまま)
HIRES_MIN_SIDE = 2000  # 11/21: 元の60枚と同じ碑で、長辺がこれ以上の写真(名前を DBBA89C0.jpg のように先頭8文字にしたもの)は、縮小版の代わりに使う
MATCH_HIRES = True    # 11/21: 元の60枚の元の大きさの写真を、中身(特徴点)で自動で見つけて置き換える
MATCH_MIN, MATCH_RATIO = 100, 1.4   # 一致した特徴点がこれ以上、かつ同じ碑の別の写真より 1.4倍以上多いときだけ
MIN_CHAR_PX = 20      # 11/21: 字の大きさ(四角の辺)がこれより小さい単位は読めないことが多い(v9 の評価: 20px未満で碑文にある字は約2割、20px以上で約7割)。この大きさ以上だけの版も採点する
SKIP_IN_PATH = ('/batch_output/', 'results', 'overlay', 'B_real', '_debug', 'kuzushiji', 'fonts', '/real/')
MIN_PHOTO_SIDE = 300    # これより小さい画像は写真ではない(石碑から切り取った1字の画像など)ので使わない
ALLOW_NON_V8 = False    # True にすると、v8 の正しい学習(gen_ver 2)以外の重みでも止めずに読む
os.makedirs(RESULT_DIR, exist_ok=True)

# ===== [セル 2] 部品の埋め込み(省略: modules/ を参照) =====

# ---------- [セル 3] ----------
# ===== 2. 準備 =====
import sys, subprocess, shutil, zipfile
import numpy as np, cv2, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(os.cpu_count() or 2)
print('実行:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else f'CPU {os.cpu_count()}コア')
subprocess.run('pip -q install sentencepiece protobuf pillow-heif', shell=True)   # pillow-heif: iPhone の HEIC 写真を読むため
subprocess.run('apt-get -qq install -y fonts-noto-cjk > /dev/null 2>&1', shell=True)
for f, src in [('synth.py', SYNTH_SRC), ('segment.py', SEGMENT_SRC), ('realread.py', REALREAD_SRC), ('rawprep.py', RAWPREP_SRC)]:
    open(f'/kaggle/working/{f}', 'w', encoding='utf-8').write(src)
sys.path.insert(0, '/kaggle/working')
for m_ in ('synth', 'segment', 'realread', 'rawprep'): sys.modules.pop(m_, None)
import synth as _synth, segment as _seg, realread as _rr, rawprep
_synth.STRIP_H, _synth.STRIP_W = V8_H, V8_W      # 帯 64×256(1字 64×64)
_synth.LOG_STROKE = True                          # v8・v9 と同じ: 読む前の刻線は対数で取り出す
from synth import stroke_map_rect, to_strip

# zip のまま入っているものは展開
for z in gin('*.zip'):
    d = '/kaggle/working/unzipped/' + os.path.splitext(os.path.basename(z))[0]
    if not os.path.exists(d): zipfile.ZipFile(z).extractall(d)
def all_files(pat):
    return sorted(set(glob.glob(f'/kaggle/input/**/{pat}', recursive=True) + glob.glob(f'/kaggle/working/unzipped/**/{pat}', recursive=True)))
def key_of(p):   # 写真の名前の比較用(拡張子・_clahe・大文字小文字を無視)
    s = os.path.splitext(os.path.basename(str(p)))[0]
    return re.sub(r'_clahe$', '', s, flags=re.I).upper()

OLD = sorted({key_of(p): p for p in all_files('*_clahe.jpg') if '/batch_output/final/' in p}.items())
old_keys = {k for k, _ in OLD}
# HEIC(iPhone の写真)は JPEG に直してから使う(OpenCV では読めないため)
try:
    from pillow_heif import register_heif_opener; register_heif_opener(); _HEIC_OK = True
except Exception as e: print('HEIC を読む準備に失敗:', e); _HEIC_OK = False
def heic_to_jpg(p):
    from PIL import Image as _I, ImageOps as _IO
    os.makedirs('/kaggle/working/heic2jpg', exist_ok=True)
    out = '/kaggle/working/heic2jpg/' + os.path.splitext(os.path.basename(p))[0] + '.jpg'
    if not os.path.exists(out): _IO.exif_transpose(_I.open(p)).convert('RGB').save(out, quality=95)
    return out
_heic = [p for p in all_files('*') if os.path.splitext(p)[1].lower() in ('.heic', '.heif')] if _HEIC_OK else []
_conv = []
for p in _heic:
    try: _conv.append(heic_to_jpg(p))
    except Exception as e: print('HEIC を変換できない:', p, e)
if _heic: print(f'HEIC の写真 {len(_heic)}枚 → JPEG に変換 {len(_conv)}枚')
raw = [p for p in all_files('*') + _conv if os.path.splitext(p)[1].lower() in ('.jpg', '.jpeg', '.png')
       and not re.search(r'_clahe\.', p, re.I) and not any(s in p for s in SKIP_IN_PATH)]
old8 = {k[:8] for k in old_keys if re.match(r'^[0-9A-F]{8}-', k)}
old8_map = {k[:8]: k for k in old_keys if re.match(r'^[0-9A-F]{8}-', k)}
NEW, HIRES = {}, {}
for p in raw:
    k = key_of(p)
    if re.match(r'^[0-9A-F]{8}', k) and k[:8] in old8:          # 元の60枚と同じ碑の写真(名前の先頭8文字が同じ)
        try:
            from PIL import Image as _I
            if max(_I.open(p).size) >= HIRES_MIN_SIDE: HIRES[old8_map[k[:8]]] = p   # 11/21: 元の大きさの写真 → 縮小版の代わりに使う
        except Exception: pass
        continue
    if k in old_keys or k in NEW: continue   # 元の60枚の生写真は除く
    if re.fullmatch(r'\d+', k): continue                                   # 000.png などの番号だけの画像(1字の切り抜き)は使わない
    try:
        from PIL import Image as _I
        if min(_I.open(p).size) < MIN_PHOTO_SIDE: continue
    except Exception: continue
    NEW[k] = p
import hashlib
from collections import Counter
_seen = {}
for k in sorted(NEW):                       # 中身がまったく同じファイル(同じ写真が2回入っているなど)は1枚に
    h = hashlib.md5(open(NEW[k], 'rb').read()).hexdigest()
    if h in _seen: del NEW[k]
    else: _seen[h] = k
print(f'元の写真(切り出し+CLAHE済み) {len(OLD)}枚 / 新しい写真 {len(NEW)}枚(重複・元の写真の生データは除外)')
# 11/21: 元の60枚の「元の大きさの写真」を、名前ではなく中身(特徴点の一致)で探す(IMG_xxxx の名前のままでよい)
if MATCH_HIRES and NEW:
    _orb = cv2.ORB_create(nfeatures=3000); _bf = cv2.BFMatcher(cv2.NORM_HAMMING); _cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    def _feat(g, long_):
        s_ = min(1.0, long_ / max(g.shape)); g = cv2.resize(g, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA) if s_ < 1 else g
        return _orb.detectAndCompute(g, None)[1]
    def _good(d1, d2):
        if d1 is None or d2 is None or len(d2) < 2: return 0
        return sum(1 for x in _bf.knnMatch(d1, d2, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance)
    t_ = time.time()
    FO = {k: _feat(cv2.imread(p, cv2.IMREAD_GRAYSCALE), 1000) for k, p in OLD if k not in HIRES}
    FC = {}
    for k, p in NEW.items():
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None and max(im.shape) >= HIRES_MIN_SIDE: FC[k] = _feat(_cl.apply(cv2.resize(im, None, fx=1600 / max(im.shape), fy=1600 / max(im.shape), interpolation=cv2.INTER_AREA)), 1600)
    SC_ = {(ko, kc): _good(do, dc) for ko, do in FO.items() for kc, dc in FC.items()}
    _rows, _used = [], set()
    for (ko, kc), v in sorted(SC_.items(), key=lambda x: -x[1]):
        if ko in HIRES or kc in _used or v < MATCH_MIN: continue
        second = max([w for (a_, b_), w in SC_.items() if b_ == kc and a_ != ko] or [0])     # この写真が次に似ている元の写真
        if v < MATCH_RATIO * second: continue                                               # 同じ碑の別の写真と区別がつかない
        HIRES[ko] = NEW.pop(kc); _used.add(kc); _rows.append({'元の写真': ko, '元の大きさの写真': os.path.basename(HIRES[ko]), '一致した特徴点': v, '次に似ている元の写真との一致': second})
    pd.DataFrame(_rows).to_csv(f'{RESULT_DIR}/hires_match.csv', index=False, encoding='utf-8-sig')
    print(f'  中身で対応づけた元の大きさの写真 {len(_rows)}枚(候補 {len(FC)}枚、{time.time()-t_:.0f}s)→ hires_match.csv')
print(f'  元の60枚のうち、元の大きさの写真で置き換えるもの {len(HIRES)}枚:', sorted(k[:8] for k in HIRES))
print('  新しい写真のある場所:', Counter(os.path.dirname(p).replace('/kaggle/input/', '') for p in NEW.values()).most_common(6))
print('  名前の例:', [os.path.basename(p) for p in list(NEW.values())[:8]], '…')
print('  Input のデータセット:', sorted(os.listdir('/kaggle/input')))
PT = sorted(set(gin('*.pt') + all_files('*.pt')))
print('  モデルのファイル(.pt):', PT or 'なし')
assert PT, ('model_strip_v9.pt が Input にありません。v9 の GPU 版の Output(results.zip の中の model_strip_v9.pt)を'
            ' New Dataset にして Input に追加してください(zip のままでも可)')
assert OLD or NEW, '写真が見つかりません。Input を確認してください'

# ---------- [セル 4] ----------
# ===== 3. 新しい写真を元の60枚と同じ形に(石碑の切り出し → CLAHE)。結果は保存して確認できる =====
os.makedirs(f'{RESULT_DIR}/new_clahe', exist_ok=True); os.makedirs(f'{RESULT_DIR}/new_crop_check', exist_ok=True)
PHOTOS = {k: ('元', p) for k, p in OLD}
prep_log = []; t0 = time.time()
for k, p in sorted(list(NEW.items()) + list(HIRES.items())):
    out = f'{RESULT_DIR}/new_clahe/{k}_clahe.jpg'
    g, box, img = rawprep.prep_raw(p, RAW_WORK_LONG, OUT_LONG)
    if g is None: prep_log.append({'photo': os.path.basename(p), 'status': '読めない'}); continue
    cv2.imwrite(out, g, [cv2.IMWRITE_JPEG_QUALITY, 88])
    vis = img.copy()
    if box: cv2.rectangle(vis, box[:2], box[2:], (0, 0, 255), max(3, vis.shape[1] // 250))
    cv2.imwrite(f'{RESULT_DIR}/new_crop_check/{k}.jpg', cv2.resize(vis, None, fx=0.3, fy=0.3), [cv2.IMWRITE_JPEG_QUALITY, 75])
    PHOTOS[k] = ('元・高解像度' if k in HIRES else '新', out)
    prep_log.append({'photo': os.path.basename(p), 'key': k, 'cropped': box is not None, 'size': list(g.shape)})
pd.DataFrame(prep_log).to_csv(f'{RESULT_DIR}/new_photos_prep.csv', index=False, encoding='utf-8-sig')
print(f'新しい写真 {len(prep_log)}枚を処理({time.time()-t0:.0f}s)。切り出しできた {sum(r.get("cropped", False) for r in prep_log)}枚'
      ' / 切り出しの枠は new_crop_check/ で確認できます(できなかった写真は全体を使う)')

# ---------- [セル 5] ----------
# ===== 4. v9 のモデルを読み込む(GPT-2 の重みは v9 のファイルに入っているので、設定とトークナイザだけ取得) =====
from transformers import AutoTokenizer, AutoConfig
tok = AutoTokenizer.from_pretrained(MID)
if tok.bos_token_id is None: tok.bos_token = tok.cls_token or tok.eos_token
if tok.eos_token_id is None: tok.eos_token = tok.sep_token or tok.bos_token
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
hf = AutoConfig.from_pretrained(MID)

class Conv1D(nn.Module):
    def __init__(self, nx, nf):
        super().__init__(); self.weight = nn.Parameter(torch.zeros(nx, nf)); self.bias = nn.Parameter(torch.zeros(nf))
    def forward(self, x): return x @ self.weight + self.bias
class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h; self.c_attn = Conv1D(d, 3 * d); self.c_proj = Conv1D(d, d)
    def heads(self, t): B, T, D = t.shape; return t.view(B, T, self.h, D // self.h).transpose(1, 2)
    def forward(self, x, mask):
        B, T, D = x.shape; q, k, v = [self.heads(t) for t in self.c_attn(x).split(D, dim=2)]
        return self.c_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, D))
class MLP(nn.Module):
    def __init__(self, d, inner):
        super().__init__(); self.c_fc = Conv1D(d, inner); self.c_proj = Conv1D(inner, d)
    def forward(self, x): return self.c_proj(F.gelu(self.c_fc(x), approximate='tanh'))
class Block(nn.Module):
    def __init__(self, d, h, inner, eps):
        super().__init__(); self.ln_1 = nn.LayerNorm(d, eps=eps); self.attn = Attn(d, h); self.ln_2 = nn.LayerNorm(d, eps=eps); self.mlp = MLP(d, inner)
    def forward(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask); return x + self.mlp(self.ln_2(x))
class DTrOCR(nn.Module):          # v8 と同じ構造(学習用の dropout は読むだけなので省略)
    def __init__(self, V, n_pos):
        super().__init__(); d = hf.n_embd
        self.patch = nn.Conv2d(3, d, kernel_size=V8_PATCH, stride=V8_PATCH)
        self.n_patch = (V8_H // V8_PATCH[0]) * (V8_W // V8_PATCH[1])
        self.wte = nn.Embedding(V, d); self.wpe = nn.Embedding(n_pos, d)
        self.h = nn.ModuleList([Block(d, hf.n_head, hf.n_inner or 4 * d, hf.layer_norm_epsilon) for _ in range(hf.n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=hf.layer_norm_epsilon); self.head = nn.Linear(d, V, bias=False)
    def forward(self, pixels, ids, imask):          # v8 の forward と同じ(確認用)
        B = pixels.shape[0]
        x = torch.cat([self.patch(pixels).flatten(2).transpose(1, 2), self.wte(ids)], 1); T = x.shape[1]
        x = x + self.wpe(torch.arange(T, device=x.device))
        ok = torch.cat([torch.ones(B, self.n_patch, dtype=torch.bool, device=x.device), imask.bool()], 1)
        mask = (torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None] & ok[:, None, :])[:, None]
        for blk in self.h: x = blk(x, mask)
        return self.head(self.ln_f(x[:, self.n_patch:]))

# 列を読むモデルの重みを中身で探す(パッチ 8×8。v9 があれば v9、無ければ正しい v8)
cands = []
for h_ in PT:
    try: ck = torch.load(h_, map_location='cpu', weights_only=False)
    except Exception as e: print('読めない:', h_, e); continue
    print(f"  {h_}: パッチ {ck.get('patch')} / step {ck.get('step')} / gen_ver {ck.get('gen_ver')}")
    if ck.get('patch') == list(V8_PATCH): cands.append(((ck.get('gen_ver') or 0), ck.get('step') or 0, h_, ck))
    else: del ck
assert cands, 'model_strip_v9.pt(パッチ 8×8)が Input にありません'
gv, step_, path_, ck = max(cands, key=lambda c: (c[0], c[1]))
if gv < 2:   # 2 = 正しい v8 / 3 = v9。両方あれば新しい方(v9)を使う
    msg = (f'{os.path.basename(path_)} には「v8 の正しい学習」の印(gen_ver 2)がありません。11/10 の1回目(失敗した学習)の重みの可能性があります。'
           '2回目(成功した方)の Output の model_strip_v8.pt を Input に入れてください')
    assert ALLOW_NON_V8, msg
    print('※ 注意:', msg)
sd = {k: v.float() for k, v in ck['state_dict'].items()}
model = DTrOCR(sd['wte.weight'].shape[0], sd['wpe.weight'].shape[0]); model.load_state_dict(sd, strict=True)
model = model.to(dev).eval(); MODEL_NAME = f"{os.path.basename(path_)} (step {step_}, gen_ver {gv})"
MODEL_TAG = {2: 'v8', 3: 'v9', 4: 'v10'}.get(gv, '?')
print('読み込み:', MODEL_NAME, f'({MODEL_TAG})')
BOS, EOS, PAD = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
def decode(ids):
    out = []
    for i in ids:
        if i == EOS: break
        out.append(i)
    return tok.decode(out, skip_special_tokens=True).replace(' ', '').replace('▁', '').strip()
def to_pixels(u8):
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float().div_(255.).sub_(0.5).div_(0.5)
    return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
AMP = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

@torch.no_grad()
def generate_slow(imgs, bs=64, steps=GEN_STEPS):
    """v8 のノートブックと同じ読み方(毎回、全体を計算し直す)。確認用"""
    preds, confs = [], []; L = MAX_TEXT_TOKENS; steps = min(steps, L - 1)
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = torch.full((B, L), PAD, dtype=torch.long, device=dev); ids[:, 0] = BOS
        msk = torch.zeros((B, L), dtype=torch.long, device=dev); msk[:, 0] = 1
        done = torch.zeros(B, dtype=torch.bool, device=dev); lp_sum = torch.zeros(B, device=dev); n = torch.zeros(B, device=dev)
        for t in range(steps):
            with AMP(): logits = model(x, ids, msk)
            v, nxt = torch.log_softmax(logits[:, t].float(), -1).max(-1)
            lp_sum += torch.where(done, torch.zeros_like(v), v); n += (~done).float()
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt); ids[:, t + 1] = nxt; msk[:, t + 1] = 1; done |= nxt == EOS
            if bool(done.all()): break
        preds += [decode(r) for r in ids[:, 1:].tolist()]; confs += (lp_sum / n.clamp(min=1)).tolist()
    return preds, np.array(confs)

@torch.no_grad()
def generate_fast(imgs, bs=64, steps=GEN_STEPS):
    """同じ読み方を速く: 画像の部分(256トークン)は1回だけ計算して覚えておき、文字は1つずつ足していく"""
    steps = min(steps, MAX_TEXT_TOKENS - 1); preds, confs = [], []
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        with AMP():
            h = model.patch(x).flatten(2).transpose(1, 2); P = h.shape[1]; D = h.shape[2]
            h = h + model.wpe.weight[:P]
            kv = []
            for blk in model.h:
                q, k, v = [blk.attn.heads(t) for t in blk.attn.c_attn(blk.ln_1(h)).split(D, dim=2)]
                h = h + blk.attn.c_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, P, D))
                h = h + blk.mlp(blk.ln_2(h)); kv.append([k, v])
            tokn = torch.full((B,), BOS, dtype=torch.long, device=dev)
            done = torch.zeros(B, dtype=torch.bool, device=dev); lp_sum = torch.zeros(B, device=dev); n = torch.zeros(B, device=dev)
            out = []
            for t in range(steps):
                e = (model.wte(tokn) + model.wpe.weight[P + t])[:, None]
                for li, blk in enumerate(model.h):
                    q, k, v = [blk.attn.heads(t_) for t_ in blk.attn.c_attn(blk.ln_1(e)).split(D, dim=2)]
                    kv[li][0] = torch.cat([kv[li][0], k], 2); kv[li][1] = torch.cat([kv[li][1], v], 2)
                    e = e + blk.attn.c_proj(F.scaled_dot_product_attention(q, kv[li][0], kv[li][1]).transpose(1, 2).reshape(B, 1, D))
                    e = e + blk.mlp(blk.ln_2(e))
                v_, nxt = torch.log_softmax(model.head(model.ln_f(e[:, 0])).float(), -1).max(-1)
                lp_sum += torch.where(done, torch.zeros_like(v_), v_); n += (~done).float()
                nxt = torch.where(done, torch.full_like(nxt, EOS), nxt); out.append(nxt); done |= nxt == EOS; tokn = nxt
                if bool(done.all()): break
        preds += [decode(r) for r in torch.stack(out, 1).tolist()]; confs += (lp_sum / n.clamp(min=1)).tolist()
    return preds, np.array(confs)
BS = 128 if dev == 'cuda' else 32

# ---------- [セル 6] ----------
# ===== 5. すべての写真で列・字を見つけ、モデル(v9)で全部読む(推定「低」も捨てない) =====
items, strips = [], []          # items: 1つの読み取り単位(かたまり or 1字)の情報 / strips: モデルの入力(64×256)
t0 = time.time()
for vname, opt in VARIANTS:
    _rr.DETECT = opt.get('det', 'v1'); _rr.POLARITY_SEARCH = opt['pol']; _seg.LOG_STROKE = opt['log']
    for k, (src, p) in sorted(PHOTOS.items()):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        for c in _rr.find_stele_columns(g, max_chars=MAX_CHARS):
            x0, y0, x1, y1 = c['box']; crop = g[y0:y1, x0:x1]
            if crop.size == 0: continue
            strips.append(to_strip(stroke_map_rect(crop, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)))
            items.append({'variant': vname, 'method': 'かたまり', 'key': k, 'src': src, 'col': c['col'], 'pos': c['chunk'], 'box': c['box'], 'kind': c['kind']})
        if READ_CHARS:
            for c in _rr.find_stele_chars(g):
                x0, y0, x1, y1 = c['box']; crop = g[y0:y1, x0:x1]
                if crop.size == 0 or min(crop.shape) < 4: continue
                strips.append(to_strip(stroke_map_rect(crop, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN), n_cells=1))
                items.append({'variant': vname, 'method': '1字ずつ', 'key': k, 'src': src, 'col': c['col'], 'pos': c['idx'], 'box': c['box'], 'kind': c['kind']})
    print(f'  {vname}: 見つけた単位 累計 {len(items)} ({time.time()-t0:.0f}s)', flush=True)
_rr.DETECT = 'v1'; _rr.POLARITY_SEARCH = False; _seg.LOG_STROKE = False
strips = np.stack(strips)

# 速い読み方が元の読み方と同じ結果になるか確認(違えば元の読み方を使う)
chk = strips[np.random.default_rng(0).choice(len(strips), min(48 if dev == 'cuda' else 6, len(strips)), replace=False)]
a, _ = generate_slow(chk, bs=16); b, _ = generate_fast(chk, bs=16)
same = np.mean([x == y for x, y in zip(a, b)]); print(f'速い読み方の確認: 一致 {same:.0%}')
GEN = generate_fast if same >= 0.95 else generate_slow
t1 = time.time(); preds, confs = GEN(strips[:BS], bs=BS)
eta = (time.time() - t1) / min(BS, len(strips)) * len(strips); print(f'読む単位 {len(strips)} 個 / 見込み {eta/60:.0f}分')
p2, c2 = GEN(strips[BS:], bs=BS); preds += p2; confs = np.concatenate([confs, c2])
for it, pr, cf in zip(items, preds, confs): it['reading'] = pr; it['conf'] = round(float(cf), 3)
RD = pd.DataFrame(items)
RD['side'] = RD.box.map(lambda b: max(b[2] - b[0], b[3] - b[1]))
RD.loc[RD.method == 'かたまり', 'side'] = RD.loc[RD.method == 'かたまり', 'box'].map(lambda b: b[2] - b[0])   # かたまりは列の幅 ≒ 字の大きさ
# 小さすぎる単位を除いた版(同じ読みから作るので、読み直しはしない)
_add = []
for v in [v for v, _ in VARIANTS if v.startswith(('v2', 'v1+v2'))]:
    x = RD[(RD.variant == v) & (RD.side >= MIN_CHAR_PX)].copy(); x['variant'] = f'{v}・{MIN_CHAR_PX}px以上'; _add.append(x)
if _add: RD = pd.concat([RD] + _add, ignore_index=True)
RD.to_csv(f'{RESULT_DIR}/real_readings_all.csv', index=False, encoding='utf-8-sig')
print(f'読み終わり({(time.time()-t1)/60:.1f}分)')
display(RD.groupby(['variant', 'method']).agg(単位=('reading', 'size'), 読んだ字数=('reading', lambda s: int(s.str.len().sum())),
                                              写真=('key', 'nunique')).reset_index())

# ---------- [セル 7] ----------
# ===== 6. 写真ごとの全文(右の列から上→下。列の区切り「／」) =====
def transcript(d, conf_t=None):
    cols = {}
    for r in d.sort_values(['col', 'pos']).itertuples():
        if conf_t is not None and r.conf < conf_t: continue
        cols.setdefault(r.col, []).append(r.reading)
    return '／'.join(''.join(v) for _, v in sorted(cols.items()))
TR = []
for (vname, meth, k), d in RD.groupby(['variant', 'method', 'key']):
    TR.append({'variant': vname, 'method': meth, 'key': k, 'transcript': transcript(d), 'transcript_conf': transcript(d, CONF_T)})
TR = pd.DataFrame(TR); TR.to_csv(f'{RESULT_DIR}/real_transcripts.csv', index=False, encoding='utf-8-sig')
print('写真ごとの全文 → real_transcripts.csv(transcript=全部 / transcript_conf=確信度の高い読みだけ)')

# ---------- [セル 8] ----------
# ===== 7. 正解(石碑入力)で採点。正解が無い写真は採点しない =====
DROP = set('／/|｜ 　\t\n\r、。，．,.・:：;；!！?？「」『』（）()［］[]【】〈〉《》〔〕"\'“”‘’-－ー〜～…‥〓')
def norm(s):
    s = unicodedata.normalize('NFKC', str(s or ''))
    return ''.join(c for c in s if c not in DROP and not c.isspace())
def ed(a, b):          # 編集距離(行ごとに numpy で計算)
    if not a: return len(b)
    if not b: return len(a)
    bb = np.array([ord(c) for c in b]); prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        tmp = np.minimum(prev[1:] + 1, prev[:-1] + (bb != ord(ca)))
        cur = np.concatenate([[i], tmp]); j = np.arange(len(b) + 1)
        prev = np.minimum.accumulate(cur - j) + j
    return int(prev[-1])
def lcs(a, b):         # 順番を保って一致した字数
    if not a or not b: return 0
    bb = np.array([ord(c) for c in b]); prev = np.zeros(len(b) + 1, int)
    for ca in a:
        cur = np.concatenate([[0], np.maximum(prev[1:], prev[:-1] + (bb == ord(ca)))])
        prev = np.maximum.accumulate(cur)
    return int(prev[-1])
def bag(a, b):         # 順番を見ない一致(多重集合の共通部分)
    from collections import Counter
    return sum((Counter(a) & Counter(b)).values())

truth_files = [p for p in all_files('*.xlsx') + all_files('*.csv') if 'results' not in p]
GT = None
for f in truth_files:
    try:
        sheets = pd.read_excel(f, sheet_name=None) if f.endswith('.xlsx') else {'csv': pd.read_csv(f)}
    except Exception as e: print('読めない:', f, e); continue
    for nm, df in sheets.items():
        cols = {str(c).split('\n')[0].strip(): c for c in df.columns}
        if 'photo' in cols and 'truth' in cols:
            GT = pd.DataFrame({c: df[cols[c]] for c in ['photo', 'truth', 'script', 'same_stele_as', 'note'] if c in cols})
            print('正解:', f, '/', nm); break
    if GT is not None: break
if GT is None:
    print('正解ファイルが Input にありません → 採点は省略(results_real.zip を Claude に渡せば採点します)'); SC = None
else:
    GT = GT[GT.truth.notna() & (GT.truth.astype(str).str.strip() != '')].copy()
    GT['key'] = GT.photo.map(key_of); GT['truth_n'] = GT.truth.map(norm)
    for c_ in ('note', 'script'): GT[c_] = GT[c_].fillna('').astype(str) if c_ in GT else ''
    GT['vertical'] = ~GT.note.str.contains('横書き')
    have = set(PHOTOS)
    print(f'正解あり {len(GT)}枚(写真が見つかった {GT.key.isin(have).sum()}枚)/ 正解の字数 {GT.truth_n.str.len().sum()}')
    rows = []
    for g_ in GT[GT.key.isin(have)].itertuples():
        for (vname, meth), d in TR.groupby(['variant', 'method']):
            hit = d[d.key == g_.key]
            for which in ('transcript', 'transcript_conf'):
                pr = norm(hit[which].iloc[0]) if len(hit) else ''
                t = g_.truth_n
                rows.append({'variant': vname, 'method': meth, 'which': '全部' if which == 'transcript' else '確信度高', 'key': g_.key, 'photo': g_.photo,
                             'script': g_.script, 'vertical': g_.vertical, 'src': PHOTOS[g_.key][0], 'n_truth': len(t), 'n_pred': len(pr),
                             'edit': ed(pr, t), 'lcs': lcs(pr, t), 'bag': bag(pr, t), 'pred': pr, 'truth': t})
    SC = pd.DataFrame(rows); SC['cer'] = SC.edit / SC.n_truth.clip(lower=1)
    SC.to_csv(f'{RESULT_DIR}/real_scores_per_photo.csv', index=False, encoding='utf-8-sig')
    def agg(d):
        nt, npd = d.n_truth.sum(), d.n_pred.sum()
        return pd.Series({'写真': len(d), '正解の字数': nt, '読んだ字数': npd, 'CER': d.edit.sum() / max(1, nt),
                          '順番どおり一致/正解(再現率)': d.lcs.sum() / max(1, nt), '順番どおり一致/読んだ字(適合率)': d.lcs.sum() / max(1, npd),
                          '字の一致(順番なし)/正解': d.bag.sum() / max(1, nt), '字の一致(順番なし)/読んだ字': d.bag.sum() / max(1, npd)})
    S = SC[SC.vertical].groupby(['variant', 'method', 'which']).apply(agg).reset_index()
    S.to_csv(f'{RESULT_DIR}/real_scores_summary.csv', index=False, encoding='utf-8-sig')
    print('縦書きの碑だけ(横書きは列の探し方が対応していないので除外)'); display(S.round(3))
    S2 = SC[SC.vertical & (SC.which == '全部')].groupby(['variant', 'method', 'script']).apply(agg).reset_index()
    S2.to_csv(f'{RESULT_DIR}/real_scores_by_script.csv', index=False, encoding='utf-8-sig'); display(S2.round(3))
    S3 = SC[SC.vertical & (SC.which == '全部')].groupby(['variant', 'method', 'src']).apply(agg).reset_index()
    S3.to_csv(f'{RESULT_DIR}/real_scores_old_new.csv', index=False, encoding='utf-8-sig'); display(S3.round(3))
    best = S[S.which == '全部'].sort_values('順番どおり一致/正解(再現率)', ascending=False).iloc[0]
    print(f"一番多く正しく読めた組み合わせ: {best.variant}・{best.method}(正解の字の {best['順番どおり一致/正解(再現率)']:.1%} を順番どおりに読めた)")

# ---------- [セル 9] ----------
# ===== 8. 図と、写真ごとの重ね描き(かたまり・標準) =====
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image as PImage, ImageDraw as PDraw, ImageFont as PFont
jpf = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if jpf:
    from matplotlib import font_manager as fm; fm.fontManager.addfont(jpf[0]); plt.rcParams['font.family'] = fm.FontProperties(fname=jpf[0]).get_name()
if SC is not None:
    d = S[S.which == '全部']; lab = [f'{a}\n{b}' for a, b in zip(d.variant, d.method)]; x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(1.6 * len(d) + 2, 4))
    ax.bar(x - 0.2, d['順番どおり一致/正解(再現率)'], 0.4, label='正解の字のうち、順番どおりに読めた割合', color='#2a7ab0')
    ax.bar(x + 0.2, d['順番どおり一致/読んだ字(適合率)'], 0.4, label='読んだ字のうち、正解と合っていた割合', color='#e08a1e')
    ax.set_xticks(x, lab); ax.set_ylabel('割合'); ax.set_title(f'本物の石碑(縦書き {int(d["写真"].iloc[0])}枚)・{MODEL_TAG}'); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/fig_real_scores.png', dpi=150); plt.close()
os.makedirs(f'{RESULT_DIR}/overlays', exist_ok=True)
OV_VARIANT = 'v2' if (RD.variant == 'v2').any() else VARIANTS[0][0]   # 重ね描きは v2 の見つけ方(かたまり)
fnt_path = jpf[0] if jpf else None
for k, (src, p) in sorted(PHOTOS.items()):
    d = RD[(RD.key == k) & (RD.variant == OV_VARIANT) & (RD.method == 'かたまり')]
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE); vis = PImage.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)); dr = PDraw.Draw(vis)
    fs = max(14, g.shape[1] // 45); fnt = PFont.truetype(fnt_path, fs) if fnt_path else None
    for r in d.itertuples():
        x0, y0, x1, y1 = r.box; c = (27, 175, 122) if r.conf >= CONF_T else (230, 120, 0)
        dr.rectangle([x0, y0, x1, y1], outline=c, width=max(2, g.shape[1] // 300))
        if fnt and r.reading: dr.text((x1 + 3, y0), '\n'.join(r.reading), fill=c, font=fnt)
    if max(vis.size) > 1600: vis = vis.resize((int(vis.size[0] * 1600 / max(vis.size)), int(vis.size[1] * 1600 / max(vis.size))))
    vis.save(f'{RESULT_DIR}/overlays/{k}.jpg', quality=80)
print(f'図: fig_real_scores.png / 重ね描き: overlays/({OV_VARIANT}・かたまり。緑=確信度高、橙=低)')

# ---------- [セル 10] ----------
# ===== 9. 保存 =====
json.dump({'model': MODEL_NAME, 'device': dev, 'n_old': len(OLD), 'n_new': len(NEW), 'variants': VARIANTS, 'conf_t': CONF_T,
           'summary': (S.to_dict('records') if SC is not None else None)}, open(f'{RESULT_DIR}/summary.json', 'w'), ensure_ascii=False, indent=1, default=str)
shutil.make_archive('/kaggle/working/results_real', 'zip', RESULT_DIR)
# 11/22: チャットに送る用の小さい zip(採点の表・図・対応表だけ。写真と全部の読みは入れない)
import zipfile as _zf
with _zf.ZipFile('/kaggle/working/results_real_small.zip', 'w', _zf.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(RESULT_DIR)):
        if f.endswith(('.csv', '.json', '.png')) and f != 'real_readings_all.csv': z.write(f'{RESULT_DIR}/{f}', f)
print('→ チャットに送るのは results_real_small.zip(', round(os.path.getsize('/kaggle/working/results_real_small.zip') / 1e6, 1), 'MB)')
print('→ 右側の Output から results_real.zip をダウンロードしてください')
