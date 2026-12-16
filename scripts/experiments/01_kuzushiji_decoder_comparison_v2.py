# くずし字でデコーダ3種を比較(v2 再実験)
# Original Kaggle notebook; exported cells.
# セルを順に並べたもの。!pip などのシェルコマンドは「pass  # !pip ...」の形でコメントにしてある(手で実行する)。
# 部品(synth.py / segment.py / realread.py / rawprep.py)を埋め込んだセルは省略。中身は dtrocr/ にある。
# 実際に動かすときは、元の .ipynb を Kaggle で開くのが確実(パスや Input の設定が入っている)。

# # 石碑OCR研究 — DTrOCR デコーダ比較(くずし字+普通の漢字データ)
# 
# **Kaggle用です。右側の「Session options(設定)」で「ACCELERATOR → GPU T4 x2」「INTERNET → On」にしてから実行してください。**
# (Internetを選ぶには、Kaggleアカウントの電話番号認証が必要です)
# 
# 長時間かかるので、**右上の「Save Version」→「Save & Run All (Commit)」でバックグラウンド実行**するのがおすすめです(ブラウザを閉じても最後まで動き、結果は「Output」に残ります)。
# くずし字データ(Kuzushiji-Kanji 漢字3,832種・K-49 ひらがな49種)はCODHから直接ダウンロードします。
# 
# ## 内容
# DTrOCRのデコーダをGPT-2系の日本語LMに差し替え、同一条件(同じデータ・同じ順序・同じステップ数)で学習し、文字正解率を比較します(plan.md 3章の予備実験)。
# 
# 学習データ: くずし字(Kuzushiji-Kanji・K-49)+ 普通の漢字(KanjiVGの字形 + 元リポジトリ同梱の日本語フォント41種で描画)
# 
# テストデータ: Kkanji / K49 / 普通の漢字(学習に使っていないフォントで描画) 各最大5,000枚
# 
# ## 注意
# - DTrOCRは事前学習済みGPT-2の重みを1層ずつコピーする構造(元リポジトリ `dtrocr/model.py` と同じ。このノートブック内に同じ構造を実装)のため、**GPT-2アーキテクチャのモデルしか差し替えられません**。
# - **v2(2026-10-03)の変更点**: v1では段階1(普通の漢字のみ)の学習が立ち上がらず全テスト0%だったため、①画像側の学習率を上げる(LR_NEW)、②出力層をGPT-2の単語埋め込みから開始、③普通の漢字の描画枚数を4→12枚/字、④データ拡張、⑤段階1のサンプル数を2倍、⑥段階2で普通の漢字を3倍に水増しして混ぜる、⑦「普通の漢字(学習フォント)」テストを追加。
# - **くずし字を学習させる前と後を比較**します: 段階1(学習前)=普通の漢字データだけで学習して評価 → 段階2(学習後)=同じモデルにくずし字+普通の漢字データで追加学習して評価。比較しない場合は設定で `COMPARE_BEFORE_AFTER = False`。
# - 所要時間の目安(T4, 2段階込み): rinna-xsmall 約30分 / rinna-small・colorfulscoop 各約1時間20分(合計 約3時間)。
# - 結果は各モデル終了ごとに `/kaggle/working/results/` に保存されます(終了後、ノートブックの「Output」タブからダウンロードできます)。

# ---------- [セル 1] ----------
# ===== 0. 設定(必要ならここだけ変更) =====
CANDIDATES = [
    # (表示名,                         Hugging FaceのモデルID,           バッチサイズ)
    ("rinna-gpt2-small (baseline)",  "rinna/japanese-gpt2-small",   64),
    ("rinna-gpt2-xsmall",            "rinna/japanese-gpt2-xsmall",  64),
    ("colorfulscoop-gpt2-small-ja",  "colorfulscoop/gpt2-small-ja", 64),
    # ("rinna-gpt2-medium",          "rinna/japanese-gpt2-medium",  32),   # 1モデル約3時間かかるため既定では外す
    # ("abeja-gpt2-large-japanese",  "abeja/gpt2-large-japanese",   16),   # A100なら有効化推奨(T4では非常に遅い)
]
TRAIN_SAMPLES = 192_000      # 各モデルが学習で見るサンプル数(=ステップ数×バッチサイズ)。全モデル共通
LR = 1e-4                    # 事前学習済みのGPT-2部分の学習率
LR_NEW = 1e-3                # ゼロから学習する部分(画像パッチ埋め込み・位置埋め込み)の学習率。v1では1e-4で学習が立ち上がらなかった
AUGMENT = True               # 学習時のデータ拡張(太さ・ぼかし・ノイズ・位置ずれ)
WARMUP = 300
MAX_TEXT_TOKENS = 16         # 1文字ラベルなので16トークンで十分(元実装は128)
SEED = 0
RESULT_DIR = '/kaggle/working/results'   # ここに保存したものがKaggleの「Output」に残る
USE_STANDARD_KANJI = True    # 普通の漢字(楷書・活字)データも学習に加える: KanjiVG + 日本語フォント41種(元リポジトリ同梱)
STD_FONT_PER_CHAR = 12       # 1文字あたりのフォント描画枚数(学習用)。v1の4枚では少なすぎた
COMPARE_BEFORE_AFTER = True  # くずし字を学習させる「前」と「後」を比較する(2段階学習)
                             #   段階1(学習前): 普通の漢字データだけで学習 → 評価
                             #   段階2(学習後): 段階1のモデルに、くずし字+普通の漢字データで追加学習 → 評価
STAGE1_SAMPLES = 192_000     # 段階1で見るサンプル数(段階2は TRAIN_SAMPLES)
STD_OVERSAMPLE = 3           # 段階2で普通の漢字を何倍に水増しして混ぜるか(くずし字に偏りすぎないように)

# ---------- [セル 2] ----------
# ===== 1. 環境準備 =====
import os, sys, subprocess
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout or 'GPUが見つかりません。右側の設定で ACCELERATOR を GPU T4 x2 にしてください。')
import urllib.request
try: urllib.request.urlopen('https://huggingface.co', timeout=10); print('インターネット接続: OK')
except Exception: raise RuntimeError('インターネットに接続できません。右側の設定で INTERNET を On にしてください(電話番号認証が必要)。')
# 実行環境に入っているtransformersをそのまま使い、DTrOCRのモデル本体はこのノートブック内で定義します
# (元実装と同じ構造・同じ重みの読み込み方)。
pass  # !pip -q install sentencepiece protobuf fonttools
pass  # !apt-get -qq install -y fonts-noto-cjk fonts-ipafont-gothic > /dev/null 2>&1
import transformers; print('transformers', transformers.__version__, '/ torch', __import__('torch').__version__, '/ python', sys.version.split()[0])
os.makedirs(RESULT_DIR, exist_ok=True)

# ---------- [セル 3] ----------
# ===== 2. データのダウンロード(CODH公開データ、CC BY-SA 4.0) =====
os.makedirs('/tmp/kdata', exist_ok=True)   # データはOutputに残さないよう /tmp に置く
pass  # %cd /tmp/kdata
if not os.path.exists('kkanji2'):
    pass  # !wget -q https://codh.rois.ac.jp/kmnist/dataset/kkanji/kkanji.tar && tar -xf kkanji.tar && rm kkanji.tar
for f in ['k49-train-imgs.npz', 'k49-train-labels.npz', 'k49-test-imgs.npz', 'k49-test-labels.npz', 'k49_classmap.csv']:
    if not os.path.exists(f):
        pass  # !wget -q https://codh.rois.ac.jp/kmnist/dataset/k49/{f}
pass  # !ls /tmp/kdata | head
assert os.path.isdir('/tmp/kdata/kkanji2') and os.path.exists('/tmp/kdata/k49-train-imgs.npz'), 'くずし字データのダウンロードに失敗しました(INTERNETがOnか確認してください)'
pass  # %cd /kaggle/working

# ---------- [セル 4] ----------
# ===== 3. 画像の読み込み(全画像を 32x128 にリサイズしてメモリに保持 → GPU学習を高速化) =====
import glob, json, csv, time, random, math, base64, io
import numpy as np, cv2, torch
from collections import Counter, defaultdict
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
H_IMG, W_IMG = 32, 128   # 元実装 DTrOCRConfig の image_size と同じ

def to_input(gray):            # gray: uint8 (h,w) → uint8 (32,128)。元実装(ViT processor)と同じく横長に引き伸ばす
    return cv2.resize(gray, (W_IMG, H_IMG), interpolation=cv2.INTER_LINEAR)

t0 = time.time()
kk_files = sorted(glob.glob('/tmp/kdata/kkanji2/*/*.png'))
kk_labels = [chr(int(os.path.basename(os.path.dirname(f))[2:], 16)) for f in kk_files]
kk_imgs = np.stack([to_input(cv2.imread(f, cv2.IMREAD_GRAYSCALE)) for f in kk_files])
cmap = {}
with open('/tmp/kdata/k49_classmap.csv', encoding='utf-8') as fp:
    for row in csv.reader(fp):
        if row and row[0].isdigit(): cmap[int(row[0])] = row[2]
def load_k49(split):
    X = np.load(f'/tmp/kdata/k49-{split}-imgs.npz')['arr_0']; y = np.load(f'/tmp/kdata/k49-{split}-labels.npz')['arr_0']
    return np.stack([to_input(x) for x in X]), [cmap[int(v)] for v in y]
k49_tr_imgs, k49_tr_labels = load_k49('train')
k49_te_imgs, k49_te_labels = load_k49('test')
print(f'Kkanji {len(kk_files)}枚 / {len(set(kk_labels))}クラス, K49 train {len(k49_tr_labels)} test {len(k49_te_labels)}  ({time.time()-t0:.0f}s)')

# ---------- [セル 5] ----------
# ===== 3b. 普通の漢字データ(KanjiVG の字形 + 日本語フォント41種で描画) =====
# 元リポジトリ(GitHub)に同梱されている KanjiVG(約6,700字の楷書字形, CC BY-SA 3.0)と
# text_renderer 用の日本語フォント41種を使い、くずし字データと同じ「黒地に白文字・64x64」の画像を作る。
# フォントは系統ごとに学習用/テスト用に分け、テストは「学習で見ていないフォント」で評価する。
std_tr_imgs, std_tr_labels, std_te_imgs, std_te_labels = [], [], [], []
std_seen_imgs, std_seen_labels = [], []   # 学習に使ったフォントで描き直したテスト画像(覚えたかの確認用)
if USE_STANDARD_KANJI:
    import zipfile, re
    from functools import lru_cache
    from fontTools.ttLib import TTFont
    from PIL import Image, ImageDraw, ImageFont
    if not os.path.exists('/tmp/dtrocr_repo'):
        pass  # !git clone -q --depth 1 https://github.com/s1310036/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture.git /tmp/dtrocr_repo
    REPO = '/tmp/dtrocr_repo'
    z = zipfile.ZipFile(f'{REPO}/kanjivg/kanjivg-20240807-all.zip')
    kvg_files = {}
    for name in z.namelist():
        m = re.fullmatch(r'kanji/([0-9a-f]{5})\.svg', name)
        if m:
            ch = chr(int(m.group(1), 16))
            if 0x3041 <= ord(ch) <= 0x30FA or 0x4E00 <= ord(ch) <= 0x9FFF: kvg_files[ch] = name
    std_chars = sorted(kvg_files)
    TEST_FONT_KEYS = ('GenEiKoburiMin', 'ZenMaruGothic', 'ipam', 'honokamin')   # テスト専用(学習では使わない)フォント系統
    fonts = []
    for f in sorted(glob.glob(f'{REPO}/text_renderer/workspace/font/*')):
        try: cmap = set(TTFont(f, fontNumber=0).getBestCmap())
        except Exception as e: print('skip font', os.path.basename(f), e); continue
        fonts.append((f, cmap, any(k in os.path.basename(f) for k in TEST_FONT_KEYS)))
    tr_fonts = [x for x in fonts if not x[2]]; te_fonts = [x for x in fonts if x[2]]
    print(f'KanjiVG {len(std_chars)}字 / フォント 学習用{len(tr_fonts)}種・テスト用{len(te_fonts)}種')

    @lru_cache(maxsize=256)
    def _f(path, size): return ImageFont.truetype(path, size)
    def render_font(ch, path, r):
        f = _f(path, int(r.integers(44, 58)))
        im = Image.new('L', (64, 64), 0); d = ImageDraw.Draw(im)
        l, t, rr, b = d.textbbox((0, 0), ch, font=f)
        d.text(((64 - (rr - l)) / 2 - l + int(r.integers(-3, 4)), (64 - (b - t)) / 2 - t + int(r.integers(-3, 4))), ch, font=f, fill=255)
        M = cv2.getRotationMatrix2D((32, 32), r.uniform(-4, 4), r.uniform(0.9, 1.05))
        return cv2.warpAffine(np.asarray(im), M, (64, 64))
    try:
        pass  # !pip -q install cairosvg
        import cairosvg
        def render_kvg(ch):
            svg = z.read(kvg_files[ch]).decode('utf-8')
            svg = re.sub(r'<g id="kvg:StrokeNumbers.*?</g>', '', svg, flags=re.S)       # 筆順番号を消す
            png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=64, output_height=64)
            a = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            return cv2.dilate(a[..., 3], np.ones((2, 2), np.uint8))                      # 線(不透明部分)を白に
    except Exception as e:
        print('KanjiVGの描画をスキップ(フォント描画のみ使用):', e); render_kvg = None
    r = np.random.default_rng(SEED + 3); t0 = time.time()
    for ch in std_chars:
        cand = [f for f, cm, _ in tr_fonts if ord(ch) in cm]
        for f in (r.choice(cand, min(STD_FONT_PER_CHAR, len(cand)), replace=False) if cand else []):
            std_tr_imgs.append(to_input(render_font(ch, f, r))); std_tr_labels.append(ch)
        if render_kvg is not None:
            try: std_tr_imgs.append(to_input(render_kvg(ch))); std_tr_labels.append(ch)
            except Exception: pass
        if cand:   # 学習フォントで、大きさ・位置・傾きを変えて描き直したもの
            std_seen_imgs.append(to_input(render_font(ch, cand[r.integers(len(cand))], r))); std_seen_labels.append(ch)
        tc = [f for f, cm, _ in te_fonts if ord(ch) in cm]
        if tc:
            std_te_imgs.append(to_input(render_font(ch, tc[r.integers(len(tc))], r))); std_te_labels.append(ch)
    std_tr_imgs = np.stack(std_tr_imgs); std_te_imgs = np.stack(std_te_imgs); std_seen_imgs = np.stack(std_seen_imgs)
    print(f'普通の漢字: 学習 {len(std_tr_labels)}枚 / テスト {len(std_te_labels)}枚 ({time.time()-t0:.0f}s)')
    cv2.imwrite(f'{RESULT_DIR}/std_kanji_samples.png', np.vstack([np.hstack(list(std_tr_imgs[i:i + 8])) for i in range(0, 40, 8)]))

# ---------- [セル 6] ----------
# ===== 4. トークナイザの準備と、全デコーダで扱える文字への絞り込み =====
from transformers import AutoTokenizer, AutoConfig
TOK = {}
for name, mid, _ in CANDIDATES:
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.bos_token_id is None: tok.bos_token = tok.cls_token or tok.eos_token
    if tok.eos_token_id is None: tok.eos_token = tok.sep_token or tok.bos_token
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    TOK[mid] = tok
def char_ids(tok, ch):
    ids = tok(ch, add_special_tokens=False)['input_ids']
    return ids if ids and tok.unk_token_id not in ids else None
all_chars = sorted(set(kk_labels) | set(k49_tr_labels) | set(std_tr_labels))
usable = [c for c in all_chars if all(char_ids(t, c) is not None for t in TOK.values())]
usable_set = set(usable)
print(f'学習データの文字種 {len(all_chars)} → 全トークナイザで表現可能 {len(usable)}')

# 学習/テスト分割: Kkanjiは90/10ランダム分割、K49は公式分割
rng = np.random.default_rng(SEED)
kk_idx = np.array([i for i, l in enumerate(kk_labels) if l in usable_set]); rng.shuffle(kk_idx)
n_te = len(kk_idx) // 10
kk_te, kk_tr = kk_idx[:n_te], kk_idx[n_te:]
k49_tr = np.array([i for i, l in enumerate(k49_tr_labels) if l in usable_set])
k49_te = np.array([i for i, l in enumerate(k49_te_labels) if l in usable_set])
std_tr = [i for i, l in enumerate(std_tr_labels) if l in usable_set]
std_te = [i for i, l in enumerate(std_te_labels) if l in usable_set]
train_imgs = np.concatenate([kk_imgs[kk_tr], k49_tr_imgs[k49_tr]] + ([std_tr_imgs[std_tr]] if std_tr else []))
train_labels = [kk_labels[i] for i in kk_tr] + [k49_tr_labels[i] for i in k49_tr] + [std_tr_labels[i] for i in std_tr]
ev_kk = rng.choice(len(kk_te), min(5000, len(kk_te)), replace=False)
ev_k49 = rng.choice(len(k49_te), min(5000, len(k49_te)), replace=False)
test_sets = {
    'Kkanji(くずし字漢字)': (kk_imgs[kk_te][ev_kk], [kk_labels[kk_te[i]] for i in ev_kk]),
    'K49(くずし字ひらがな)': (k49_te_imgs[k49_te][ev_k49], [k49_te_labels[k49_te[i]] for i in ev_k49]),
}
if std_te:
    ev_std = rng.choice(len(std_te), min(5000, len(std_te)), replace=False)
    test_sets['普通の漢字(未知フォント)'] = (std_te_imgs[std_te][ev_std], [std_te_labels[std_te[i]] for i in ev_std])
std_seen = [i for i, l in enumerate(std_seen_labels) if l in usable_set]
if std_seen:
    ev_seen = rng.choice(len(std_seen), min(5000, len(std_seen)), replace=False)
    test_sets['普通の漢字(学習フォント)'] = (std_seen_imgs[std_seen][ev_seen], [std_seen_labels[std_seen[i]] for i in ev_seen])
n_kuz = len(kk_tr) + len(k49_tr)                  # train_imgs の並び: [くずし字漢字, くずし字ひらがな, 普通の漢字]
order = rng.permutation(np.concatenate([np.arange(n_kuz)] + [np.arange(n_kuz, len(train_labels))] * STD_OVERSAMPLE))   # 段階2: くずし字+普通の漢字(水増し)。全モデルで同じ順序
order_std = n_kuz + rng.permutation(len(train_labels) - n_kuz)   # 段階1: 普通の漢字のみ
print(f'くずし字 {n_kuz}枚 / 普通の漢字 {len(train_labels) - n_kuz}枚(段階2では{STD_OVERSAMPLE}倍で混ぜる → 普通の漢字の割合 {(len(order) - n_kuz) / len(order):.0%})')
print('train', len(train_labels), {k: len(v[1]) for k, v in test_sets.items()})

# ---------- [セル 7] ----------
# ===== 5. 学習・評価の共通関数 =====
import torch.nn as nn, torch.nn.functional as F
from transformers import GPT2Model
dev = 'cuda'
N_PATCH = (H_IMG // 4) * (W_IMG // 8)        # 32x128画像を 4x8 パッチに分割 → 128パッチ

# ---- DTrOCR(元実装 dtrocr/model.py と同じ構造)----
# 画像パッチ埋め込み + トークン埋め込み → 学習可能な位置埋め込み → GPT-2ブロック × N → LayerNorm → 線形層
# GPT-2ブロックと単語埋め込みは事前学習済みGPT-2の重みを1層ずつコピーする(元実装と同じ)。
class Conv1D(nn.Module):                      # Hugging Face GPT-2 の重み形式 (in, out)
    def __init__(self, nx, nf):
        super().__init__(); self.weight = nn.Parameter(torch.randn(nx, nf) * 0.02); self.bias = nn.Parameter(torch.zeros(nf))
    def forward(self, x): return x @ self.weight + self.bias
ACT = {'gelu_new': lambda x: F.gelu(x, approximate='tanh'), 'gelu_fast': lambda x: F.gelu(x, approximate='tanh'),
       'gelu_pytorch_tanh': lambda x: F.gelu(x, approximate='tanh'), 'gelu': F.gelu, 'relu': F.relu}
class Attn(nn.Module):
    def __init__(self, d, h, p):
        super().__init__(); self.h, self.p = h, p; self.c_attn = Conv1D(d, 3 * d); self.c_proj = Conv1D(d, d)
    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.c_attn(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, D))
class MLP(nn.Module):
    def __init__(self, d, inner, act):
        super().__init__(); self.c_fc = Conv1D(d, inner); self.c_proj = Conv1D(inner, d); self.act = act
    def forward(self, x): return self.c_proj(self.act(self.c_fc(x)))
class Block(nn.Module):
    def __init__(self, d, h, inner, act, eps, p=0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=eps); self.attn = Attn(d, h, p)
        self.ln_2 = nn.LayerNorm(d, eps=eps); self.mlp = MLP(d, inner, act); self.drop = nn.Dropout(p)
    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.ln_1(x), mask))
        return x + self.drop(self.mlp(self.ln_2(x)))
class DTrOCR(nn.Module):
    def __init__(self, mid):
        super().__init__()
        hf = AutoConfig.from_pretrained(mid)
        assert hf.model_type == 'gpt2', f'{mid} はGPT-2アーキテクチャではありません'
        sd = GPT2Model.from_pretrained(mid).state_dict()
        V, d = sd['wte.weight'].shape
        act = ACT.get(getattr(hf, 'activation_function', 'gelu_new'), ACT['gelu_new'])
        eps = getattr(hf, 'layer_norm_epsilon', 1e-5)
        self.patch = nn.Conv2d(3, d, kernel_size=(4, 8), stride=(4, 8))      # ViTPatchEmbeddings と同じ
        self.wte = nn.Embedding(V, d); self.wpe = nn.Embedding(N_PATCH + MAX_TEXT_TOKENS, d)
        self.drop = nn.Dropout(0.1)
        self.h = nn.ModuleList([Block(d, hf.n_head, hf.n_inner or 4 * d, act, eps) for _ in range(hf.n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=eps); self.head = nn.Linear(d, V, bias=False)
        self.wte.weight.data.copy_(sd['wte.weight'])
        self.head.weight.data.copy_(sd['wte.weight'])   # 出力層もGPT-2の単語埋め込みから開始(GPT-2本来の出力層と同じ重み)
        for i, blk in enumerate(self.h):     # 事前学習済みGPT-2の各層をコピー(形が合わなければここでエラーになる)
            pre = f'h.{i}.'
            blk.load_state_dict({k[len(pre):]: v for k, v in sd.items()
                                 if k.startswith(pre) and k[len(pre):] not in ('attn.bias', 'attn.masked_bias')}, strict=True)   # 因果マスク用バッファだけ除く(c_attn.bias は重みなので残す)
    def forward(self, pixels, input_ids, input_mask):
        B = pixels.shape[0]
        x = torch.cat([self.patch(pixels).flatten(2).transpose(1, 2), self.wte(input_ids)], 1)
        T = x.shape[1]
        x = self.drop(x + self.wpe(torch.arange(T, device=x.device)))
        key_ok = torch.cat([torch.ones(B, N_PATCH, dtype=torch.bool, device=x.device), input_mask.bool()], 1)
        mask = (torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None] & key_ok[:, None, :])[:, None]
        for blk in self.h: x = blk(x, mask)
        return self.head(self.ln_f(x))      # (B, 128+L, V)

def loss_and_acc(logits, labels, lmask):
    lg = logits[:, N_PATCH:-1, :].float(); tg = labels[:, 1:]; m = lmask[:, 1:].float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction='none').view_as(m)
    acc = ((lg.argmax(-1) == tg).float() * m).sum() / m.sum()
    return (ce * m).sum() / m.sum(), acc

def build_model(mid):
    return DTrOCR(mid).to(dev), None

class LabelCodec:
    """1文字ラベル → [bos, 文字トークン..., eos, pad...](元実装と同じ形式)"""
    def __init__(self, tok):
        self.tok, self.L = tok, MAX_TEXT_TOKENS
        self.bos, self.eos, self.pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
        self.cache = {}
        inp = [self.bos, self.eos] + [self.pad] * (self.L - 2)
        self.input_ids = torch.tensor(inp)
        self.input_mask = torch.tensor([1, 1] + [0] * (self.L - 2))
    def encode(self, ch):
        if ch not in self.cache:
            ids = char_ids(self.tok, ch) or [self.tok.unk_token_id]
            seq = ([self.bos] + ids + [self.eos])[:self.L]
            self.cache[ch] = (seq + [self.pad] * (self.L - len(seq)), [1] * len(seq) + [0] * (self.L - len(seq)))
        return self.cache[ch]
    def batch(self, chars):
        lab, msk = zip(*[self.encode(c) for c in chars])
        return torch.tensor(lab), torch.tensor(msk)
    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos: break
            out.append(i)
        return self.tok.decode(out, skip_special_tokens=True).replace(' ', '').replace('▁', '').strip()

def augment(u8, r=np.random.default_rng(SEED + 7)):
    """学習用データ拡張: 線の太さ・ぼかし・ノイズ・位置ずれ/拡大縮小・濃淡(石碑の摩耗や撮影条件のばらつきを想定)"""
    out = np.empty_like(u8)
    for i, im in enumerate(u8):
        if r.random() < 0.5:
            M = np.float32([[r.uniform(0.85, 1.1), 0, r.uniform(-8, 8)], [0, r.uniform(0.85, 1.1), r.uniform(-2, 2)]])
            im = cv2.warpAffine(im, M, (W_IMG, H_IMG))
        p = r.random()
        if p < 0.2: im = cv2.erode(im, np.ones((2, 2), np.uint8))
        elif p < 0.4: im = cv2.dilate(im, np.ones((2, 2), np.uint8))
        if r.random() < 0.3: im = cv2.GaussianBlur(im, (3, 3), r.uniform(0.3, 1.0))
        if r.random() < 0.3: im = (im.astype(np.float32) * r.uniform(0.5, 1.0)).astype(np.uint8)
        if r.random() < 0.3: im = np.clip(im.astype(np.int16) + r.normal(0, r.uniform(5, 25), im.shape), 0, 255).astype(np.uint8)
        out[i] = im
    return out

def to_pixels(u8):   # (B,32,128) uint8 → (B,3,32,128) float, ViT processorと同じ正規化
    x = torch.from_numpy(u8).to(dev, non_blocking=True).float().div_(255.).sub_(0.5).div_(0.5)
    return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()

@torch.no_grad()
def predict(model, codec, imgs, bs=256):
    model.eval(); preds = []
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = codec.input_ids.unsqueeze(0).expand(B, -1).contiguous().to(dev)
        msk = codec.input_mask.unsqueeze(0).expand(B, -1).contiguous().to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x, ids, msk)
        tok_logits = logits[:, N_PATCH:-1, :]           # 各位置が labels[1:] を予測(学習時と同じ)
        for row in tok_logits.argmax(-1).tolist():
            preds.append(codec.decode(row))
    model.train(); return preds

def evaluate(model, codec):
    res = {}
    for name, (imgs, labels) in test_sets.items():
        p = predict(model, codec, imgs)
        res[name] = float(np.mean([x == y for x, y in zip(p, labels)]))
        res[name + '_examples'] = [{'label': y, 'pred': x} for x, y in list(zip(p, labels))[:50]]
    return res

def run_stage(model, codec, bs, pool_order, n_samples, name, display):
    """pool_order の順に n_samples 枚学習する(学習率はウォームアップ+コサイン減衰)"""
    t0 = time.time(); steps = max(1, n_samples // bs)
    new = [p for n, p in model.named_parameters() if n.startswith(('patch.', 'wpe.'))]
    old = [p for n, p in model.named_parameters() if not n.startswith(('patch.', 'wpe.'))]
    opt = torch.optim.AdamW([{'params': new, 'lr': LR_NEW}, {'params': old, 'lr': LR}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    scaler = torch.amp.GradScaler('cuda'); log = []
    model.train()
    for step in range(steps):
        idx = pool_order[(np.arange(bs) + step * bs) % len(pool_order)]
        lab, lmask = codec.batch([train_labels[i] for i in idx])
        x = to_pixels(augment(train_imgs[idx]) if AUGMENT else train_imgs[idx])
        ids = codec.input_ids.unsqueeze(0).expand(bs, -1).contiguous().to(dev)
        imask = codec.input_mask.unsqueeze(0).expand(bs, -1).contiguous().to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x, ids, imask)
        loss, acc = loss_and_acc(logits, lab.to(dev), lmask.to(dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % 200 == 0 or step == steps - 1:
            log.append({'step': step, 'loss': float(loss), 'token_acc': float(acc)})
            print(f'  [{display} | {name}] step {step}/{steps} loss {loss.item():.3f} acc {acc.item():.3f} ({time.time()-t0:.0f}s)', flush=True)
    del opt
    ev = evaluate(model, codec)
    print(f'== {display} | {name}: ' + ' / '.join(f'{k} {ev[k]:.3f}' for k in test_sets))
    return {'stage': name, 'train_samples': steps * bs, 'train_time_s': round(time.time() - t0), 'eval': ev, 'log': log}

def train_one(display, mid, bs, save_weights=False):
    torch.manual_seed(SEED)
    model, _ = build_model(mid)
    codec = LabelCodec(TOK[mid])
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    stages = []
    if COMPARE_BEFORE_AFTER and len(order_std):
        stages.append(run_stage(model, codec, bs, order_std, STAGE1_SAMPLES, '学習前(普通の漢字のみ)', display))
        stages.append(run_stage(model, codec, bs, order, TRAIN_SAMPLES, '学習後(+くずし字)', display))
    else:
        stages.append(run_stage(model, codec, bs, order, TRAIN_SAMPLES, '通常学習', display))
    result = {'model': display, 'hf_id': mid, 'params_M': round(nparam, 1), 'batch_size': bs,
              'gpu': torch.cuda.get_device_name(0), 'stages': stages}
    fn = os.path.join(RESULT_DIR, display.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '') + '.json')
    json.dump(result, open(fn, 'w'), ensure_ascii=False, indent=1)
    if save_weights:   # 後で石碑への推論に再利用できるよう、ベースラインの重みだけ保存(fp16, 約220MB)
        torch.save({'state_dict': {k: v.half() for k, v in model.state_dict().items()}, 'hf_id': mid,
                    'max_text_tokens': MAX_TEXT_TOKENS}, fn.replace('.json', '.pt'))
    del model; torch.cuda.empty_cache()
    return result

# ---------- [セル 8] ----------
# ===== 6. デコーダ比較(学習・評価) =====
results = []
for disp_name, mid, bs in CANDIDATES:
    try:
        results.append(train_one(disp_name, mid, bs, save_weights=(mid == CANDIDATES[0][1])))
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f'!! {disp_name} で失敗しました(次のモデルに進みます): {e}')

# ---------- [セル 9] ----------
# ===== 7. 結果のまとめ(表と図) =====
import pandas as pd, matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'): font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
rows = []
for f in sorted(glob.glob(os.path.join(RESULT_DIR, '*.json'))):
    if os.path.basename(f).startswith('summary'): continue
    r = json.load(open(f))
    for st in r['stages']:
        ev = st['eval']
        rows.append({'モデル': r['model'], '段階': st['stage'], 'パラメータ(M)': r['params_M'],
                     '学習枚数': st['train_samples'], '学習時間(分)': round(st['train_time_s'] / 60, 1),
                     **{k: ev[k] for k in ev if not k.endswith('_examples')}})
df = pd.DataFrame(rows)
display(df.round(3))
df.to_csv(os.path.join(RESULT_DIR, 'summary.csv'), index=False)
json.dump(rows, open(os.path.join(RESULT_DIR, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
if len(df):
    tests = [k for k in test_sets]
    models = list(dict.fromkeys(df['モデル']))
    fig, axes = plt.subplots(1, len(tests), figsize=(5 * len(tests), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tests):
        piv = df.pivot_table(index='モデル', columns='段階', values=t, sort=False).reindex(models)
        piv.plot.bar(ax=ax, rot=20, legend=(ax is axes[0]))
        ax.set_title(t); ax.set_ylim(0, 1); ax.set_xlabel('')
    axes[0].set_ylabel('文字正解率')
    plt.suptitle('くずし字を学習させる前と後の比較'); plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'summary.png'), dpi=200); plt.show()
