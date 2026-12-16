# 1字モデル v4(合成石碑・刻線、合成石碑 29.6%)
# Original Kaggle notebook; exported cells.
# セルを順に並べたもの。!pip などのシェルコマンドは「pass  # !pip ...」の形でコメントにしてある(手で実行する)。
# 部品(synth.py / segment.py / realread.py / rawprep.py)を埋め込んだセルは省略。中身は dtrocr/ にある。
# 実際に動かすときは、元の .ipynb を Kaggle で開くのが確実(パスや Input の設定が入っている)。

# # 合成石碑テスト + 楷書(石碑)学習(Kaggle用)
# 
# **右側の設定で「ACCELERATOR → GPU T4 x2」「INTERNET → On」にし、「Save Version」→「Save & Run All (Commit)」で実行してください。** 約1.3時間(model_K.pt を Input に追加した場合)/約2.2時間(無い場合)。
# 
# ## 事前準備(1回だけ)
# 1. `stele_synth_inputs.zip` を Kaggle の **Datasets → New Dataset** でアップロード(名前は自由)。中身: 石碑写真60枚(クロップ+CLAHE済み)、本物の石碑から切り出した文字画像138枚、`synth.py`
# 2. このノートブックの右側 **Input → Add Input** でそのデータセットを追加
# 3. (任意)前回の `poster_experiments` の出力 `rinna-small_seed0.pt` も Input に追加すると、モデルKの学習を省略します
# 
# ## やること
# | | 内容 |
# |---|---|
# | 合成石碑 | 本物の石碑写真から石の質感を取り、既知の文字を「彫り込み/塗り入り/浮き彫り」で合成。**学習用とテスト用で、石の写真もフォントも分ける** |
# | 一致度で選別 | 本物の文字画像138枚との特徴量の近さ(k近傍距離)で採点。本物どうしの距離の90%点以内 + 文字が消えていない(輪郭の一致度)ものだけをテストに使う |
# | モデルK | くずし字のみで学習(これまでと同じ) |
# | モデルK+S | くずし字 + 合成石碑(楷書)で学習 |
# | 評価 | くずし字テスト・合成石碑テスト(選別あり/なし)の正解率、前処理(そのまま/白黒反転/自動/CLAHE/大津)の比較 |
# 
# 出力は `results/` にまとめて保存されます(最後に `results.zip`)。
# 
# ### v4(11/5)の変更 ― v3の結果: 刻線の取り出しで初めて0%を脱出(K 2.2%, K+S(刻線) 3.9%)。ただし学習と同じフォント・質感でも5.6%で、楷書を覚えきれていない
# - **合成石碑の文字を絞って枚数を増やす**: くずし字の全3,800字×20枚 → **JIS第1水準漢字(よく使う約3,000字)+かな+テスト用の文字 × 40枚**。1字あたりの学習回数が約2倍以上になる
# - **きれいな楷書(石なし)を2割混ぜる**: 楷書の字形そのものを覚える足場(黒地に白い文字)
# - **くずし字モデルKから続けて学習(ファインチューニング)**: ゼロから学習せず、くずし字を読めるKを出発点に、くずし字:合成石碑=1:1で5,000ステップ
# - **刻線の取り出しの改良**: 石目由来の小さな点・しみを消す(点画は残る程度に控えめ)
# - テストに「きれいな楷書(未知フォント・石なし)」を追加 → 字形を覚えたか / 石に対応できたかを分けて見る
# - K+S(そのまま)は作らない(v2・v3で0%のため)。**前回の model_K.pt を Input に追加してください**(無ければKから学習するので+約55分)
# 
# ### v3(11/4)の追加
# - **前処理「刻線の取り出し」**: ブラックハット/トップハット変換で、石目や明暗ムラを消し、彫った線だけを「黒地に白い線」(くずし字データと同じ見た目)にする。全モデルで、この前処理ありの合成石碑テストを追加
# - **モデル K+S(刻線)**: 刻線を取り出した合成石碑で学習するモデルを追加
# - 前回の `model_K.pt`・`model_KS.pt` を Input に追加すると、その2つは学習を省略(このとき約1.2時間)
# 
# ### v2(10/25)の修正点
# - **学習と読み取りの方式を元のDTrOCRと同じにした**: 学習は正解の文字列を入力する「教師強制」、読み取りは1トークンずつ生成。以前は入力を固定して一度に予測していたため、自信がないと空の出力(∅)に潰れていた(v1の合成石碑0%・本物138枚で空欄の主因と考えられる)
# - **文字を1トークンで表す**: 「▁」+「玉」のような2トークンをなるべく避け、その文字そのもののトークンを使う
# - **学習量を増やした**(3,000→5,000ステップ)。前回の rinna-small_seed0.pt は方式が違うので使わない
# - **学習と同じフォント・質感の合成石碑テスト**を追加(「楷書を覚えられたか」と「未知のフォント・石に対応できるか」を分けて見る)

# ---------- [セル 1] ----------
# ===== 0. 設定(必要ならここだけ変更) =====
MID = 'rinna/japanese-gpt2-small'   # デコーダ(ベースライン)
CANDIDATES = [('rinna-small', MID, 64)]
BS = 64
TRAIN_SAMPLES = 320_000      # 1モデルが学習で見るサンプル数(=5,000ステップ×64)。K と K+S で同じ
LR = 1e-4; LR_NEW = 1e-3; AUGMENT = True; WARMUP = 300
MAX_TEXT_TOKENS = 16
SEED = 0
RESULT_DIR = '/kaggle/working/results'

SYN_TRAIN_PER_CHAR = 40      # 合成石碑(学習用)を1文字あたり何枚作るか(v4: 20→40)
SYN_VOCAB = 'jis1'           # v4: 合成石碑で学習する文字 'jis1'=JIS第1水準漢字+かな+テスト用の文字 / 'all'=くずし字と同じ全文字
CLEAN_FRAC = 0.2             # v4: 学習用の合成のうち「石なしのきれいな楷書」にする割合
STROKE_CLEAN = True          # v4: 刻線の取り出しで小さな点・しみを消す
FT_FROM_K = True             # v4: K+S(刻線) をモデルKから続けて学習する(ファインチューニング)
LR_FT, LR_NEW_FT = 5e-5, 3e-4   # ファインチューニング時の学習率(GPT-2部分 / 画像パッチ部分)
TRAIN_RAW_MODEL = False      # v4: 前処理なしの合成で学習する K+S は作らない(v2・v3で0%)
SYN_MIX = 0.5                # K+S(刻線)の学習で、合成石碑が占める割合(v4: 0.4→0.5)
TRAIN_STROKE_MODEL = True    # v3: 刻線を取り出した合成石碑(黒地に白い線)で学習するモデル K+S(刻線) も作る
# v3: 前回の出力 model_K.pt / model_KS.pt を Input に追加すれば、その2つは学習を省略して読み込む(約1.7時間の節約)
TEST_PER_CHAR = 4            # 合成石碑(テスト用)を1文字あたり何枚作るか
TEST_PHOTO_FRAC = 0.3        # 石の写真のうちテスト専用にする割合(学習用の質感とは重ならない)
REAL_PCT = 90                # 一致度のしきい値: 本物どうしの距離の何%点までを「本物らしい」とするか
LEG_MIN = 0.40               # 文字が読める度合い(輪郭の一致度)の下限。これ未満は摩耗しすぎとしてテストから外す
TEST_FONT_KEYS = ('GenEiKoburiMin', 'ZenMaruGothic', 'ipam', 'honokamin')   # テスト専用フォント系統(これまでと同じ)
# 石碑によく出る文字(数字・年号・月日・供養塔/記念碑の語・地名など)。テストに使う
TEST_CHARS = ('一二三四五六七八九十百千万廿元年月日吉建立記念碑之供養塔南無阿弥陀仏観世音菩薩地蔵庚申馬頭道祖神'
              '大正明治昭和平成令寛政文化天保弘嘉永安延久応享禄宝暦長慶安'
              '社宮寺院山川村町郡県会津若松福島猪苗代磐梯野原田中上下東西北口橋路石水木林森花月光'
              '先生徳頌顕彰功績碑文記書撰題建設委員会有志一同謹奉納寄進施主為者人氏氏翁居士信女童子霊位'
              '国家民学校開拓戊辰戦死殉難士忠義孝節')


# ===== [セル 2] 部品の埋め込み(省略: modules/ を参照) =====

# ---------- [セル 3] ----------
# ===== 1. 環境準備 =====
import os, sys, subprocess
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout or 'GPUが見つかりません。右側の設定で ACCELERATOR を GPU T4 x2 にしてください。')
import urllib.request
try: urllib.request.urlopen('https://huggingface.co', timeout=10); print('インターネット接続: OK')
except Exception: raise RuntimeError('インターネットに接続できません。右側の設定で INTERNET を On にしてください(電話番号認証が必要)。')
# 実行環境に入っているtransformersをそのまま使い、DTrOCRのモデル本体はこのノートブック内で定義します
# (元実装と同じ構造・同じ重みの読み込み方)。
pass  # !pip -q install sentencepiece protobuf fonttools scikit-learn
pass  # !apt-get -qq install -y fonts-noto-cjk fonts-ipafont-gothic > /dev/null 2>&1
import transformers; print('transformers', transformers.__version__, '/ torch', __import__('torch').__version__, '/ python', sys.version.split()[0])
os.makedirs(RESULT_DIR, exist_ok=True)
# 合成石碑の入力データ(石碑写真・本物の文字画像・synth.py)を探す
import glob, shutil, zipfile
hits = glob.glob('/kaggle/input/**/synth.py', recursive=True)
if not hits:   # zipのままアップロードされた場合は展開する
    for z in glob.glob('/kaggle/input/**/*.zip', recursive=True):
        zipfile.ZipFile(z).extractall('/kaggle/working/stele_inputs')
    hits = glob.glob('/kaggle/working/stele_inputs/**/synth.py', recursive=True)
assert hits, '石碑の入力データが見つかりません。右側の Input に stele_synth_inputs のデータセットを追加してください'
INPUT = os.path.dirname(hits[0])
# synth.py はノートブックに埋め込んだ最新版を使う(データセット側の古い版は使わない)
open('/kaggle/working/synth.py', 'w', encoding='utf-8').write(SYNTH_SRC); sys.path.insert(0, '/kaggle/working')
import importlib; importlib.invalidate_caches(); sys.modules.pop('synth', None)
STELE_PHOTOS = sorted(glob.glob(f'{INPUT}/**/batch_output/final/*.jpg', recursive=True) or glob.glob(f'{INPUT}/**/*_clahe.jpg', recursive=True))
REAL_CHARS = sorted(glob.glob(f'{INPUT}/**/real/*.png', recursive=True))
print('石碑写真', len(STELE_PHOTOS), '枚 / 本物の文字画像', len(REAL_CHARS), '枚')
assert len(STELE_PHOTOS) >= 10 and len(REAL_CHARS) >= 20
# フォント(元リポジトリの text_renderer 用41種)
if not os.path.exists('/tmp/dtrocr_repo'):
    pass  # !git clone -q --depth 1 https://github.com/s1310036/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture.git /tmp/dtrocr_repo


# ---------- [セル 4] ----------
# ===== 2. データのダウンロード(CODH公開データ、CC BY-SA 4.0) =====
# サーバーが不安定で途中で切れることがあるため、ファイルごとに中身を確認し、壊れていれば最大3回まで取り直す。
# Kaggle の Input にくずし字データ(Google Driveの K49 フォルダ・kkanji2.tar をアップロードしたもの)があれば、それを優先して使う。
import glob, shutil, tarfile, time, urllib.request, socket
socket.setdefaulttimeout(120)   # 応答がないときに何時間も待たないように
import numpy as np
KDIR = '/tmp/kdata'; os.makedirs(KDIR, exist_ok=True)
BASES = ['https://codh.rois.ac.jp/kmnist/dataset', 'http://codh.rois.ac.jp/kmnist/dataset']

def _ok(path):
    try:
        if path.endswith('.npz'): np.load(path)['arr_0'].shape; return True
        if path.endswith('.csv'): return os.path.getsize(path) > 100
        if path.endswith('.tar'): return tarfile.is_tarfile(path)
    except Exception: return False
    return False

def from_input(name):
    hits = [h for h in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if _ok(h)]
    return hits[0] if hits else None

def fetch(sub, name):
    dst = os.path.join(KDIR, name)
    if os.path.exists(dst) and _ok(dst): return dst
    src = from_input(name)                       # Input に追加したデータセット(Driveからアップロードしたもの)を優先
    if src: print('Input から使います:', src); shutil.copy(src, dst); return dst
    for attempt in range(3):
        for base in BASES:
            try:
                if os.path.exists(dst): os.remove(dst)
                urllib.request.urlretrieve(f'{base}/{sub}/{name}', dst)
                if _ok(dst): print('OK', name); return dst
                print('壊れたファイル、取り直します:', name)
            except Exception as e:
                print(f'失敗({attempt + 1}回目) {name}: {e}')
        time.sleep(15)
    raise RuntimeError(f'{name} をダウンロードできませんでした。少し時間をおいて再実行するか、Kaggle の Input に「kuzushiji」のデータセットを追加してください')

def find_kk_root(base):
    # 「U+XXXX」という名前のフォルダ(1文字=1フォルダ)をたくさん持つフォルダを探す。入れ子になっていても見つける
    for root, dirs, files in os.walk(base, followlinks=True):
        if sum(d.startswith('U+') for d in dirs) >= 1000: return root
    return None

kk_ok = lambda: len(glob.glob(f'{KDIR}/kkanji2/*/*.png')) > 100_000
if not kk_ok():
    if os.path.islink(f'{KDIR}/kkanji2'): os.unlink(f'{KDIR}/kkanji2')
    elif os.path.isdir(f'{KDIR}/kkanji2'): shutil.rmtree(f'{KDIR}/kkanji2')
    root = find_kk_root('/kaggle/input')                       # 1) Input に展開済みのフォルダがあれば、コピーせずそのまま使う
    if root is None:
        tar_in = from_input('kkanji2.tar') or from_input('kkanji.tar')
        t = tar_in or fetch('kkanji', 'kkanji.tar')            # 2) Input の tar → 3) CODH からダウンロード
        print('展開します:', t); t0_ = time.time()
        tarfile.open(t).extractall(f'{KDIR}/kk_extract'); print(f'  展開 {time.time() - t0_:.0f}s')
        if not tar_in: os.remove(t)
        root = find_kk_root(f'{KDIR}/kk_extract')
    assert root, 'くずし字漢字(U+XXXX のフォルダ)が見つかりません。Input のデータセットの中身を確認してください'
    print('くずし字漢字のフォルダ:', root)
    os.symlink(root, f'{KDIR}/kkanji2')
n_kk = len(glob.glob(f'{KDIR}/kkanji2/*/*.png'))
print('Kuzushiji-Kanji 画像', n_kk, '枚 /', sorted(os.listdir(KDIR)))
assert n_kk > 100_000, 'くずし字漢字の画像が足りません(展開に失敗した可能性)'
for f in ['k49-train-imgs.npz', 'k49-train-labels.npz', 'k49-test-imgs.npz', 'k49-test-labels.npz', 'k49_classmap.csv']:
    fetch('k49', f)
os.chdir('/kaggle/working')


# ---------- [セル 5] ----------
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

# ---------- [セル 6] ----------
# ===== 4. トークナイザの準備と、学習/テストの分割(くずし字) =====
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
rng = np.random.default_rng(SEED)
kk_ok = [i for i, l in enumerate(kk_labels) if char_ids(TOK[MID], l) is not None]
kk_idx = np.array(kk_ok); rng.shuffle(kk_idx)
n_te = len(kk_idx) // 10
kk_te, kk_tr = kk_idx[:n_te], kk_idx[n_te:]   # Kkanjiは90/10ランダム分割(これまでと同じ)
k49_tr = np.array([i for i, l in enumerate(k49_tr_labels) if char_ids(TOK[MID], l) is not None])
k49_te = np.array([i for i, l in enumerate(k49_te_labels) if char_ids(TOK[MID], l) is not None])
ev_kk = rng.choice(len(kk_te), min(5000, len(kk_te)), replace=False)
ev_k49 = rng.choice(len(k49_te), min(5000, len(k49_te)), replace=False)
test_sets = {
    'Kkanji(くずし字漢字)': (kk_imgs[kk_te][ev_kk], [kk_labels[kk_te[i]] for i in ev_kk]),
    'K49(くずし字ひらがな)': (k49_te_imgs[k49_te][ev_k49], [k49_te_labels[k49_te[i]] for i in ev_k49]),
}
kuz_imgs = np.concatenate([kk_imgs[kk_tr], k49_tr_imgs[k49_tr]])
kuz_labels = [kk_labels[i] for i in kk_tr] + [k49_tr_labels[i] for i in k49_tr]
print('くずし字 学習', len(kuz_labels), '/ テスト', {k: len(v[1]) for k, v in test_sets.items()})


# ---------- [セル 7] ----------
# ===== 5. 合成石碑を作る(学習用・テスト用) =====
from synth import *
from fontTools.ttLib import TTFont
import multiprocessing as mp
Pool = mp.get_context('fork').Pool   # 関数をそのまま子プロセスに渡す(Linux)
fonts = []
for f in sorted(glob.glob('/tmp/dtrocr_repo/text_renderer/workspace/font/*')):
    try: cm = set(TTFont(f, fontNumber=0).getBestCmap())
    except Exception as e: print('skip font', os.path.basename(f), e); continue
    fonts.append((f, cm, any(k in os.path.basename(f) for k in TEST_FONT_KEYS)))
tr_fonts = [x for x in fonts if not x[2]]; te_fonts = [x for x in fonts if x[2]]
print(f'フォント 学習用{len(tr_fonts)}種 / テスト用{len(te_fonts)}種')

# 石の写真を「学習用の質感」と「テスト用の質感」に分ける(同じ写真の質感が両方に入らないように)
perm = np.random.default_rng(SEED + 11).permutation(len(STELE_PHOTOS))
n_tp = max(3, int(len(STELE_PHOTOS) * TEST_PHOTO_FRAC))
photos_te = [STELE_PHOTOS[i] for i in perm[:n_tp]]; photos_tr = [STELE_PHOTOS[i] for i in perm[n_tp:]]
SRC_TR = group_by_source(*build_texture_bank(photos_tr, seed=SEED))
SRC_TE = group_by_source(*build_texture_bank(photos_te, seed=SEED + 1))
print(f'石の質感: 学習用 写真{len(SRC_TR)}枚分 / テスト用 写真{len(SRC_TE)}枚分')
json.dump({'test_photos': [os.path.basename(p) for p in photos_te], 'train_photos': [os.path.basename(p) for p in photos_tr]},
          open(f'{RESULT_DIR}/photo_split.json', 'w'), indent=1)

kanji_pool = [c for c in sorted(set(kk_labels)) if 0x4E00 <= ord(c) <= 0x9FFF]
def _gen(job):
    """job = (文字, 枚数, 'train'/'test', 乱数シード) → [(灰色96x96, 文字, 刻み方, 元写真, 読める度合い)]"""
    ch, n, split, sd = job
    r = np.random.default_rng(sd)
    trn = split in ('train', 'seen')          # 'seen' = 学習と同じフォント・質感で描き直したテスト / 'clean' = 未知フォントのきれいな楷書
    fl = [f for f, cm, _ in (tr_fonts if trn else te_fonts) if ord(ch) in cm]
    if not fl: return []
    out = []
    for _ in range(n):
        nb = [kanji_pool[r.integers(len(kanji_pool))] if r.random() < 0.6 else None for _ in range(2)]
        if split == 'clean' or (split == 'train' and r.random() < CLEAN_FRAC):   # 石なしのきれいな楷書(黒地に白)
            mk = char_mask(ch, fl[r.integers(len(fl))], 96, r, neighbors=nb if split == 'train' else ())
            if mk is None: continue
            g = cv2.GaussianBlur((mk * 255).astype(np.uint8), (0, 0), r.uniform(0.3, 0.9))
            out.append((g, ch, 'clean', '-', None, None)); continue
        im, st, s_, mk = make_synthetic(ch, fl[r.integers(len(fl))], SRC_TR if trn else SRC_TE, r, neighbors=nb)
        if im is None: continue
        out.append((cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), ch, str(st), s_, legibility(im, mk) if split != 'train' else None, im if split != 'train' else None))
    return out

t0 = time.time()
def is_jis1(c):   # JIS第1水準漢字(よく使う約3,000字)
    try: b = c.encode('euc_jp'); return len(b) == 2 and 0xB0 <= b[0] <= 0xCF
    except Exception: return False
KANA = [chr(i) for i in range(0x3041, 0x3094)] + [chr(i) for i in range(0x30A1, 0x30F7)]
if SYN_VOCAB == 'jis1':
    syn_chars = sorted({c for c in set(kk_labels) | set(k49_tr_labels) if is_jis1(c)} | set(KANA) | set(TEST_CHARS))
else:
    syn_chars = sorted(set(kk_labels) | set(k49_tr_labels))            # くずし字と同じ文字種(楷書版)
syn_chars = [c for c in syn_chars if char_ids(TOK[MID], c) is not None]
jobs = [(c, SYN_TRAIN_PER_CHAR, 'train', SEED * 100000 + i) for i, c in enumerate(syn_chars)]
with Pool(os.cpu_count()) as pool: res = pool.map(_gen, jobs, chunksize=32)
syn_tr = [x for r_ in res for x in r_]
syn_tr_labels = [x[1] for x in syn_tr]
syn_tr_imgs = np.stack([to_input(x[0]) for x in syn_tr]) if TRAIN_RAW_MODEL else np.zeros((0, H_IMG, W_IMG), np.uint8)
syn_tr_imgs_st = np.stack([to_input(stroke_map(x[0], clean=STROKE_CLEAN)) for x in syn_tr]) if TRAIN_STROKE_MODEL else None   # 刻線を取り出した版
print('学習用の内訳:', dict(Counter(x[2] for x in syn_tr)))
print(f'合成石碑(学習用) {len(syn_tr)}枚 / {len(set(syn_tr_labels))}字 ({time.time()-t0:.0f}s)')

test_chars = [c for c in dict.fromkeys(TEST_CHARS) if char_ids(TOK[MID], c) is not None]
jobs = [(c, TEST_PER_CHAR, 'test', 7_000_000 + i) for i, c in enumerate(test_chars)]
with Pool(os.cpu_count()) as pool: res = pool.map(_gen, jobs, chunksize=8)
syn_te = [x for r_ in res for x in r_]
print(f'合成石碑(テスト用・選別前) {len(syn_te)}枚 / {len(set(x[1] for x in syn_te))}字')
jobs = [(c, 2, 'seen', 8_000_000 + i) for i, c in enumerate(test_chars)]
with Pool(os.cpu_count()) as pool: res = pool.map(_gen, jobs, chunksize=8)
syn_seen = [x for r_ in res for x in r_]
syn_seen_gray = [x[0] for x in syn_seen]; syn_seen_labels = [x[1] for x in syn_seen]
print(f'合成石碑(学習と同じフォント・質感で描き直し) {len(syn_seen)}枚')
jobs = [(c, 2, 'clean', 9_000_000 + i) for i, c in enumerate(test_chars)]
with Pool(os.cpu_count()) as pool: res = pool.map(_gen, jobs, chunksize=8)
clean_te = [x for r_ in res for x in r_]
clean_te_gray = [x[0] for x in clean_te]; clean_te_labels = [x[1] for x in clean_te]
print(f'きれいな楷書(未知フォント・石なし) {len(clean_te)}枚')

# 一致度(本物らしさ)と読める度合いで選別
real_bgr = [cv2.imread(f) for f in REAL_CHARS]
scorer = RealismScorer(real_bgr)
dist = -scorer.score([x[5] for x in syn_te]); leg = np.array([x[4] for x in syn_te])
thr = float(np.percentile(scorer.real_ref, REAL_PCT))
sel = (dist <= thr) & (leg >= LEG_MIN)
print(f'本物どうしの距離 中央値 {np.median(scorer.real_ref):.2f} / {REAL_PCT}%点 {thr:.2f}  |  合成→本物 中央値 {np.median(dist):.2f}')
print(f'選別: 本物らしい {int((dist <= thr).sum())} / 読める {int((leg >= LEG_MIN).sum())} / 両方 → {int(sel.sum())} / {len(sel)} 枚')
syn_te_gray = [x[0] for x in syn_te]; syn_te_labels = [x[1] for x in syn_te]; syn_te_style = [x[2] for x in syn_te]
stats_syn = {'n_train': len(syn_tr), 'n_test_all': len(syn_te), 'n_test_seen_domain': len(syn_seen), 'n_test_selected': int(sel.sum()), 'threshold_dist': thr,
             'real_pct': REAL_PCT, 'leg_min': LEG_MIN, 'median_dist_real_real': float(np.median(scorer.real_ref)),
             'median_dist_syn_real': float(np.median(dist)), 'n_real_reference': len(real_bgr),
             'n_selected_by_style': dict(Counter(np.array(syn_te_style)[sel].tolist())), 'n_all_by_style': dict(Counter(syn_te_style))}
json.dump(stats_syn, open(f'{RESULT_DIR}/synthetic_stats.json', 'w'), ensure_ascii=False, indent=1)

# 見本: 本物 / 選ばれた合成 / 外れた合成
def tile(lst, ncol=12, size=80):
    lst = [cv2.resize(x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (size, size)) for x in lst]
    while len(lst) % ncol: lst.append(np.full((size, size), 255, np.uint8))
    return np.vstack([np.hstack(lst[i:i + ncol]) for i in range(0, len(lst), ncol)])
order_d = np.argsort(dist)
sep = np.full((10, 80 * 12), 255, np.uint8)
cv2.imwrite(f'{RESULT_DIR}/synthetic_samples.png', np.vstack([
    tile([trim_flat_border(x) for x in real_bgr[::max(1, len(real_bgr) // 24)][:24]]), sep,
    tile([syn_te_gray[i] for i in np.where(sel)[0][::max(1, int(sel.sum()) // 24)][:24]]), sep,
    tile([syn_te_gray[i] for i in np.where(~sel)[0][::max(1, int((~sel).sum()) // 24)][:24]])]))
print('上2段: 本物 / 中2段: 選ばれた合成 / 下2段: 外れた合成 → results/synthetic_samples.png')
from IPython.display import Image as _Im, display as _disp; _disp(_Im(f'{RESULT_DIR}/synthetic_samples.png'))


# ---------- [セル 8] ----------
# ===== 6. モデルと学習・評価の共通関数(poster_experiments と同じ) =====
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

def run_stage(model, codec, bs, pool_order, n_samples, name, display, seed=0):
    """pool_order の順に n_samples 枚学習する(学習率はウォームアップ+コサイン減衰)"""
    t0 = time.time(); steps = max(1, n_samples // bs)
    if seed: pool_order = np.random.default_rng(1000 + seed).permutation(pool_order)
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


@torch.no_grad()
def predict_conf(model, codec, imgs, bs=256):
    """predict と同じ読み取り + 確信度(選んだトークンの平均対数確率)"""
    model.eval(); preds, confs = [], []
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = codec.input_ids.unsqueeze(0).expand(B, -1).contiguous().to(dev)
        msk = codec.input_mask.unsqueeze(0).expand(B, -1).contiguous().to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x, ids, msk)
        lp = torch.log_softmax(logits[:, N_PATCH:-1, :].float(), -1)
        best = lp.max(-1)
        for row, val in zip(best.indices.tolist(), best.values.tolist()):
            n = (row.index(codec.eos) + 1) if codec.eos in row else len(row)
            preds.append(codec.decode(row)); confs.append(float(np.mean(val[:n])))
    model.train(); return preds, np.array(confs)

CL = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2))
def prep_gray(g, mode):
    if mode == 'stroke': return stroke_map(g, clean=STROKE_CLEAN)     # 刻線の取り出し(黒地に白い線。向きの判定も込み)
    if mode == 'clahe': return CL.apply(g)
    if mode == 'otsu': return cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return g
def read_stele(model, codec, grays, mode='none', polarity='auto'):
    """石碑の文字画像(灰色)を読む。polarity: 'asis'=そのまま / 'invert'=白黒反転 / 'auto'=確信度が高い方"""
    a = np.stack([to_input(prep_gray(g, mode)) for g in grays])
    if polarity == 'asis': return predict_conf(model, codec, a)[0]
    if polarity == 'invert': return predict_conf(model, codec, 255 - a)[0]
    p1, c1 = predict_conf(model, codec, a); p2, c2 = predict_conf(model, codec, 255 - a)
    return [x if cx >= cy else y for x, y, cx, cy in zip(p1, p2, c1, c2)]

# ===== v2の修正: 元のDTrOCRと同じ「教師強制で学習 → 1トークンずつ生成」 =====
# v1は学習・読み取りとも文字列の入力を [bos, eos, pad…] に固定し、全トークンを一度に予測していた。
# その方式では「▁」+「玉」のような2トークンの文字で、自信がないと「▁」→eos(=空の出力 ∅)に潰れやすい。
class LabelCodec:
    """1文字ラベル → [bos, 文字トークン, eos, pad...]。文字そのものが1トークンならそれを使う"""
    def __init__(self, tok):
        self.tok, self.L = tok, MAX_TEXT_TOKENS
        self.bos, self.eos, self.pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
        self.cache = {}
    def ids_of(self, ch):
        unk = self.tok.unk_token_id
        for piece in (ch, '▁' + ch):
            tid = self.tok.convert_tokens_to_ids(piece)
            if isinstance(tid, int) and tid != unk and self.tok.convert_ids_to_tokens(tid) == piece:
                return [tid]
        return char_ids(self.tok, ch) or [unk]
    def encode(self, ch):
        if ch not in self.cache:
            seq = ([self.bos] + self.ids_of(ch) + [self.eos])[:self.L]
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

@torch.no_grad()
def generate(model, codec, imgs, bs=256, steps=6):
    """1トークンずつ生成(貪欲法)。戻り値: (読み取り文字列, 確信度=選んだトークンの平均対数確率)"""
    model.eval(); preds, confs = [], []
    steps = min(steps, codec.L - 1)
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = torch.full((B, codec.L), codec.pad, dtype=torch.long, device=dev); ids[:, 0] = codec.bos
        msk = torch.zeros((B, codec.L), dtype=torch.long, device=dev); msk[:, 0] = 1
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        lp_sum = torch.zeros(B, device=dev); n_tok = torch.zeros(B, device=dev)
        for t in range(steps):
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(x, ids, msk)
            lp = torch.log_softmax(logits[:, N_PATCH + t, :].float(), -1)
            v, nxt = lp.max(-1)
            lp_sum += torch.where(done, torch.zeros_like(v), v); n_tok += (~done).float()
            nxt = torch.where(done, torch.full_like(nxt, codec.eos), nxt)
            ids[:, t + 1] = nxt; msk[:, t + 1] = 1
            done |= nxt == codec.eos
            if bool(done.all()): break
        preds += [codec.decode(row) for row in ids[:, 1:].tolist()]
        confs += (lp_sum / n_tok.clamp(min=1)).tolist()
    model.train(); return preds, np.array(confs)
def predict(model, codec, imgs, bs=256): return generate(model, codec, imgs, bs)[0]
def predict_conf(model, codec, imgs, bs=256): return generate(model, codec, imgs, bs)

def run_stage(model, codec, bs, pool_order, n_samples, name, display, seed=0):
    """pool_order の順に n_samples 枚学習(教師強制)。学習率はウォームアップ+コサイン減衰"""
    t0 = time.time(); steps = max(1, n_samples // bs)
    if seed: pool_order = np.random.default_rng(1000 + seed).permutation(pool_order)
    new = [p for n, p in model.named_parameters() if n.startswith(('patch.', 'wpe.'))]
    old = [p for n, p in model.named_parameters() if not n.startswith(('patch.', 'wpe.'))]
    opt = torch.optim.AdamW([{'params': new, 'lr': LR_NEW}, {'params': old, 'lr': LR}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    scaler = torch.amp.GradScaler('cuda'); log = []
    model.train()
    for step in range(steps):
        idx = pool_order[(np.arange(bs) + step * bs) % len(pool_order)]
        lab, lmask = codec.batch([train_labels[i] for i in idx])
        lab, lmask = lab.to(dev), lmask.to(dev)
        x = to_pixels(augment(train_imgs[idx]) if AUGMENT else train_imgs[idx])
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x, lab, lmask)          # 正解の文字列を入力(教師強制)。因果マスクで先のトークンは見えない
        loss, acc = loss_and_acc(logits, lab, lmask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % 250 == 0 or step == steps - 1:
            log.append({'step': step, 'loss': float(loss), 'token_acc': float(acc)})
            print(f'  [{display} | {name}] step {step}/{steps} loss {loss.item():.3f} acc {acc.item():.3f} ({time.time()-t0:.0f}s)', flush=True)
    del opt
    ev = evaluate(model, codec)
    print(f'== {display} | {name}: ' + ' / '.join(f'{k} {ev[k]:.3f}' for k in test_sets))
    return {'stage': name, 'train_samples': steps * bs, 'train_time_s': round(time.time() - t0), 'eval': ev, 'log': log}


# ---------- [セル 9] ----------
# ===== 7. 学習: モデルK(くずし字のみ)とモデルK+S(くずし字+合成石碑) =====
train_imgs = np.concatenate([kuz_imgs, syn_tr_imgs] + ([syn_tr_imgs_st] if TRAIN_STROKE_MODEL else []))
train_labels = kuz_labels + (syn_tr_labels if TRAIN_RAW_MODEL else []) + (syn_tr_labels if TRAIN_STROKE_MODEL else [])
n_kuz = len(kuz_labels)
r7 = np.random.default_rng(SEED)
order_K = r7.permutation(n_kuz)
n_syn_draw = int(n_kuz * SYN_MIX / (1 - SYN_MIX))            # 合成石碑が全体の SYN_MIX を占めるよう水増し
order_KS = r7.permutation(np.concatenate([np.arange(n_kuz), n_kuz + r7.choice(len(syn_tr_labels), n_syn_draw, replace=True)]))
n_syn = len(syn_tr_imgs)      # train_imgs の並び: [くずし字, 合成石碑(そのまま, v4では0枚), 合成石碑(刻線)]
n_st = len(syn_tr_labels)
order_KSt = r7.permutation(np.concatenate([np.arange(n_kuz), n_kuz + n_syn + r7.choice(n_st, n_syn_draw, replace=True)]))
codec = LabelCodec(TOK[MID]); models = {}; train_logs = {}
uniq = sorted(set(train_labels)); n1 = sum(len(codec.ids_of(c)) == 1 for c in uniq)
print(f'1トークンで表せる文字: {n1} / {len(uniq)}')
for c in ['玉', '記', '一', 'あ', '碑']:
    print(' ', c, codec.ids_of(c), '→', codec.decode(codec.ids_of(c)))
assert all(codec.decode(codec.ids_of(c)) == c for c in uniq[:200] if len(codec.ids_of(c)) == 1), '文字の符号化/復号が一致しません'
def fresh(): torch.manual_seed(SEED); return build_model(MID)[0]
def save(model, name):
    torch.save({'state_dict': {k: v.half() for k, v in model.state_dict().items()}, 'hf_id': MID, 'max_text_tokens': MAX_TEXT_TOKENS},
               f'{RESULT_DIR}/{name}.pt')
def load_or_train(key, fname, order, desc):
    prev = glob.glob(f'/kaggle/input/**/{fname}.pt', recursive=True)
    m = fresh()
    if prev:
        print(f'{key}: 前回の重みを読み込みます', prev[0])
        ck = torch.load(prev[0], map_location='cpu'); m.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()})
    else:
        train_logs[key] = run_stage(m, codec, BS, order, TRAIN_SAMPLES, desc, key); save(m, fname)
    models[key] = m
load_or_train('K', 'model_K', order_K, 'くずし字のみ')
if TRAIN_RAW_MODEL:
    load_or_train('K+S', 'model_KS', order_KS, 'くずし字+合成石碑')
if TRAIN_STROKE_MODEL:
    if FT_FROM_K:   # モデルKの重みから続けて学習(ファインチューニング)
        m = fresh(); m.load_state_dict(models['K'].state_dict())
        _lr = (LR, LR_NEW); LR, LR_NEW = LR_FT, LR_NEW_FT
        train_logs['K+S(刻線)'] = run_stage(m, codec, BS, order_KSt, TRAIN_SAMPLES, 'Kから続けて: くずし字+合成石碑(刻線)', 'K+S(刻線)')
        LR, LR_NEW = _lr; save(m, 'model_KSt_v4'); models['K+S(刻線)'] = m
    else:
        load_or_train('K+S(刻線)', 'model_KSt_v4', order_KSt, 'くずし字+合成石碑(刻線)')
json.dump(train_logs, open(f'{RESULT_DIR}/train_logs.json', 'w'), ensure_ascii=False, indent=1)


# ---------- [セル 10] ----------
# ===== 8. 評価: くずし字テスト + 合成石碑テスト(前処理 × 白黒の向き) =====
import pandas as pd, matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
rows, preds_store = [], {}
lab = np.array(syn_te_labels); sty = np.array(syn_te_style)
for mname, model in models.items():
    for mode in ['none', 'stroke']:
        p = read_stele(model, codec, clean_te_gray, mode, 'asis')
        rows.append({'model': mname, 'test': 'きれいな楷書(未知フォント・石なし)', 'preprocess': mode, 'polarity': 'asis', 'subset': 'all',
                     'n': len(p), 'accuracy': float(np.mean([a == b for a, b in zip(p, clean_te_labels)]))})
    for mode, pol in [('none', 'auto'), ('stroke', 'asis')]:
        p = read_stele(model, codec, syn_seen_gray, mode, pol)
        rows.append({'model': mname, 'test': '合成石碑(学習と同じフォント・質感)', 'preprocess': mode, 'polarity': pol, 'subset': 'all',
                     'n': len(p), 'accuracy': float(np.mean([a == b for a, b in zip(p, syn_seen_labels)]))})
    for k, (imgs, labels) in test_sets.items():
        p = predict(model, codec, imgs)
        rows.append({'model': mname, 'test': k, 'preprocess': '-', 'polarity': '-', 'subset': 'all', 'n': len(labels),
                     'accuracy': float(np.mean([a == b for a, b in zip(p, labels)]))})
    for mode in ['none', 'clahe', 'otsu', 'stroke']:
        for pol in (['asis', 'invert', 'auto'] if mode == 'none' else ['asis'] if mode == 'stroke' else ['auto']):
            p = np.array(read_stele(model, codec, syn_te_gray, mode, pol), dtype=object)
            ok = np.array([a == b for a, b in zip(p, lab)])
            preds_store[(mname, mode, pol)] = p
            for subset, msk in [('selected', sel), ('all', np.ones_like(sel)), ('rejected', ~sel)]:
                rows.append({'model': mname, 'test': '合成石碑', 'preprocess': mode, 'polarity': pol, 'subset': subset,
                             'n': int(msk.sum()), 'accuracy': float(ok[msk].mean()) if msk.any() else float('nan')})
            if (mode, pol) in [('none', 'auto'), ('stroke', 'asis')]:
                for s_ in sorted(set(sty)):
                    msk = sel & (sty == s_)
                    rows.append({'model': mname, 'test': f'合成石碑[{s_}]', 'preprocess': mode, 'polarity': pol, 'subset': 'selected',
                                 'n': int(msk.sum()), 'accuracy': float(ok[msk].mean()) if msk.any() else float('nan')})
df = pd.DataFrame(rows); df.to_csv(f'{RESULT_DIR}/results.csv', index=False)
pd.set_option('display.width', 200)
display(df[df.test.str.startswith('K')].pivot(index='test', columns='model', values='accuracy').round(3))
display(df[(df.test == '合成石碑') & (df.subset == 'selected')].pivot_table(index=['preprocess', 'polarity'], columns='model', values='accuracy').round(3))
display(df[(df.test == '合成石碑') & (df.preprocess == 'none') & (df.polarity == 'auto')].pivot(index='subset', columns='model', values='accuracy').round(3))
display(df[df.test.str.startswith('合成石碑[') | df.test.isin(['合成石碑(学習と同じフォント・質感)', 'きれいな楷書(未知フォント・石なし)'])].pivot_table(index=['test', 'preprocess'], columns='model', values='accuracy').round(3))

# 図: モデル × テスト
fig, ax = plt.subplots(figsize=(9, 3.6))
names = [('Kkanji(くずし字漢字)', 'Kuzushiji kanji'), ('K49(くずし字ひらがな)', 'Kuzushiji hiragana'),
         ('きれいな楷書(未知フォント・石なし)|none|asis', 'Regular script\n(clean, unseen fonts)'),
         ('合成石碑|none|auto', 'Synthetic steles\n(no stroke extraction)'), ('合成石碑|stroke|asis', 'Synthetic steles\n(stroke extraction)')]
def acc_of(mn, t):
    t, *pp = t.split('|'); d = df[(df.model == mn) & (df.test == t)]
    if pp: d = d[(d.subset == ('all' if t.startswith('きれい') else 'selected')) & (d.preprocess == pp[0]) & (d.polarity == pp[1])]
    return float(d.accuracy.values[0]) * 100
mlist = [(k, c) for k, c in [('K', '#8a8984'), ('K+S', '#2a78d6'), ('K+S(刻線)', '#1baf7a')] if k in models]
wbar = 0.8 / len(mlist)
LBL = {'K': 'Kuzushiji only', 'K+S': 'Kuzushiji + synthetic', 'K+S(刻線)': 'Kuzushiji + synthetic (stroke)'}
for j, (mn, col) in enumerate(mlist):
    v = [acc_of(mn, t) for t, _ in names]; xs = np.arange(len(names)) + (j - (len(mlist) - 1) / 2) * wbar
    ax.bar(xs, v, wbar * 0.95, color=col, label=LBL[mn], zorder=2)
    for xx, vv in zip(xs, v): ax.text(xx, vv + 1.5, f'{vv:.0f}', ha='center', fontsize=9)
ax.set_xticks(np.arange(len(names)), [b for _, b in names], fontsize=10); ax.set_ylim(0, 105); ax.set_ylabel('Accuracy (%)')
ax.yaxis.grid(True, color='#e4e3df', zorder=0); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=10)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/fig_synthetic_results.png', dpi=300); plt.show()

# 読み取り例(K+S, 選別済みテスト)
best = ('K+S(刻線)', 'stroke', 'asis') if 'K+S(刻線)' in models else ('K', 'stroke', 'asis')
p = preds_store[best]; idx = np.where(sel)[0]
print('読み取り例:', best)
ok_i = [i for i in idx if p[i] == lab[i]][:8]; ng_i = [i for i in idx if p[i] != lab[i]][:8]
fig, axes = plt.subplots(2, 8, figsize=(14, 2.8))
for r_, ids_, ttl in [(0, ok_i, 'Correct'), (1, ng_i, 'Wrong')]:
    for j in range(8):
        a = axes[r_, j]; a.set_xticks([]); a.set_yticks([])
        if j < len(ids_):
            i = ids_[j]; a.imshow(np.hstack([syn_te_gray[i], stroke_map(syn_te_gray[i])]), cmap='gray'); a.set_title(f'GT {lab[i]} / {p[i] or "∅"}', fontsize=9, color='#0b0b0b' if r_ == 0 else '#e34948')
    axes[r_, 0].set_ylabel(ttl)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/fig_synthetic_examples.png', dpi=200); plt.show()


# ---------- [セル 11] ----------
# ===== 9. 結果をまとめて保存 =====
summary = {'synthetic': stats_syn, 'results': rows}
json.dump(summary, open(f'{RESULT_DIR}/summary.json', 'w'), ensure_ascii=False, indent=1)
shutil.make_archive('/kaggle/working/results', 'zip', RESULT_DIR)
print(sorted(os.listdir(RESULT_DIR)))
print('→ 右側の Output から results.zip をダウンロードしてください')

