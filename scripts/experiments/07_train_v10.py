# v10 の学習(GPU)
# Original Kaggle notebook; exported cells.
# セルを順に並べたもの。!pip などのシェルコマンドは「pass  # !pip ...」の形でコメントにしてある(手で実行する)。
# 部品(synth.py / segment.py / realread.py / rawprep.py)を埋め込んだセルは省略。中身は dtrocr/ にある。
# 実際に動かすときは、元の .ipynb を Kaggle で開くのが確実(パスや Input の設定が入っている)。

# # 石碑 v10(Kaggle・GPU): 合成石碑を 80万本 に増やして、v9 の最終モデルから続けて学習する(11/19 版)
# ## ねらい
# - v9(合成石碑 40万本)で全テストが伸びた。本物の石碑でも、楷書の碑は半分前後読める碑が出てきた
# - v10: v9 の 40万本 + 新しい 40万本(設定は同じ、乱数だけ別)= **80万本**。v9 の最終モデルから 16,000ステップ
# - テストは v8・v9 と全く同じ。最初(step 0)の評価が v9 の最終結果とほぼ同じ(楷書 CER 約0.23)なら、正しく読み込めている
# 
# ## Input に追加するもの
# 1. **stele_synth_inputs**(元の石碑写真 60枚)、**kuzushiji-data**
# 2. **v9-prep-result**(syn_train_v9、kk_raw64.npy)と **v10 の前処理の Output**(syn_train_v10)
# 3. **v9 の重み**(model_strip_v9.pt。中に「gen_ver 3」の印があるもの)
# 
# 設定: GPU T4 x2、INTERNET On → Save & Run All。約5時間。最初の数分で「ノートブックの版: v10・11/19 版」「石碑写真 60 枚」「学習用の列: 約800000本」と出ることを確認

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
import os, glob
def gin(pat):   # Input(/kaggle/input)の中からファイルを探す
    return sorted(glob.glob(f'/kaggle/input/**/{pat}', recursive=True))

SYN_TRAIN_PER_CHAR = 40      # 合成石碑(学習用)を1文字あたり何枚作るか(v4: 20→40)
SYN_VOCAB = 'jis1'           # v4: 合成石碑で学習する文字 'jis1'=JIS第1水準漢字+かな+テスト用の文字 / 'all'=くずし字と同じ全文字
CLEAN_FRAC = 0.2             # v4: 学習用の合成のうち「石なしのきれいな楷書」にする割合
STROKE_CLEAN = True          # v4: 刻線の取り出しで小さな点・しみを消す
FT_FROM_K = True             # v4: K+S(刻線) をモデルKから続けて学習する(ファインチューニング)
LR_FT, LR_NEW_FT = 5e-5, 3e-4   # ファインチューニング時の学習率(GPT-2部分 / 画像パッチ部分)
TRAIN_RAW_MODEL = False      # v4: 前処理なしの合成で学習する K+S は作らない(v2・v3で0%)
RESUME_FROM = 'model_KSt_v4' # v5: この重み(Inputに追加)から続けて学習する
EXTRA_SAMPLES = 768_000      # v5: 追加の学習量(=12,000ステップ×64)
LR_CONT, LR_NEW_CONT = 3e-5, 2e-4   # v5: 続きの学習率(v4より下げる)
CKPT_EVERY = 2000            # 何ステップごとに途中評価・保存するか
RELIEF_V2_TRAIN = True       # v5: 学習用の浮き彫りを改良版で作る(テスト用は変えない)
BRUSH_P = 0.5                # v5: 学習用の合成のうち筆文字フォントで作る割合
GF = 'https://raw.githubusercontent.com/google/fonts/main/ofl/'   # Google Fonts(OFLライセンス)
BRUSH_TRAIN = ['yujisyuku/YujiSyuku-Regular.ttf', 'yujimai/YujiMai-Regular.ttf', 'kleeone/KleeOne-Regular.ttf', 'kleeone/KleeOne-SemiBold.ttf',
               'newtegomin/NewTegomin-Regular.ttf', 'zenantique/ZenAntique-Regular.ttf', 'zenoldmincho/ZenOldMincho-Bold.ttf']
BRUSH_TEST = ['yujiboku/YujiBoku-Regular.ttf', 'zenkurenaido/ZenKurenaido-Regular.ttf']   # テスト専用(学習では使わない)
TRAIN_STYLE_P = (0.3, 0.15, 0.25, 0.3)   # v5: 学習用の刻み方の割合(彫り込み,彫り込み,塗り入り,浮き彫り)。v4は(0.35,0.2,0.25,0.2)
SYN_MIX = 0.5                # K+S(刻線)の学習で、合成石碑が占める割合(v4: 0.4→0.5)
TRAIN_STROKE_MODEL = True    # v3: 刻線を取り出した合成石碑(黒地に白い線)で学習するモデル K+S(刻線) も作る
# v3: 前回の出力 model_K.pt / model_KS.pt を Input に追加すれば、その2つは学習を省略して読み込む(約1.7時間の節約)
TEST_PER_CHAR = 4            # (v5まで)1文字あたりのテスト枚数
# ---- v6: 列ごとに読む(石碑を切り取ったあと、縦の列を横に倒した「帯」で1〜4文字を一度に読む) ----
MAX_CHARS = 4                # 1本の帯に入る最大の字数(32×128 に 32×32 のますが4つ)
CELL = 96                    # 列の画像の幅(px)。刻線の取り出しはこの大きさで行う
STROKE_K = 15                # 刻線の取り出しの窓の大きさ(1文字版と同じ)
SYN_TRAIN_STRIPS = 120_000   # 学習用の合成石碑の列の本数
TRAIN_MODE_P = (0.4, 0.3, 0.3)   # 学習用の列の種類の割合(楷書だけ / くずし字だけ / 楷書とくずし字が混在)
TEST_STRIPS = 600            # テスト用の列の本数(楷書・くずし字・混在 それぞれ)
INIT_FROM = 'model_K'        # 出発点(Input にあれば)。言語側を引き継ぐ
TRAIN_SAMPLES_V6 = 640_000   # 学習量(=10,000ステップ×64)
LR_V6, LR_NEW_V6 = 5e-5, 1e-3   # GPT-2部分 / 画像パッチ部分(見え方が変わるので画像側は大きめ)
GEN_STEPS = 12               # 読み取りで出すトークン数の上限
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

# ---- v7 ----
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # GPUメモリの断片化を防ぐ(torch の読み込み前に設定)
A_MODEL = 'model_KSt_v4'     # 案A: v4 の1字モデル(Input に追加)
V7_H, V7_W, V7_PATCH = 64, 256, (8, 8)   # 案B: 入力 64×256(1字 64×64)、パッチ 8×8 → 8×32 = 256トークン(1字あたり64)
V7_STEPS = 16_000            # 案B の学習ステップ数(v6: 10,000)
V7_BS = 64
V7_LR, V7_LR_NEW = 5e-5, 1e-3   # GPT-2部分 / 画像パッチ・位置の埋め込み
V7_WARMUP = 500
V7_KUZ_P = 0.4               # 学習の帯のうち、くずし字をつないだ列の割合(残りは合成石碑の列)
V7_CURRICULUM = [(0.25, (0.5, 0.3, 0.15, 0.05)),   # 段階学習: 学習の最初の25%は 1字:2字:3字:4字 = 5:3:1.5:0.5
                 (0.5, (0.3, 0.3, 0.2, 0.2)),
                 (1.0, (0.25, 0.25, 0.25, 0.25))]
RESUME_V7 = True             # 途中で止まったら、保存したところから続ける
RUN_A = False                # 案Aは前回(v7の1回目)で完了済み。前回の Output を Input に入れると、比較にその結果を使う。もう一度やるなら True

# ---- v8: v7 の列モデルから続けて学習 ----
INIT_STRIP = 'model_strip_v7'  # 出発点(v7 の GPU 用ノートブックの Output を Input に追加)
TRAIN_GEN_SEED = 1             # 新しい学習用の列を作る乱数(v7 は 0)。テストは変えない
USE_V7_CACHE = False           # v7 の列は前処理(対数なし)が違うので使わない
SYN_TRAIN_STRIPS = 200_000     # 新しい学習用の列の本数(v7 は 12万本)
LOG_STROKE_V8 = True           # 刻線の取り出しを「明るさの対数」で行う(影に強い。前処理の比較で確認済み)
SHADOW_P = 0.3                 # 学習用の列のうち、影(木漏れ日・枝や柱の影)を重ねる割合
TRAIN_MODE_P = (0.3, 0.45, 0.25)        # 学習用の列の割合(楷書だけ / くずし字だけ / 混在)。v7 は (0.4, 0.3, 0.3) → くずし字を増やす
TRAIN_STYLE_P = (0.25, 0.1, 0.2, 0.45)  # 刻み方(彫り込み, 彫り込み, 塗り入り, 浮き彫り)。v7 は (0.3, 0.15, 0.25, 0.3) → 浮き彫りを増やす
V7_STEPS = 16_000              # 追加の学習ステップ数
V7_LR, V7_LR_NEW = 3e-5, 3e-4  # 続きなので v7 (5e-5, 1e-3) より下げる
V7_WARMUP = 300
V7_KUZ_P = 0.5                 # くずし字をつないだ列の割合(v7 は 0.4)
V7_CURRICULUM = [(1.0, (0.25, 0.25, 0.25, 0.25))]   # 1〜4字はすでに読めるので、最初から同じ割合

# ---- v9: 合成石碑を増やす(Kim さんの助言: 数十万〜数百万本)。v8 の最終モデルから続けて学習 ----
SYN_TRAIN_STRIPS_V9 = 400_000  # v9 で新しく作る列(v8 の 20万本と合わせて 60万本)
V9_GEN_SEED = 2                # v9 の列を作る乱数(v8 は 1、v7 は 0)。テストは変えない
BRUSH_TRAIN = BRUSH_TRAIN + ['shipporimincho/ShipporiMincho-Regular.ttf', 'shipporimincho/ShipporiMincho-Bold.ttf', 'kaiseiopti/KaiseiOpti-Bold.ttf',
                             'kaiseitokumin/KaiseiTokumin-ExtraBold.ttf', 'kaiseidecol/KaiseiDecol-Regular.ttf', 'hinamincho/HinaMincho-Regular.ttf',
                             'zenoldmincho/ZenOldMincho-Black.ttf']   # 学習用の明朝・筆文字を増やす(テスト用フォントは変えない)
NEW_PHOTO_TEXTURE = True       # 新しく撮った写真(切り出し+CLAHE)の石の質感を「学習用」に加える(テスト用の石は v8 と同じ 60枚の分け方)
MIN_PHOTO_SIDE = 300           # これより小さい画像は写真ではない(石碑から切り取った1字の画像など)ので使わない
GEN_V8 = 2                     # 正しい v8 の印
V9_INIT = 'v8'                 # 出発点: 'v8' = 正しい v8(gen_ver 2 の印)/ 'v7' = v7 の最終モデル(model_strip_v7.pt)。正しい v8 が見つからないときは 'v7' にする
V7_STEPS = 16_000              # v9 の学習ステップ数
V7_LR, V7_LR_NEW = 3e-5, 3e-4  # 続きなので v8 と同じ
V7_WARMUP = 300
V7_KUZ_P = 0.5
V7_CURRICULUM = [(1.0, (0.25, 0.25, 0.25, 0.25))]

# ---- v10: 合成石碑をさらに増やす(v9 と同じ設定・別の乱数で 40万本)。v9 の最終モデルから続けて学習 ----
SYN_TRAIN_STRIPS_V10 = 400_000
V10_GEN_SEED = 3               # v10 の列を作る乱数(v9 は 2、v8 は 1)。テストは変えない
print('ノートブックの版: v10・11/19 版')

# ===== [セル 2] 部品の埋め込み(省略: modules/ を参照) =====

# ---------- [セル 3] ----------
# ===== 1. 環境準備 =====
import os, sys, subprocess
try: print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout or 'GPUなし')
except FileNotFoundError: print('GPUなし(CPUで実行)。前処理用ノートブックならこれで正しい。GPU用なら ACCELERATOR を GPU T4 x2 に')
import urllib.request
try: urllib.request.urlopen('https://huggingface.co', timeout=10); print('インターネット接続: OK')
except Exception: raise RuntimeError('インターネットに接続できません。右側の設定で INTERNET を On にしてください(電話番号認証が必要)。')
# 実行環境に入っているtransformersをそのまま使い、DTrOCRのモデル本体はこのノートブック内で定義します
# (元実装と同じ構造・同じ重みの読み込み方)。
pass  # !pip -q install sentencepiece protobuf fonttools scikit-learn
pass  # !apt-get -qq install -y fonts-noto-cjk fonts-ipafont-gothic > /dev/null 2>&1
import transformers; print('transformers', transformers.__version__, '/ torch', __import__('torch').__version__, '/ python', sys.version.split()[0])
os.makedirs(RESULT_DIR, exist_ok=True)
# 合成石碑の入力データ(石碑写真・synth.py)を探す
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
open('/kaggle/working/segment.py', 'w', encoding='utf-8').write(SEGMENT_SRC); open('/kaggle/working/realread.py', 'w', encoding='utf-8').write(REALREAD_SRC); open('/kaggle/working/rawprep.py', 'w', encoding='utf-8').write(RAWPREP_SRC)
sys.modules.pop('segment', None); sys.modules.pop('realread', None)
import importlib; importlib.invalidate_caches(); sys.modules.pop('synth', None)
STELE_PHOTOS = sorted({os.path.basename(p): p for p in glob.glob('/kaggle/input/**/batch_output/final/*.jpg', recursive=True)}.values())   # v9: 元の60枚だけ(新しい写真の new_clahe は使わない。テストを v8 と同じにするため)
assert len(STELE_PHOTOS) == 60, f'元の石碑写真(stele_synth_inputs の batch_output/final)が {len(STELE_PHOTOS)}枚です。stele_synth_inputs を Input に追加してください(60枚のはず)'
print('石碑写真', len(STELE_PHOTOS), '枚')   # 人手で切り出した文字画像(real/)は使わない
assert len(STELE_PHOTOS) >= 10
# フォント(元リポジトリの text_renderer 用41種)
if not os.path.exists('/tmp/dtrocr_repo'):
    pass  # !git clone -q --depth 1 https://github.com/s1310036/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture.git /tmp/dtrocr_repo
# 筆文字フォント(Google Fonts)。取れなかったものは飛ばす
import urllib.request, time
os.makedirs('/tmp/brush_fonts', exist_ok=True)
BRUSH_FILES = {}
for rel in BRUSH_TRAIN + BRUSH_TEST:
    dst = '/tmp/brush_fonts/' + os.path.basename(rel)
    for attempt in range(3):
        try:
            if not os.path.exists(dst) or os.path.getsize(dst) < 100_000: urllib.request.urlretrieve(GF + rel, dst)
            BRUSH_FILES[rel] = dst; break
        except Exception as e:
            print(f'  フォント取得失敗({attempt + 1}回目) {rel}: {e}'); time.sleep(5)
print('筆文字フォント', len(BRUSH_FILES), '/', len(BRUSH_TRAIN + BRUSH_TEST), '種:', [os.path.basename(v) for v in BRUSH_FILES.values()])
assert any(r in BRUSH_FILES for r in BRUSH_TEST), 'テスト用の筆文字フォントが取れませんでした(INTERNET が On か確認)'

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
# ===== 3. くずし字の読み込み(元の画像 64×64 のまま保持。読む形式には使うときに変える) =====
import glob, json, csv, time, random, math, base64, io
import numpy as np, cv2, torch
from collections import Counter, defaultdict
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
H_IMG, W_IMG = 32, 128
def to_input_v4(gray):         # v4(1字): 元実装(ViT processor)と同じく 32×128 に横長に引き伸ばす
    return cv2.resize(gray, (128, 32), interpolation=cv2.INTER_LINEAR)
t0 = time.time()
kk_files = sorted(glob.glob('/tmp/kdata/kkanji2/*/*.png'))
kk_labels = [chr(int(os.path.basename(os.path.dirname(f))[2:], 16)) for f in kk_files]
def _rd64(f):
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    return a if a.shape == (64, 64) else cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
_c = gin('kk_raw64.npy')
if _c:   # 前処理用ノートブック(CPU)の出力が Input にあれば、それを使う(数秒)
    kk_raw = np.load(_c[0]); assert len(kk_raw) == len(kk_files), 'kk_raw64.npy の枚数が合いません'; print('読み込み:', _c[0])
else:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(32) as ex: kk_raw = np.stack(list(ex.map(_rd64, kk_files, chunksize=256)))   # v7: 並列で読む(Input の小さなファイルは1つずつだと遅い)
cmap = {}
with open('/tmp/kdata/k49_classmap.csv', encoding='utf-8') as fp:
    for row in csv.reader(fp):
        if row and row[0].isdigit(): cmap[int(row[0])] = row[2]
def load_k49(split):
    X = np.load(f'/tmp/kdata/k49-{split}-imgs.npz')['arr_0']; y = np.load(f'/tmp/kdata/k49-{split}-labels.npz')['arr_0']
    return X, [cmap[int(v)] for v in y]
k49_tr_raw, k49_tr_labels = load_k49('train')
k49_te_raw, k49_te_labels = load_k49('test')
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
test_sets = {   # 案A(v4の1字モデル)の確認用。案Bでは帯の形式に作り直す
    'Kkanji(くずし字漢字)': (np.stack([to_input_v4(kk_raw[kk_te[i]]) for i in ev_kk]), [kk_labels[kk_te[i]] for i in ev_kk]),
    'K49(くずし字ひらがな)': (np.stack([to_input_v4(k49_te_raw[k49_te[i]]) for i in ev_k49]), [k49_te_labels[k49_te[i]] for i in ev_k49]),
}
print('くずし字 学習', len(kk_tr) + len(k49_tr), '/ テスト', {k: len(v[1]) for k, v in test_sets.items()})

# ---------- [セル 7] ----------
# ===== 5. 合成石碑のテスト用の列(縦に1〜4文字): 楷書(フォント)・くずし字(データセットの画像)・混在。学習用の列は案B(8章)で作る =====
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
def _load_cmap(path):
    try: return set(TTFont(path, fontNumber=0).getBestCmap())
    except Exception as e: print('skip font', path, e); return None
tr_brush = [(p, cm, False) for rel, p in BRUSH_FILES.items() if rel in BRUSH_TRAIN and (cm := _load_cmap(p))]
te_brush = [(p, cm, True) for rel, p in BRUSH_FILES.items() if rel in BRUSH_TEST and (cm := _load_cmap(p))]
print(f'フォント 学習用{len(tr_fonts)}種+筆文字{len(tr_brush)}種 / テスト用{len(te_fonts)}種+筆文字{len(te_brush)}種')

# 石の写真を「学習用の質感」と「テスト用の質感」に分ける(同じ写真の質感が両方に入らないように)
perm = np.random.default_rng(SEED + 11).permutation(len(STELE_PHOTOS))
n_tp = max(3, int(len(STELE_PHOTOS) * TEST_PHOTO_FRAC))
photos_te = [STELE_PHOTOS[i] for i in perm[:n_tp]]; photos_tr = [STELE_PHOTOS[i] for i in perm[n_tp:]]
SRC_TR = group_by_source(*build_texture_bank(photos_tr, seed=SEED))
SRC_TE = group_by_source(*build_texture_bank(photos_te, seed=SEED + 1))
json.dump({'test_photos': [os.path.basename(p) for p in photos_te], 'train_photos': [os.path.basename(p) for p in photos_tr]},
          open(f'{RESULT_DIR}/photo_split.json', 'w'), indent=1)

# --- 文字の集合 ---
def is_jis1(c):   # JIS第1水準漢字(よく使う約3,000字)
    try: b = c.encode('euc_jp'); return len(b) == 2 and 0xB0 <= b[0] <= 0xCF
    except Exception: return False
KANA = [chr(i) for i in range(0x3041, 0x3094)] + [chr(i) for i in range(0x30A1, 0x30F7)]
tok_ok = lambda c: char_ids(TOK[MID], c) is not None
font_chars = [c for c in sorted({c for c in set(kk_labels) | set(k49_tr_labels) if is_jis1(c)} | set(KANA) | set(TEST_CHARS)) if tok_ok(c)]
kanji_pool = [c for c in font_chars if 0x4E00 <= ord(c) <= 0x9FFF]

# --- くずし字の画像(黒地に白)。学習用とテスト用は 4章の分割と同じ別の画像 ---
k49_raw = {'tr': k49_tr_raw, 'te': k49_te_raw}
CUR_TR, CUR_TE = defaultdict(list), defaultdict(list)
for i in kk_tr: CUR_TR[kk_labels[i]].append(('kk', int(i)))
for i in kk_te: CUR_TE[kk_labels[i]].append(('kk', int(i)))
for i in k49_tr: CUR_TR[k49_tr_labels[i]].append(('tr', int(i)))
for i in k49_te: CUR_TE[k49_te_labels[i]].append(('te', int(i)))
def cur_img(ref):
    s_, i = ref
    return kk_raw[i] if s_ == 'kk' else k49_raw[s_][i]
cur_chars_tr = sorted(c for c in CUR_TR if tok_ok(c))
test_chars = [c for c in dict.fromkeys(TEST_CHARS) if tok_ok(c)]
hira = [chr(i) for i in range(0x3041, 0x3094)]
test_cur_chars = [c for c in dict.fromkeys(list(TEST_CHARS) + hira) if c in CUR_TE and tok_ok(c)]
print(f'楷書で使う字 {len(font_chars)} / くずし字の画像がある字(学習) {len(cur_chars_tr)} / テストのくずし字 {len(test_cur_chars)}')

def _fonts_for(chars, pool):
    return [f for f, cm, _ in pool if all(ord(c) in cm for c in chars)]

def _gen(job):
    """job = (字と種類のリスト[(字, 'F'=楷書 / 'C'=くずし字)], 種類, 乱数シード)
    種類: train / test / seen(学習と同じフォント・質感) / clean(石なし) / btest(筆文字) / bclean
    → (列の灰色画像(縦長), 文字列, 刻み方, 読める度合い, 本物らしさ用のBGR画像, 字の種類 'F'/'C' の並び)"""
    spec, split, sd = job
    r = np.random.default_rng(sd)
    text = ''.join(c for c, _ in spec); kinds = ''.join(k for _, k in spec)
    trn = split in ('train', 'seen')
    fchars = [c for c, k in spec if k == 'F']
    if split in ('btest', 'bclean'): fl, fb = _fonts_for(fchars, te_brush), []
    else:
        fl = _fonts_for(fchars, tr_fonts if trn else te_fonts)
        fb = _fonts_for(fchars, tr_brush) if split == 'train' else []
    pool_ = fb if (fb and (not fl or r.random() < BRUSH_P)) else fl
    if fchars and not pool_: return None
    font = pool_[r.integers(len(pool_))] if pool_ else (tr_fonts if trn else te_fonts)[0][0]
    cur = CUR_TR if split in ('train', 'seen') else CUR_TE
    items = []
    for c, k in spec:
        if k == 'F': items.append((c, 'font', font))
        else:
            if not cur.get(c): return None
            items.append((c, 'img', cur_img(cur[c][r.integers(len(cur[c]))])))
    edge = (kanji_pool[r.integers(len(kanji_pool))] if r.random() < 0.5 else None,
            kanji_pool[r.integers(len(kanji_pool))] if r.random() < 0.5 else None) if split == 'train' else ()
    if split in ('clean', 'bclean') or (split == 'train' and r.random() < CLEAN_FRAC):   # 石なしのきれいな列(黒地に白)
        m = column_mask_items(items, 96, r, edge_neighbors=edge, edge_font=font)
        if m is None: return None
        g = cv2.GaussianBlur((m * 255).astype(np.uint8), (0, 0), r.uniform(0.3, 0.9))
        g = cv2.resize(g, (CELL, int(round(CELL * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA)
        return (g, text, 'clean', None, None, kinds)
    kw = dict(relief_v2=RELIEF_V2_TRAIN, style_p=TRAIN_STYLE_P, shadow=bool(r.random() < SHADOW_P)) if split == 'train' else ({'shadow': True} if split == 'shadow' else {})   # v8: 影
    im, st, s_, mk = make_synthetic_column_items(items, SRC_TR if trn else SRC_TE, r, out_cell=CELL, edge_neighbors=edge, edge_font=font, **kw)
    if im is None: return None
    leg = legibility(im, mk) if split != 'train' else None
    return (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), text, str(st), leg, im if split != 'train' else None, kinds)

def make_specs(n, seed, fchars, cchars, mode_p):
    """mode_p = (楷書だけ, くずし字だけ, 混在) の割合。1本 1〜MAX_CHARS 文字"""
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        L = int(r.integers(1, MAX_CHARS + 1)); mode = r.choice(['F', 'C', 'M'], p=list(mode_p))
        ks = [mode] * L if mode != 'M' else list(r.choice(['F', 'C'], L))
        if mode == 'M' and len(set(ks)) == 1 and L > 1: ks[int(r.integers(L))] = 'C' if ks[0] == 'F' else 'F'
        out.append([(fchars[r.integers(len(fchars))] if k == 'F' else cchars[r.integers(len(cchars))], k) for k in ks])
    return out

def run_jobs(specs, split, seed0, chunk=64):
    jobs = [(s_, split, seed0 + i) for i, s_ in enumerate(specs)]
    with Pool(os.cpu_count()) as pool: res = pool.map(_gen, jobs, chunksize=chunk)
    return [x for x in res if x is not None]

kind_of = lambda ks: '楷書' if set(ks) == {'F'} else ('くずし字' if set(ks) == {'C'} else '混在')

# --- テスト(テスト専用のフォント・くずし字の画像・石) ---
spec_reg = make_specs(TEST_STRIPS, SEED + 31, test_chars, test_cur_chars, (1, 0, 0))
spec_cur = make_specs(TEST_STRIPS, SEED + 32, test_chars, test_cur_chars, (0, 1, 0))
spec_mix = make_specs(TEST_STRIPS, SEED + 33, test_chars, test_cur_chars, (0, 0, 1))
TESTS = {}
TESTS['楷書'] = run_jobs(spec_reg, 'test', 70_000_000, chunk=8)
TESTS['くずし字'] = run_jobs(spec_cur, 'test', 71_000_000, chunk=8)
TESTS['混在'] = run_jobs(spec_mix, 'test', 72_000_000, chunk=8)
TESTS['楷書・筆文字'] = run_jobs(spec_reg, 'btest', 75_000_000, chunk=8)
TESTS['楷書・学習と同じフォント・質感'] = run_jobs(spec_reg[:TEST_STRIPS // 2], 'seen', 80_000_000, chunk=8)
TESTS['きれいな列・楷書'] = run_jobs(spec_reg[:TEST_STRIPS // 2], 'clean', 90_000_000, chunk=8)
TESTS['きれいな列・くずし字'] = run_jobs(spec_cur[:TEST_STRIPS // 2], 'clean', 91_000_000, chunk=8)
TESTS['楷書・影あり'] = run_jobs(spec_reg, 'shadow', 70_000_000, chunk=8)      # v8: 楷書のテストと同じ字・石に影を重ねたもの
TESTS['くずし字・影あり'] = run_jobs(spec_cur, 'shadow', 71_000_000, chunk=8)
print('テスト:', {k: len(v) for k, v in TESTS.items()})

# --- 本物らしさ: 石碑写真から無作為に切り出した四角と比べる(人手の切り出し・正解ラベルは使わない)。列は1字ずつのますに分けて平均 ---
photo_patches = sample_photo_patches(STELE_PHOTOS, seed=SEED)
scorer = PhotoRealismScorer(photo_patches, seed=SEED)
thr = float(np.percentile(scorer.real_ref, REAL_PCT))
def col_dist(items):
    cells, owner = [], []
    for i, x in enumerate(items):
        im = x[4]; n = len(x[1]); h = im.shape[0] / n
        for j in range(n): cells.append(im[int(j * h):int((j + 1) * h)]); owner.append(i)
    d = -scorer.score(cells); owner = np.array(owner)
    return np.array([d[owner == i].mean() for i in range(len(items))])
SEL = {}; stats_syn = {'format': f'test columns, 1-{MAX_CHARS} chars', 'threshold_dist': thr, 'real_pct': REAL_PCT,
                       'leg_min': LEG_MIN, 'median_dist_real_real': float(np.median(scorer.real_ref)), 'n_reference_patches': len(photo_patches),
                       'reference': 'random patches from stele photos (crop+CLAHE)', 'tests': {}}
print(f'本物どうしの距離 中央値 {np.median(scorer.real_ref):.2f} / {REAL_PCT}%点 {thr:.2f}')
for k, v in TESTS.items():
    if v and v[0][4] is not None:
        d = col_dist(v); lg = np.array([x[3] for x in v]); SEL[k] = (d <= thr) & (lg >= LEG_MIN)
        stats_syn['tests'][k] = {'n': len(v), 'n_selected': int(SEL[k].sum()), 'median_dist_syn_real': float(np.median(d))}
        print(f'  {k}: 本物までの距離 中央値 {np.median(d):.2f} / 選別 {int(SEL[k].sum())}/{len(v)}本')
    else:
        SEL[k] = np.ones(len(v), bool); stats_syn['tests'][k] = {'n': len(v)}
json.dump(stats_syn, open(f'{RESULT_DIR}/synthetic_stats.json', 'w'), ensure_ascii=False, indent=1)
# 後の章で使う名前(楷書のテスト)
syn_te = TESTS['楷書']; sel = SEL['楷書']
syn_te_gray = [x[0] for x in syn_te]; syn_te_labels = [x[1] for x in syn_te]; syn_te_style = [x[2] for x in syn_te]
clean_te_gray = [x[0] for x in TESTS['きれいな列・楷書']]; clean_te_labels = [x[1] for x in TESTS['きれいな列・楷書']]

# ---------- [セル 8] ----------
# ===== 6. モデルと学習・評価の共通関数(poster_experiments と同じ) =====
import torch.nn as nn, torch.nn.functional as F
from transformers import GPT2Model
dev = 'cuda'
PATCH = (4, 8); N_PATCH = (H_IMG // PATCH[0]) * (W_IMG // PATCH[1])   # 32x128画像を 4x8 パッチに分割 → 128パッチ
import synth as _synth
def use_format(h, w, patch):
    """入力の大きさとパッチを切り替える(案A: 32×128・4×8 / 案B: 64×256・8×8)。帯の大きさ(synth.to_strip)も合わせる"""
    global H_IMG, W_IMG, PATCH, N_PATCH
    H_IMG, W_IMG, PATCH = h, w, tuple(patch); N_PATCH = (h // patch[0]) * (w // patch[1])
    _synth.STRIP_H, _synth.STRIP_W = h, w
    print(f'入力 {h}×{w} / パッチ {patch[0]}×{patch[1]} → {N_PATCH} トークン')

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
        self.patch = nn.Conv2d(3, d, kernel_size=PATCH, stride=PATCH)      # ViTPatchEmbeddings と同じ
        self.n_patch = N_PATCH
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
        key_ok = torch.cat([torch.ones(B, self.n_patch, dtype=torch.bool, device=x.device), input_mask.bool()], 1)
        mask = (torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None] & key_ok[:, None, :])[:, None]
        for blk in self.h: x = blk(x, mask)
        return self.head(self.ln_f(x[:, self.n_patch:]))      # v7: 文字の位置だけ出力 (B, L, V)。画像の位置の出力は使わないのでメモリ節約

def loss_and_acc(logits, labels, lmask):
    n_p = logits.shape[1] - labels.shape[1]
    lg = logits[:, n_p:-1, :].float(); tg = labels[:, 1:]; m = lmask[:, 1:].float()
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
            M = np.float32([[r.uniform(0.85, 1.1), 0, r.uniform(-8, 8) * W_IMG / 128], [0, r.uniform(0.85, 1.1), r.uniform(-2, 2) * H_IMG / 32]])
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
        tok_logits = logits[:, :-1, :]           # 各位置が labels[1:] を予測(学習時と同じ)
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
        lp = torch.log_softmax(logits[:, :-1, :].float(), -1)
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
            lp = torch.log_softmax(logits[:, t, :].float(), -1)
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

def run_stage(model, codec, bs, pool_order, n_samples, name, display, seed=0, cb=None, cb_every=0):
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
        if cb and cb_every and (step + 1) % cb_every == 0: cb(model, step + 1)   # 途中経過の評価と保存
        if step % 250 == 0 or step == steps - 1:
            log.append({'step': step, 'loss': float(loss), 'token_acc': float(acc)})
            print(f'  [{display} | {name}] step {step}/{steps} loss {loss.item():.3f} acc {acc.item():.3f} ({time.time()-t0:.0f}s)', flush=True)
    del opt
    ev = evaluate(model, codec)
    print(f'== {display} | {name}: ' + ' / '.join(f'{k} {ev[k]:.3f}' for k in test_sets))
    return {'stage': name, 'train_samples': steps * bs, 'train_time_s': round(time.time() - t0), 'eval': ev, 'log': log}

# ===== v6: 列(複数の文字)を読むための追加 =====
def _encode(self, text):          # 文字列 → [bos, 1文字目のトークン, 2文字目…, eos, pad…]
    if text not in self.cache:
        ids = [t for c in text for t in self.ids_of(c)]
        seq = ([self.bos] + ids + [self.eos])[:self.L]
        self.cache[text] = (seq + [self.pad] * (self.L - len(seq)), [1] * len(seq) + [0] * (self.L - len(seq)))
    return self.cache[text]
LabelCodec.encode = _encode
def predict(model, codec, imgs, bs=256): return generate(model, codec, imgs, bs, steps=GEN_STEPS)[0]
def predict_conf(model, codec, imgs, bs=256): return generate(model, codec, imgs, bs, steps=GEN_STEPS)
def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)]
def cer(preds, labels):           # 文字誤り率 = 編集距離の合計 / 正解の文字数の合計
    return sum(edit_distance(p, l) for p, l in zip(preds, labels)) / max(1, sum(len(l) for l in labels))
def exact(preds, labels): return float(np.mean([p == l for p, l in zip(preds, labels)])) if len(labels) else float('nan')
def prep_col(g, mode):
    if mode == 'stroke': return to_strip(stroke_map_rect(g, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN))
    if mode == 'clahe': g = CL.apply(g)
    return to_strip(g)
def read_cols(model, codec, cols, mode='stroke'):
    """列の画像(灰色・縦長)を読む。刻線は黒地に白なのでそのまま、なし/CLAHEは白黒の向きを確信度で自動選択"""
    if not cols: return []
    a = np.stack([prep_col(g, mode) for g in cols])
    if mode == 'stroke': return predict(model, codec, a)
    p1, c1 = predict_conf(model, codec, a); p2, c2 = predict_conf(model, codec, 255 - a)
    return [x if cx >= cy else y for x, y, cx, cy in zip(p1, p2, c1, c2)]

# ---------- [セル 9] ----------
# ===== 7. 案A: 列を自動で見つけ → 列の中を自動で1字ずつに分け → v4の1字モデル(model_KSt_v4)で読む =====
# 人手での切り出しはしない。読みは正解ではない(本物の正解は専門家に確認してもらう)。
from realread import find_stele_chars, split_single_column, char_score, render_char
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import pandas as pd
from PIL import Image as PImage, ImageDraw as PDraw, ImageFont as PFont
use_format(32, 128, (4, 8))                       # v4 と同じ入力(1字を 32×128 に引き伸ばす)
is_kana = lambda t: all(0x3041 <= ord(c) <= 0x30FA for c in t)
codec = LabelCodec(TOK[MID])
A_SETS = ['楷書', 'くずし字', '混在', '楷書・筆文字', '楷書・学習と同じフォント・質感', 'きれいな列・楷書', 'きれいな列・くずし字']
# --- 読んだ字の見本(一致の点数用): 学習用フォント(楷書・筆文字)で描いた字 + くずし字データの学習用画像(テスト画像は使わない) ---
kk_index = defaultdict(list)
for i in kk_tr: kk_index[kk_labels[i]].append(int(i))
REF_FONTS = [f for f, _, _ in tr_fonts[:6]] + [p for p, _, _ in tr_brush[:3]]
_ref_cache = {}
def refs_for(ch):
    if ch not in _ref_cache:
        r = [x for x in (render_char(ch, f) for f in REF_FONTS) if x is not None and x.max() > 0]
        for i in kk_index.get(ch, [])[:3]: r.append(cv2.resize(kk_raw[i], (96, 96)))
        _ref_cache[ch] = r
    return _ref_cache[ch]

def read_chars(model, crops):
    """1字の灰色画像のリスト → (読み, 確信度, 刻線画像96×96)。v4 と同じ前処理(刻線の取り出し → 32×128)"""
    if not crops: return [], np.zeros(0), []
    st = [stroke_map(c_, size=96, k=STROKE_K, clean=STROKE_CLEAN) for c_ in crops]
    p, c = predict_conf(model, codec, np.stack([to_input_v4(s_) for s_ in st]))
    return p, c, st

@torch.no_grad()
def first_topk(model, crops_st, k=5, bs=256):
    """1字目の候補を確率の高い順に k 個(専門家に見せる候補)"""
    model.eval(); out = []
    imgs = np.stack([to_input_v4(s_) for s_ in crops_st]) if len(crops_st) else np.zeros((0, H_IMG, W_IMG), np.uint8)
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = torch.full((B, codec.L), codec.pad, dtype=torch.long, device=dev); ids[:, 0] = codec.bos
        msk = torch.zeros((B, codec.L), dtype=torch.long, device=dev); msk[:, 0] = 1
        with torch.autocast('cuda', dtype=torch.float16): logits = model(x, ids, msk)
        v, ix = torch.softmax(logits[:, 0, :].float(), -1).topk(k * 4, -1)
        for vv, ii in zip(v.tolist(), ix.tolist()):
            cands = []
            for p_, t in zip(vv, ii):
                ch = codec.decode([t])
                if len(ch) == 1 and ch not in [c_ for c_, _ in cands]: cands.append((ch, round(p_, 3)))
                if len(cands) == k: break
            out.append(cands)
    model.train(); return out

# ---- 案Aの本体(RUN_A=False のときは省略し、前回の結果 A_results.csv を Input から読む) ----
rowsA, auc, cal_check = [], None, None
if not RUN_A:
    _prevA = gin('A_results.csv')
    dfA = pd.read_csv(_prevA[0]) if _prevA else pd.DataFrame(columns=['method', 'test', 'split', 'subset', 'n', 'cer', 'exact', 'split_count_ok'])
    print('案Aは省略(RUN_A=False)。比較には', _prevA[0] if _prevA else '(前回の結果なし)', 'を使います')
else:
    def load_ckpt(fname):
        hits = gin(f'{fname}.pt')
        if not hits: return None
        torch.manual_seed(SEED); m = build_model(MID)[0]
        ck = torch.load(hits[0], map_location='cpu'); m.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()})
        print('読み込み:', hits[0]); return m
    modelA = load_ckpt(A_MODEL)
    assert modelA is not None, f'{A_MODEL}.pt(v4 の出力)が見つかりません。Kaggle: Input に追加 / Colab: マイドライブの stele_colab フォルダに入れてください'
    for k, (imgs, labels) in test_sets.items():          # 読み込みの確認(v4 では くずし字漢字 60.8% / ひらがな 88.6%)
        print(f'  確認 {k}: {exact(predict(modelA, codec, imgs), labels):.3f}')


    # --- (1) 合成石碑の列で、案Aの全体(自動で1字ずつに分ける → 読む)を評価。答えが分かるので文字誤り率(CER)が出せる ---
    #     比較: 「正しい字数で等分」した場合(分け方が完璧なら、の上限)
    rowsA, A_store = [], {}
    t0 = time.time()
    for k in A_SETS:
        items = TESTS[k]; labs = [x[1] for x in items]
        crops, owner = [], []                               # 自動で分けた字
        ocrops, oown, oidx = [], [], []                     # 正しい字数で等分した字
        nsplit = []
        for i, x in enumerate(items):
            g = x[0]; bx = split_single_column(g); nsplit.append(len(bx))
            for (x0, y0, x1, y1) in bx: crops.append(g[y0:y1, x0:x1]); owner.append(i)
            n = len(x[1]); h = g.shape[0] / n
            for j in range(n): ocrops.append(g[int(j * h):int((j + 1) * h)]); oown.append(i); oidx.append(j)
        p, c, st = read_chars(modelA, crops); po, co, sto = read_chars(modelA, ocrops)
        owner = np.array(owner); oown = np.array(oown)
        pred_auto = [''.join(p[j] for j in np.where(owner == i)[0]) for i in range(len(items))]
        pred_orc = [''.join(po[j] for j in np.where(oown == i)[0]) for i in range(len(items))]
        A_store[k] = {'auto': pred_auto, 'oracle': pred_orc, 'nsplit': nsplit,
                      'o_pred': po, 'o_conf': co, 'o_st': sto, 'o_own': oown, 'o_idx': np.array(oidx)}
        sl = SEL[k]
        for subset, msk in [('selected', sl), ('all', np.ones_like(sl)), ('rejected', ~sl)]:
            ii = np.where(msk)[0]
            if not len(ii): continue
            for how, pr in [('自動で1字ずつ', pred_auto), ('正しい字数で等分', pred_orc)]:
                rowsA.append({'method': 'A(1字ずつ+v4)', 'test': k, 'split': how, 'subset': subset, 'n': len(ii),
                              'cer': cer([pr[i] for i in ii], [labs[i] for i in ii]), 'exact': exact([pr[i] for i in ii], [labs[i] for i in ii]),
                              'split_count_ok': float(np.mean([nsplit[i] == len(labs[i]) for i in ii]))})
        # 内訳(自動・選別済み): 字数別、刻み方別、かな/漢字
        if k in ('楷書', 'くずし字', '混在'):
            nlen = np.array([len(t) for t in labs]); sty = np.array([x[2] for x in items])
            groups = [(f'{L}文字', sl & (nlen == L)) for L in range(1, MAX_CHARS + 1)] + [(s_, sl & (sty == s_)) for s_ in sorted(set(sty))]
            groups += [('かなのみ', sl & np.array([is_kana(t) for t in labs])), ('漢字を含む', sl & ~np.array([is_kana(t) for t in labs]))]
            for nm, msk in groups:
                ii = np.where(msk)[0]
                if len(ii): rowsA.append({'method': 'A(1字ずつ+v4)', 'test': f'{k}[{nm}]', 'split': '自動で1字ずつ', 'subset': 'selected', 'n': len(ii),
                                          'cer': cer([pred_auto[i] for i in ii], [labs[i] for i in ii]), 'exact': exact([pred_auto[i] for i in ii], [labs[i] for i in ii]),
                                          'split_count_ok': float(np.mean([nsplit[i] == len(labs[i]) for i in ii]))})
    # 見本の図: 自動で1字ずつに分けた結果(楷書・くずし字・混在 各6本。緑=字数が合った列 / 赤=合わなかった列)
    tiles = []
    for k in ['楷書', 'くずし字', '混在']:
        for i in np.where(SEL[k])[0][:6]:
            g = TESTS[k][i][0]; vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            ok_ = len(split_single_column(g)) == len(TESTS[k][i][1])
            for (x0, y0, x1, y1) in split_single_column(g): cv2.rectangle(vis, (x0 + 1, y0 + 1), (x1 - 2, y1 - 2), (0, 180, 0) if ok_ else (0, 0, 220), 2)
            t_ = np.zeros((420, 110, 3), np.uint8) + 255; vis = cv2.resize(vis, (96, min(410, int(96 * g.shape[0] / g.shape[1]))))
            t_[5:5 + vis.shape[0], 7:103] = vis; tiles.append(t_)
    cv2.imwrite(f'{RESULT_DIR}/A_split_examples.png', np.hstack(tiles))
    dfA = pd.DataFrame(rowsA); dfA.to_csv(f'{RESULT_DIR}/A_results.csv', index=False, encoding='utf-8-sig')
    print(f'案A 合成石碑の評価 ({time.time()-t0:.0f}s)')
    display(dfA[(dfA.subset == 'selected') & ~dfA.test.str.contains(r'\[')].pivot_table(index='test', columns='split', values=['cer', 'exact']).round(3))
    display(dfA[dfA.test.str.contains(r'\[')][['test', 'n', 'cer', 'exact', 'split_count_ok']].round(3))

    # --- (2) 「読めている確率」の推定: 1字ごとの『一致の点数』と『確信度』から(合成石碑の答えで学ぶ。正しい字数で等分した字を使う) ---
    cal = []
    for k in ['楷書', 'くずし字', '混在']:
        S = A_store[k]; labs = [x[1] for x in TESTS[k]]
        for j, (pr, cf, st_, i, jj) in enumerate(zip(S['o_pred'], S['o_conf'], S['o_st'], S['o_own'], S['o_idx'])):
            if not SEL[k][i]: continue
            cal.append({'set': k, 'pred': pr, 'label': labs[i][jj], 'conf': float(cf), 'score': char_score(st_, pr[:1], refs_for), 'correct': pr == labs[i][jj]})
    cal = pd.DataFrame(cal)
    X = cal[['score', 'conf']].values; y = cal.correct.values.astype(int)
    half = np.random.default_rng(SEED).random(len(cal)) < 0.5                # 半分で学び、残り半分で確かめる(過大評価を避ける)
    clf_h = LogisticRegression().fit(X[half], y[half]); ph = clf_h.predict_proba(X[~half])[:, 1]
    auc = {'一致の点数': roc_auc_score(y[~half], cal.score.values[~half]), '確信度': roc_auc_score(y[~half], cal.conf.values[~half]), '両方': roc_auc_score(y[~half], ph)}
    print('1字が正解かどうかを見分ける力(AUC、確かめ用の半分):', {k: round(v, 3) for k, v in auc.items()})
    level = lambda p_: '高' if p_ >= 0.8 else ('中' if p_ >= 0.5 else '低')
    lv_h = np.array([level(x) for x in ph])
    cal_check = {L: {'share': float(np.mean(lv_h == L)), 'accuracy': float(y[~half][lv_h == L].mean()) if (lv_h == L).any() else None} for L in '高中低'}
    print('  推定ごとの割合と、実際の正解率(確かめ用):', cal_check)
    clfA = LogisticRegression().fit(X, y)                                  # 本番(本物の石碑)には全部で学んだものを使う
    cal.to_csv(f'{RESULT_DIR}/A_calibration_chars.csv', index=False, encoding='utf-8-sig')
    json.dump({'auc': auc, 'by_level_heldout': cal_check, 'n_chars': len(cal), 'coef': clfA.coef_.tolist(), 'intercept': clfA.intercept_.tolist(),
               'levels': '高: 推定確率>=0.8 / 中: >=0.5 / 低: それ未満'}, open(f'{RESULT_DIR}/A_calibration.json', 'w'), ensure_ascii=False, indent=1)

    # --- (3) 本物の石碑写真(Crop+CLAHE済み)を、人手なしで1字ずつに分けて読む → 専門家に確認してもらう候補表 ---
    os.makedirs(f'{RESULT_DIR}/A_real_chars', exist_ok=True); os.makedirs(f'{RESULT_DIR}/A_real_overlays', exist_ok=True)
    jp_font = (glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc') + glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
    realA = []; t0 = time.time()
    for ph_ in STELE_PHOTOS:
        g = cv2.imread(ph_, cv2.IMREAD_GRAYSCALE); name = os.path.basename(ph_)
        chs = find_stele_chars(g)
        if not chs: realA.append({'photo': name, 'col': None, 'idx': None, 'reading': '', 'estimate': '字が見つからない'}); continue
        crops = [g[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]] for c in chs]
        p, cf, st = read_chars(modelA, crops); cands = first_topk(modelA, st)
        vis = PImage.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)); dr = PDraw.Draw(vis)
        fsz = max(14, g.shape[1] // 45); fnt = PFont.truetype(jp_font[0], fsz) if jp_font else None
        for c, crop, pr, cf_, st_, cd in zip(chs, crops, p, cf, st, cands):
            sc = char_score(st_, pr[:1], refs_for)
            prob = float(clfA.predict_proba([[sc, cf_]])[0, 1]) if pr else 0.0
            lv = level(prob)
            fn = f"{name[:-4]}_c{c['col']:02d}_{c['idx']:02d}.png"
            cv2.imwrite(f'{RESULT_DIR}/A_real_chars/{fn}', np.hstack([cv2.resize(crop, (96, 96)), st_]))   # 左: 写真 / 右: 刻線
            realA.append({'photo': name, 'col': c['col'], 'idx': c['idx'], 'box': c['box'], 'column_kind': c['kind'],
                          'reading': pr, 'candidates': ' '.join(f'{a}({b:.2f})' for a, b in cd), 'confidence': round(float(cf_), 3),
                          'match_score': round(sc, 3), 'prob_estimate': round(prob, 3), 'estimate': lv, 'image': f'A_real_chars/{fn}',
                          'expert_reading': '', 'note': ''})
            x0, y0, x1, y1 = c['box']; col_ = {'高': (27, 175, 122), '中': (240, 160, 0), '低': (170, 170, 170)}[lv]
            dr.rectangle([x0, y0, x1, y1], outline=col_, width=max(2, g.shape[1] // (300 if lv != '低' else 600)))
            if fnt and pr and lv != '低': dr.text((x1 + 3, y0), pr, fill=col_, font=fnt)
        vis.save(f'{RESULT_DIR}/A_real_overlays/{name}')
    dA = pd.DataFrame(realA)
    dA.to_csv(f'{RESULT_DIR}/A_real_chars.csv', index=False, encoding='utf-8-sig')
    print(f'本物の石碑 {len(STELE_PHOTOS)}枚 → 見つけた字 {int(dA.col.notna().sum())} 個 ({time.time()-t0:.0f}s)')
    display(dA.estimate.value_counts())

    # 専門家に確認してもらう候補(推定 高・中)。Excelで開ける。専門家の読み(expert_reading)を書き込んでもらう
    cand = dA[dA.estimate.isin(['高', '中'])].sort_values('prob_estimate', ascending=False)
    cand[['photo', 'col', 'idx', 'reading', 'candidates', 'prob_estimate', 'estimate', 'image', 'expert_reading', 'note']].to_csv(
        f'{RESULT_DIR}/A_expert_check_list.csv', index=False, encoding='utf-8-sig')
    display(cand[['photo', 'col', 'idx', 'reading', 'candidates', 'prob_estimate']].head(30))
    # 一覧の画像(推定の高い順に最大120字): 写真の切り抜き + 刻線 + 読みと候補
    if len(cand) and jp_font:
        tiles = []; f1 = PFont.truetype(jp_font[0], 22); f2 = PFont.truetype(jp_font[0], 13)
        for _, r in cand.head(120).iterrows():
            im = PImage.new('RGB', (200, 160), 'white'); im.paste(PImage.open(f"{RESULT_DIR}/{r['image']}").convert('RGB').resize((192, 96)), (4, 4))
            d_ = PDraw.Draw(im); d_.text((4, 102), f"{r['reading']}  {r['estimate']} {r['prob_estimate']:.2f}", fill='black', font=f1)
            d_.text((4, 132), f"{r['photo'][:12]} 列{int(r['col'])}-{int(r['idx'])} 候補 {r['candidates'][:22]}", fill='#555', font=f2)
            tiles.append(np.asarray(im))
        while len(tiles) % 6: tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        PImage.fromarray(sheet).save(f'{RESULT_DIR}/A_expert_check_sheet.png')
    # 碑ごとの全文(右の列から上→下。推定 高=そのまま、中=［字?］、低=〓、列の区切り=／)
    trA = []
    for name, d in dA[dA.col.notna()].groupby('photo'):
        parts = []
        for c_, dd in d.sort_values(['col', 'idx']).groupby('col'):
            parts.append(''.join(r['reading'][:1] if r['estimate'] == '高' else (f"［{r['reading'][:1]}?］" if r['estimate'] == '中' else '〓') for _, r in dd.iterrows()))
        trA.append({'photo': name, 'transcript': '／'.join(parts), 'n_chars': len(d), 'n_high': int((d.estimate == '高').sum()), 'n_mid': int((d.estimate == '中').sum())})
    trA = pd.DataFrame(trA).sort_values(['n_high', 'n_mid'], ascending=False)
    trA.to_csv(f'{RESULT_DIR}/A_real_transcripts.csv', index=False, encoding='utf-8-sig')
    display(trA.head(15))
    print('※ 読み・推定は合成石碑で決めた目安で、本物の正解ではありません。専門家に確認してもらう候補選びに使います。')
    print('→ 案Aの結果は', RESULT_DIR, 'の A_ で始まるファイル(A_expert_check_list.csv, A_expert_check_sheet.png, A_real_overlays/ など)')
    del modelA; torch.cuda.empty_cache()

# ---------- [セル 10] ----------
# ===== 8. 案B(v10: v9 から続けて学習。合成石碑 80万本): 列を読むモデルの準備。入力を 64×256 に広げ(1字 64×64)、パッチ 8×8(1字あたり 64トークン)にする =====
# v6 は 32×128・パッチ4×8 で、1字が 32×32px・32トークンしかなく、字形がつぶれていた
use_format(V7_H, V7_W, V7_PATCH)
import synth as _synth; assert _synth.STRIP_H == V7_H
# 影が本当に重なるかの確認(11/9 の不具合: 影が付いていなかった)
_t = [(c_, 'font', tr_fonts[0][0]) for c_ in '記念碑']
_a = make_synthetic_column_items(_t, SRC_TR, np.random.default_rng(7))[0]; _b = make_synthetic_column_items(_t, SRC_TR, np.random.default_rng(7), shadow=True)[0]
assert np.abs(_a.astype(int) - _b.astype(int)).mean() > 5, '影が付いていません'; print('影の確認: OK')
_synth.LOG_STROKE = LOG_STROKE_V8   # v8: 対数で刻線を取り出す(学習用の列・テストの読み取り・一致の点数のすべて)
print('刻線の取り出し: 対数' if LOG_STROKE_V8 else '刻線の取り出し: 従来')

# --- 学習用の合成石碑の列(楷書・くずし字・混在)。子プロセスの中で刻線の取り出し → 64×256 の帯にして返す(メモリ節約) ---
def _gen_train(job):
    x = _gen(job)
    if x is None: return None
    return (to_strip(stroke_map_rect(x[0], cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)), x[1], x[2], x[5])
t0 = time.time()
def _load_cache(stem, want):
    c, m = gin(f'{stem}.npz'), gin(f'{stem}.json')
    if not (c and m): return None
    meta = json.load(open(m[0]))
    bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if bad: print(f'  {stem} は設定が違うので使いません(ファイルの値, 今の設定):', bad); return None
    print('読み込み:', c[0]); return np.load(c[0])['strips'], meta['labels'], meta['style'], meta['kinds']
V8_WANT = {'n_jobs': SYN_TRAIN_STRIPS, 'h': V7_H, 'w': V7_W, 'seed': TRAIN_GEN_SEED, 'cell': CELL,
           'mode_p': list(TRAIN_MODE_P), 'style_p': list(TRAIN_STYLE_P), 'log': LOG_STROKE_V8, 'shadow_p': SHADOW_P, 'gen_ver': 2}
V9_WANT = {'n_jobs': SYN_TRAIN_STRIPS_V9, 'h': V7_H, 'w': V7_W, 'seed': V9_GEN_SEED, 'cell': CELL, 'mode_p': list(TRAIN_MODE_P), 'style_p': list(TRAIN_STYLE_P), 'log': LOG_STROKE_V8, 'shadow_p': SHADOW_P, 'gen_ver': 3}
V10_WANT = dict(V9_WANT, n_jobs=SYN_TRAIN_STRIPS_V10, seed=V10_GEN_SEED, gen_ver=4)
def _meta(stem, want):
    c, m = gin(f'{stem}.npz'), gin(f'{stem}.json')
    if not (c and m): print(f'  {stem} が Input にありません'); return None
    meta = json.load(open(m[0])); bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if bad: print(f'  {stem} は設定が違うので使いません(ファイルの値, 今の設定):', bad); return None
    return c[0], meta
M = [_meta('syn_train_v9', V9_WANT), _meta('syn_train_v10', V10_WANT)]
assert M[0] and M[1], 'v9 と v10 の前処理の Output(syn_train_v9 / syn_train_v10)を両方 Input に入れてください'
# メモリ節約: 先に全体の箱を作り、1つずつ読み込んで詰める(80万本 ≒ 13GB)
_n = sum(len(m['labels']) for _, m in M)
syn_tr_strips = np.empty((_n, V7_H, V7_W), np.uint8); syn_tr_labels, syn_tr_style, syn_tr_kinds = [], [], []; _o = 0
for c_, m_ in M:
    a_ = np.load(c_)['strips']; syn_tr_strips[_o:_o + len(a_)] = a_; _o += len(a_); del a_
    syn_tr_labels += list(m_['labels']); syn_tr_style += list(m_['style']); syn_tr_kinds += list(m_['kinds']); print('読み込み:', c_)
assert _o == _n
n9_new, n10_new = len(M[0][1]['labels']), len(M[1][1]['labels']); del M
print(f'学習用の列: {_n}本(v9 {n9_new}本 + v10 {n10_new}本)')
syn_len = np.array([len(t) for t in syn_tr_labels])
syn_by_len = {L: np.where(syn_len == L)[0] for L in range(1, MAX_CHARS + 1)}
stats_syn['n_train_strips_v7'] = len(syn_tr_labels); stats_syn['train_kinds_v7'] = dict(Counter(kind_of(k_) for k_ in syn_tr_kinds))
print(f'合成石碑の列(学習用) {len(syn_tr_labels)}本 {syn_tr_strips.shape} / 種類 {stats_syn["train_kinds_v7"]} / 刻み方 {dict(Counter(syn_tr_style))} ({time.time()-t0:.0f}s)')

# --- くずし字: 1〜4字をその場でつないで列にする(学習用の画像だけ)。言語の並びは無いが、「字の区切り」を覚える練習になる ---
kuz_refs = [('kk', int(i)) for i in kk_tr] + [('tr', int(i)) for i in k49_tr]
def kuz_img64(ref):
    s_, i = ref
    return kk_raw[i] if s_ == 'kk' else cv2.resize((k49_tr_raw if s_ == 'tr' else k49_te_raw)[i], (64, 64), interpolation=cv2.INTER_AREA)
def kuz_label(ref):
    s_, i = ref
    return kk_labels[i] if s_ == 'kk' else (k49_tr_labels if s_ == 'tr' else k49_te_labels)[i]
def kuz_column(refs, r):
    pitch = int(64 * r.uniform(1.0, 1.25)); col = np.zeros((pitch * len(refs), 64), np.uint8)
    for j, ref in enumerate(refs):
        sz = int(64 * r.uniform(0.8, 1.0)); im = cv2.resize(kuz_img64(ref), (sz, sz), interpolation=cv2.INTER_AREA)
        y = min(max(0, j * pitch + (pitch - sz) // 2 + int(r.integers(-3, 4))), col.shape[0] - sz)
        x = min(max(0, (64 - sz) // 2 + int(r.integers(-3, 4))), 64 - sz)
        col[y:y + sz, x:x + sz] = np.maximum(col[y:y + sz, x:x + sz], im)
    return to_strip(col)

def len_probs(frac):           # 段階学習: 最初は1〜2字の列を多く、だんだん3〜4字を増やす
    for until, p in V7_CURRICULUM:
        if frac < until: return p
    return V7_CURRICULUM[-1][1]
def make_batch(gs, bs, steps):
    r = np.random.default_rng(SEED + 1000 + gs)                    # ステップごとに決まった乱数(途中から再開しても同じ)
    Ls = r.choice(np.arange(1, MAX_CHARS + 1), size=bs, p=len_probs(gs / steps)); is_k = r.random(bs) < V7_KUZ_P
    imgs, labs = [], []
    for L, k_ in zip(Ls, is_k):
        if k_:
            refs = [kuz_refs[j] for j in r.integers(len(kuz_refs), size=L)]
            imgs.append(kuz_column(refs, r)); labs.append(''.join(kuz_label(x) for x in refs))
        else:
            pool_ = syn_by_len[L] if len(syn_by_len[L]) else np.arange(len(syn_tr_labels))
            i = pool_[r.integers(len(pool_))]; imgs.append(syn_tr_strips[i]); labs.append(syn_tr_labels[i])
    return np.stack(imgs), labs

# くずし字のテスト(1字、学習に使っていない画像)を帯の形式に
rT = np.random.default_rng(SEED + 5)
test_sets = {'Kkanji(くずし字漢字)': (np.stack([kuz_column([('kk', int(kk_te[i]))], rT) for i in ev_kk]), [kk_labels[kk_te[i]] for i in ev_kk]),
             'K49(くずし字ひらがな)': (np.stack([kuz_column([('te', int(k49_te[i]))], rT) for i in ev_k49]), [k49_te_labels[k49_te[i]] for i in ev_k49])}
# 見本: 学習の帯(上: 1〜2字が多い最初 / 下: 終わりごろ)
b0, l0 = make_batch(0, 8, 100); b1, l1 = make_batch(99, 8, 100)
cv2.imwrite(f'{RESULT_DIR}/B_train_strip_samples.png', np.vstack([np.vstack([im, np.full((3, V7_W), 255, np.uint8)]) for im in list(b0) + list(b1)]))
print('学習の帯の見本 →', f'{RESULT_DIR}/B_train_strip_samples.png', l0, l1)

# ---------- [セル 11] ----------
# ===== 9. 案B(v10)の学習(v9 の続き、合成石碑 80万本): くずし字の列(その場でつなぐ)+ 合成石碑の列(刻線)。2,000ステップごとに評価・保存(途中から再開できる) =====
import shutil
codec = LabelCodec(TOK[MID])
CK_PATH = f'{RESULT_DIR}/model_strip_v10.pt'
def build_v7():
    """v9: 出発点(V9_INIT)の最終モデルから続ける。中身で探し、無ければ止める。
    'v8' = gen_ver 2 の印がある正しい v8 / 'v7' = model_strip_v7.pt(印なし。名前に v8 を含むものは失敗した v8 の可能性があるので使わない)"""
    torch.manual_seed(SEED); m = build_model(MID)[0]
    cands = []
    for h in sorted(set(gin('*.pt'))):
        if '/working/' in h: continue
        try: ck = torch.load(h, map_location='cpu', weights_only=False)
        except Exception as e: print('  読めない:', h, e); continue
        nm = os.path.basename(h)
        print(f"  Input の重み: {h} / パッチ {ck.get('patch')} / step {ck.get('step')} / gen_ver {ck.get('gen_ver')} / init {ck.get('init')}")
        ok = ck.get('patch') == list(V7_PATCH) and ((ck.get('gen_ver') == 3) or
                                                   False)
        if ok: cands.append((ck.get('step') or 0, h, ck))
        else: del ck
    assert cands, 'v9 の重み(model_strip_v9.pt、gen_ver 3 の印つき)が Input にありません'
    step0, h0, ck = max(cands, key=lambda c: c[0])
    assert step0 >= 16000, f'{h0} は step {step0} で学習が途中です。最終結果(step 16000)を使ってください'
    m.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()}); print('出発点(v9):', h0, '/ step', step0); return m
def save_v7(model, step):
    torch.save({'state_dict': {k: v.half() for k, v in model.state_dict().items()}, 'hf_id': MID, 'max_text_tokens': MAX_TEXT_TOKENS,
                'step': step, 'image': [V7_H, V7_W], 'patch': list(V7_PATCH), 'gen_ver': 4, 'init': 'v9'}, CK_PATH)

curve = []
def checkpoint(model, step):
    c = {'step': step}
    for k in ['楷書', 'くずし字', '混在']:
        ii = np.where(SEL[k])[0]
        c[f'cer_{k}'] = cer(read_cols(model, codec, [TESTS[k][i][0] for i in ii], 'stroke'), [TESTS[k][i][1] for i in ii])
    c['cer_きれいな列・楷書'] = cer(read_cols(model, codec, clean_te_gray, 'stroke'), clean_te_labels)
    if '楷書・影あり' in TESTS:
        ii = np.where(SEL['楷書・影あり'])[0]
        c['cer_楷書・影あり'] = cer(read_cols(model, codec, [TESTS['楷書・影あり'][i][0] for i in ii], 'stroke'), [TESTS['楷書・影あり'][i][1] for i in ii])   # v6の誤り(前処理の不一致)を修正
    kk_x, kk_y = test_sets['Kkanji(くずし字漢字)']
    c['kkanji_1000'] = exact(predict(model, codec, kk_x[:1000]), kk_y[:1000])
    curve.append(c)
    print('  ◆ step', step, ' '.join(f'{k} {v:.3f}' for k, v in c.items() if k != 'step'), flush=True)
    save_v7(model, step); json.dump(curve, open(f'{RESULT_DIR}/B_curve.json', 'w'), ensure_ascii=False, indent=1)

m = build_v7(); start = 0
if not os.path.exists(CK_PATH) and RESUME_V7:        # 前回の出力を Input に追加した場合(Kaggle)はそこから
    prev_ = [h for h in gin('model_strip_v10.pt') if h != CK_PATH]
    if prev_:
        shutil.copy(prev_[0], CK_PATH)
        cv_ = os.path.join(os.path.dirname(prev_[0]), 'B_curve.json')
        if os.path.exists(cv_): shutil.copy(cv_, f'{RESULT_DIR}/B_curve.json')
if os.path.exists(CK_PATH) and RESUME_V7:            # 前回の途中から再開
    ck = torch.load(CK_PATH, map_location='cpu')
    if ck.get('patch') == list(V7_PATCH) and ck.get('gen_ver') == 4 and ck.get('init') == 'v9':
        m.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()}); start = int(ck['step'])
        if os.path.exists(f'{RESULT_DIR}/B_curve.json'): curve = json.load(open(f'{RESULT_DIR}/B_curve.json'))
        print(f'途中から再開します: step {start}')
if start == 0: checkpoint(m, 0)
steps, bs = V7_STEPS, V7_BS; t0 = time.time(); log = []
new = [p for n, p in m.named_parameters() if n.startswith(('patch.', 'wpe.'))]
old = [p for n, p in m.named_parameters() if not n.startswith(('patch.', 'wpe.'))]
opt = torch.optim.AdamW([{'params': new, 'lr': V7_LR_NEW}, {'params': old, 'lr': V7_LR}], weight_decay=0.01)
bases = [V7_LR_NEW, V7_LR]
scaler = torch.amp.GradScaler('cuda'); m.train()
for gs in range(start, steps):
    f_ = min(1, (gs - start + 1) / V7_WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, gs / steps)))   # ウォームアップ + コサイン減衰
    for g_, b_ in zip(opt.param_groups, bases): g_['lr'] = b_ * f_
    x_u8, labs = make_batch(gs, bs, steps)
    x = to_pixels(augment(x_u8) if AUGMENT else x_u8)
    lab, lmask = codec.batch(labs); lab, lmask = lab.to(dev), lmask.to(dev)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = m(x, lab, lmask)                       # 教師強制(元のDTrOCRと同じ)
    loss, acc = loss_and_acc(logits, lab, lmask)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    if gs % 250 == 0 or gs == steps - 1:
        log.append({'step': gs, 'loss': loss.item(), 'token_acc': acc.item(), 'len_probs': list(len_probs(gs / steps))})
        print(f'  [v10] step {gs}/{steps} loss {loss.item():.3f} acc {acc.item():.3f} ({time.time()-t0:.0f}s)', flush=True)
    if (gs + 1) % CKPT_EVERY == 0 or gs == steps - 1:
        del logits, loss; torch.cuda.empty_cache(); checkpoint(m, gs + 1)
del opt
models = {'帯v10': m}
json.dump({'帯v10': {'log': log, 'train_time_s': round(time.time() - t0), 'steps': steps, 'start': start}},
          open(f'{RESULT_DIR}/B_train_logs.json', 'w'), ensure_ascii=False, indent=1)

# ---------- [セル 12] ----------
# ===== 10. 案B(v7)の評価: 列の読み取り(文字誤り率CER・全文一致)。楷書/くずし字/混在、漢字/かな、前処理の比較 + 案Aとの比較 =====
import pandas as pd, matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
is_kana = lambda t: all(0x3041 <= ord(c) <= 0x30FA for c in t)
rows = []; preds_store = {}
def add(test, mode, subset, preds, labels):
    rows.append({'model': mname, 'test': test, 'preprocess': mode, 'subset': subset, 'n': len(labels),
                 'cer': cer(preds, labels) if labels else float('nan'), 'exact': exact(preds, labels) if labels else float('nan'),
                 'char_acc': 1 - cer(preds, labels) if labels else float('nan')})
for mname, model in models.items():
    for k, (imgs, labels) in test_sets.items():
        add(k, '-', 'all', predict(model, codec, imgs), labels)
    for k, items in TESTS.items():
        grays = [x[0] for x in items]; labs = [x[1] for x in items]; sl = SEL[k]
        modes = ['stroke'] if k.startswith('きれいな列') else (['none', 'clahe', 'stroke'] if k in ('楷書', 'くずし字', '混在') else ['stroke'])
        for mode in modes:                                # 前処理: なし / CLAHE(ポスター2.2) / 刻線の取り出し(追加)
            p = read_cols(model, codec, grays, mode); preds_store[(k, mode)] = p
            for subset, msk in [('selected', sl), ('all', np.ones_like(sl)), ('rejected', ~sl)]:
                ii = np.where(msk)[0]
                if len(ii): add(k, mode, subset, [p[i] for i in ii], [labs[i] for i in ii])
            if mode == 'stroke':
                for nm, cond in [('かなのみ', lambda t: is_kana(t)), ('漢字を含む', lambda t: not is_kana(t))]:
                    ii = [i for i in np.where(sl)[0] if cond(labs[i])]
                    if ii: add(f'{k}[{nm}]', mode, 'selected', [p[i] for i in ii], [labs[i] for i in ii])
                if k in ('楷書', 'くずし字', '混在'):
                    sty = np.array([x[2] for x in items])
                    for s_ in sorted(set(sty)):
                        ii = np.where(sl & (sty == s_))[0]
                        if len(ii): add(f'{k}[{s_}]', mode, 'selected', [p[i] for i in ii], [labs[i] for i in ii])
                    nlen = np.array([len(t) for t in labs])
                    for L in range(1, MAX_CHARS + 1):
                        ii = np.where(sl & (nlen == L))[0]
                        if len(ii): add(f'{k}[{L}文字]', mode, 'selected', [p[i] for i in ii], [labs[i] for i in ii])
df = pd.DataFrame(rows); df.to_csv(f'{RESULT_DIR}/B_results.csv', index=False)
pd.set_option('display.width', 240)
display(df[df.test.str.startswith('K')][['test', 'n', 'exact']].round(3))
display(df[df.test.isin(['楷書', 'くずし字', '混在']) & (df.subset == 'selected')].pivot_table(index='test', columns='preprocess', values='cer').round(3))
display(df[df.test.str.contains('かなのみ|漢字を含む')][['test', 'preprocess', 'n', 'cer', 'exact']].round(3))
display(df[(df.subset != 'rejected') & ~df.test.str.startswith('K') & ~df.test.str.contains(r'\[')][['test', 'preprocess', 'subset', 'n', 'cer', 'exact']].round(3))
preds_best = preds_store[('楷書', 'stroke')]

# 図: 文字の正解率(=1-CER)。選別済み・刻線の取り出し
fig, ax = plt.subplots(figsize=(11, 3.8))
items_ = [('楷書', 'none', 'Regular\n(no preprocessing)'), ('楷書', 'clahe', 'Regular\n(CLAHE)'), ('楷書', 'stroke', 'Regular\n(stroke)'),
          ('くずし字', 'stroke', 'Cursive\n(stroke)'), ('混在', 'stroke', 'Mixed\n(stroke)'), ('楷書・筆文字', 'stroke', 'Regular, brush\nfonts (stroke)'),
          ('きれいな列・楷書', 'stroke', 'Clean\nregular'), ('きれいな列・くずし字', 'stroke', 'Clean\ncursive')]
def ca(t, m_):
    d = df[(df.test == t) & (df.preprocess == m_) & (df.subset == ('all' if t.startswith('きれいな列') else 'selected'))]
    return float(d.char_acc.values[0]) * 100 if len(d) else 0.0
v = [ca(t, m_) for t, m_, _ in items_]
cols_ = ['#8a8984', '#8a8984', '#1baf7a', '#1baf7a', '#1baf7a', '#1baf7a', '#2a78d6', '#2a78d6']
ax.bar(range(len(items_)), v, 0.6, color=cols_, zorder=2)
for i, vv in enumerate(v): ax.text(i, vv + 1.5, f'{vv:.0f}', ha='center', fontsize=11)
ax.set_xticks(range(len(items_)), [x[2] for x in items_], fontsize=10); ax.set_ylim(0, 105); ax.set_ylabel('Character accuracy (%)\n= 1 - CER')
ax.yaxis.grid(True, color='#e4e3df', zorder=0); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/B_fig_column_results.png', dpi=300); plt.show()

# 学習曲線
cv = pd.DataFrame(curve)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for col, lbl, c in [('cer_楷書', 'Regular (stroke)', '#1baf7a'), ('cer_くずし字', 'Cursive (stroke)', '#e34948'), ('cer_混在', 'Mixed (stroke)', '#f0a000'),
                    ('cer_きれいな列・楷書', 'Clean regular', '#2a78d6')]:
    if col in cv: ax.plot(cv.step, cv[col] * 100, marker='o', color=c, label=lbl)
ax.plot(cv.step, (1 - cv.kkanji_1000) * 100, marker='o', color='#8a8984', label='Kuzushiji kanji (1 char), error')
ax.set_xlabel('Training steps'); ax.set_ylabel('CER / error (%)'); ax.set_ylim(0, 100); ax.yaxis.grid(True, color='#e4e3df'); ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/B_fig_learning_curve.png', dpi=300); plt.show()

# 読み取り例(選別済み・刻線): 楷書 / くずし字 / 混在 から各6本
fig, axes = plt.subplots(6, 3, figsize=(12, 7))
for j, k in enumerate(['楷書', 'くずし字', '混在']):
    p = preds_store[(k, 'stroke')]
    for a, i in zip(axes[:, j], np.where(SEL[k])[0][:6]):
        a.imshow(to_strip(stroke_map_rect(TESTS[k][i][0], cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)), cmap='gray'); a.set_xticks([]); a.set_yticks([])
        ok = p[i] == TESTS[k][i][1]
        a.set_title(f'{k} 正解 {TESTS[k][i][1]} / 読み {p[i] or "∅"}', fontsize=9, color='#0b0b0b' if ok else '#e34948')
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/B_fig_column_examples.png', dpi=200); plt.show()

# --- 案A と 案B の比較(同じ合成石碑のテスト、選別済み。きれいな列は全部) ---
cmp_rows = []
for k in A_SETS:
    sub = 'all' if k.startswith('きれいな列') else 'selected'
    a1 = dfA[(dfA.test == k) & (dfA.split == '自動で1字ずつ') & (dfA.subset == sub)]
    a2 = dfA[(dfA.test == k) & (dfA.split == '正しい字数で等分') & (dfA.subset == sub)]
    b = df[(df.test == k) & (df.preprocess == 'stroke') & (df.subset == sub)]
    cmp_rows.append({'test': k, 'subset': sub,
                     'A_自動で1字ずつ_CER': float(a1.cer.values[0]) if len(a1) else None, 'A_自動で1字ずつ_全文一致': float(a1.exact.values[0]) if len(a1) else None,
                     'A_正しい字数で等分_CER': float(a2.cer.values[0]) if len(a2) else None,
                     'B_列v7_CER': float(b.cer.values[0]) if len(b) else None, 'B_列v7_全文一致': float(b.exact.values[0]) if len(b) else None})
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(f'{RESULT_DIR}/compare_A_B.csv', index=False, encoding='utf-8-sig')
display(cmp.round(3))
v6_ref = {'楷書': 0.9455, 'くずし字': 0.91875, '混在': 0.9480, '楷書・筆文字': 0.9305}     # v6(32×128)の結果(参考)
ks = ['楷書', 'くずし字', '混在', '楷書・筆文字']; ci = cmp.set_index('test')
fig, ax = plt.subplots(figsize=(10, 3.8)); xx = np.arange(len(ks)); w_ = 0.2
for j, (lbl, vals, c) in enumerate([('v6 column (32x128)', [v6_ref[k] for k in ks], '#8a8984'),
                                     ('A: auto split + 1-char model', [ci.loc[k, 'A_自動で1字ずつ_CER'] for k in ks], '#2a78d6'),
                                     ('A: ideal split (upper bound)', [ci.loc[k, 'A_正しい字数で等分_CER'] for k in ks], '#9cc0ee'),
                                     ('B: column v7 (64x256)', [ci.loc[k, 'B_列v7_CER'] for k in ks], '#1baf7a')]):
    vals = [max(0.0, 1 - v) * 100 if v is not None and v == v else 0 for v in vals]
    ax.bar(xx + (j - 1.5) * w_, vals, w_, color=c, label=lbl, zorder=2)
ax.set_xticks(xx, ['Regular', 'Cursive', 'Mixed', 'Regular, brush']); ax.set_ylabel('Character accuracy (%)\n= 1 - CER'); ax.set_ylim(0, 100)
ax.yaxis.grid(True, color='#e4e3df', zorder=0); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, ncol=2)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/fig_compare_A_B.png', dpi=300); plt.show()

# ---------- [セル 13] ----------
# ===== 11. 案B(v7): 本物の石碑を列ごとに読む + 一致の点数(読めている可能性の推定。正解の代わりではない) =====
from realread import find_stele_columns, match_score, assemble_transcript
from sklearn.metrics import roc_auc_score
from PIL import Image as PImage, ImageDraw as PDraw, ImageFont as PFont
model = models['帯v10']
# 見本(refs_for)は案Aと同じ(学習用フォント + くずし字データの学習用画像)

# (1) 合成石碑(楷書・くずし字・混在、選別済み)で、一致の点数が「読めているか」をどれだけ見分けられるか確かめ、しきい値を決める
cal, calc = [], []
for k in ['楷書', 'くずし字', '混在']:
    p = preds_store[(k, 'stroke')]
    for i in np.where(SEL[k])[0]:
        pr, lb = p[i], TESTS[k][i][1]
        sc, per = match_score(TESTS[k][i][0], pr, refs_for, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)
        cal.append({'set': k, 'pred': pr, 'label': lb, 'score': sc, 'correct': pr == lb, 'cer': cer([pr], [lb])})
        if len(pr) == len(lb):                     # 字数が合うときは1字ずつも確かめる
            calc += [{'set': k, 'score': s_, 'correct': a == b} for a, b, s_ in zip(pr, lb, per)]
cal = pd.DataFrame(cal); calc = pd.DataFrame(calc)
def thr_for(d, prec):
    for t in np.sort(d.score.unique()):
        s_ = d[d.score >= t]
        if len(s_) >= 10 and s_.correct.mean() >= prec: return float(t)
    return float('inf')
auc = roc_auc_score(cal.correct, cal.score) if cal.correct.nunique() == 2 else float('nan')
auc_c = roc_auc_score(calc.correct, calc.score) if len(calc) and calc.correct.nunique() == 2 else float('nan')
T_HIGH, T_MID = thr_for(cal, 0.8), thr_for(cal, 0.5)
T_CHAR = thr_for(calc, 0.5) if len(calc) else T_MID             # 全文の［字?］の印に使う(1字の点数)
print(f'一致の点数で「全文正解」を見分ける力 AUC {auc:.3f} / 1字ごと AUC {auc_c:.3f}')
print(f'  高(≥{T_HIGH:.3f}: 全文正解80%以上) / 中(≥{T_MID:.3f}: 50%以上) / 1字の印(<{T_CHAR:.3f})')
for name_, t in [('高', T_HIGH), ('中以上', T_MID)]:
    for k in ['楷書', 'くずし字', '混在']:
        d = cal[cal.set == k]; s_ = d[d.score >= t]
        print(f'  {name_}・{k}: 合成石碑の{len(s_) / max(1, len(d)):.0%}が該当、その全文正解率 {s_.correct.mean() if len(s_) else float("nan"):.0%}')
cal.to_csv(f'{RESULT_DIR}/B_match_score_calibration.csv', index=False)
json.dump({'auc_exact': auc, 'auc_char': auc_c, 't_high': T_HIGH, 't_mid': T_MID, 't_char': T_CHAR, 'n': len(cal), 'n_char': len(calc)},
          open(f'{RESULT_DIR}/B_match_score_calibration.json', 'w'), indent=1)
def level(sc): return '高' if sc >= T_HIGH else ('中' if sc >= T_MID else '低')

# (2) 本物の石碑写真(Crop+CLAHE済み)を、人手なしで列に分け、4字分ずつ読む
os.makedirs(f'{RESULT_DIR}/B_real_chunks', exist_ok=True); os.makedirs(f'{RESULT_DIR}/B_real_overlays', exist_ok=True)
jp_font = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc') + glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
real_rows = []
t0 = time.time()
for p in STELE_PHOTOS:
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE); name = os.path.basename(p)
    chunks = find_stele_columns(g, max_chars=MAX_CHARS)
    if not chunks: real_rows.append({'photo': name, 'col': None, 'chunk': None, 'reading': '', 'match_score': None, 'estimate': '列が見つからない'}); continue
    crops = [g[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]] for c in chunks]
    strips = np.stack([to_strip(stroke_map_rect(c_, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)) for c_ in crops])
    preds, confs = predict_conf(model, codec, strips)
    vis = PImage.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)); dr = PDraw.Draw(vis)
    fsz = max(14, g.shape[1] // 45); fnt = PFont.truetype(jp_font[0], fsz) if jp_font else None
    for c, crop, pr, cf in zip(chunks, crops, preds, confs):
        sc, per = match_score(crop, pr, refs_for, cell=CELL, k=STROKE_K, clean=STROKE_CLEAN)
        lv = level(sc) if pr else '低'
        fn = f"{name[:-4]}_c{c['col']:02d}_{c['chunk']:02d}.png"; cv2.imwrite(f'{RESULT_DIR}/B_real_chunks/{fn}', crop)
        real_rows.append({'photo': name, 'col': c['col'], 'chunk': c['chunk'], 'box': c['box'], 'n_est': c['n_est'], 'column_kind': c['kind'], 'column_quality': c['quality'],
                          'reading': pr, 'confidence': round(float(cf), 3), 'match_score': round(sc, 3), 'per_char_score': per,
                          'estimate': lv, 'image': f'B_real_chunks/{fn}'})
        x0, y0, x1, y1 = c['box']; col_ = {'高': (27, 175, 122), '中': (240, 160, 0), '低': (160, 160, 160)}[lv]
        dr.rectangle([x0, y0, x1, y1], outline=col_, width=max(2, g.shape[1] // 300))
        if fnt and pr: dr.text((x1 + 3, y0), '\n'.join(pr), fill=col_, font=fnt)   # 縦書きで横に表示
    vis.save(f'{RESULT_DIR}/B_real_overlays/{name}')
dr_ = pd.DataFrame(real_rows); dr_.to_csv(f'{RESULT_DIR}/B_real_stele_readings.csv', index=False, encoding='utf-8-sig')
print(f'本物の石碑 {len(STELE_PHOTOS)}枚 → 読んだかたまり {int(dr_.reading.astype(bool).sum())} 個 ({time.time()-t0:.0f}s)')
display(dr_.estimate.value_counts())
display(dr_[dr_.estimate == '高'][['photo', 'col', 'chunk', 'reading', 'match_score', 'confidence']].head(40))
# (3) 碑ごとの全文(右の列から上→下。1字の点数が低い字は［字?］、列の区切りは「／」)。推定「低」のかたまりは除く
tr_rows = []
for name, d in dr_[dr_.col.notna()].groupby('photo'):
    rs = [r for r in d.to_dict('records') if r['estimate'] != '低']
    full = assemble_transcript(rs, T_CHAR)
    n_ch = sum(len(r['reading']) for r in rs); n_ok = sum(1 for r in rs for s_ in (r['per_char_score'] or []) if s_ >= T_CHAR)
    tr_rows.append({'photo': name, 'transcript': full, 'n_chars': n_ch, 'n_chars_confident': n_ok,
                    'n_chunks_high': int((d.estimate == '高').sum()), 'n_chunks_mid': int((d.estimate == '中').sum()), 'n_chunks_low': int((d.estimate == '低').sum())})
tr_df = pd.DataFrame(tr_rows).sort_values('n_chunks_high', ascending=False)
tr_df.to_csv(f'{RESULT_DIR}/B_real_stele_transcripts.csv', index=False, encoding='utf-8-sig')
display(tr_df.head(20))
print('※ 全文・「推定」は合成石碑で決めた目安です。本物の正解ではありません。専門家に確認してもらう候補選び・分析に使います。')

# ---------- [セル 14] ----------
# ===== 12. 結果をまとめて保存 =====
summary = {'synthetic': stats_syn, 'A_results': rowsA, 'A_calibration': {'auc': auc, 'by_level_heldout': cal_check},
           'B_results': rows, 'compare_A_B': cmp_rows, 'B_curve': curve}
json.dump(summary, open(f'{RESULT_DIR}/summary.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(sorted(os.listdir(RESULT_DIR)))
import shutil
shutil.make_archive('/kaggle/working/results', 'zip', RESULT_DIR)
print('→ 右側の Output から results.zip をダウンロードしてください(A_ = 案A、B_ = 案B、compare_A_B = 比較)')
