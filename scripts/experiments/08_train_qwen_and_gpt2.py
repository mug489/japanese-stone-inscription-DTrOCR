# Qwen2.5-0.5B と GPT-2(lr 5e-5)を同じ条件で 16,000ステップ
# Original Kaggle notebook; exported cells.
# セルを順に並べたもの。!pip などのシェルコマンドは「pass  # !pip ...」の形でコメントにしてある(手で実行する)。
# 部品(synth.py / segment.py / realread.py / rawprep.py)を埋め込んだセルは省略。中身は dtrocr/ にある。
# 実際に動かすときは、元の .ipynb を Kaggle で開くのが確実(パスや Input の設定が入っている)。

# # Qwen2.5 と GPT-2 の比較(Kaggle・GPU): デコーダを Qwen2.5-0.5B に替えて、v10 と同じ 16,000ステップ学習(11/22 版)
# ## ねらい
# - ポスターの日程にある「Qwen2.5 decoder」
# - Qwen2.5-0.5B と GPT-2(rinna、今までと同じ)を、**どちらも一から**(石碑の学習なし)同じデータ・同じ 16,000ステップ(v10 と同じ量)で学習して比べる → 差がデコーダの違いだと言える
# - データは v10 と同じ(合成石碑 80万本 + くずし字)。テストも v8〜v10 と全く同じ
# - v10 は v7〜v10 と学習を重ねたモデルなので、v10 とは直接比べない。見るのは **Qwen と GPT-2 の差**
# 
# ## Input に追加するもの(v10 と同じ。重みは不要)
# 1. **stele_synth_inputs**(元の石碑写真 60枚)、**kuzushiji-data**
# 2. **v9-prep-result**(syn_train_v9、kk_raw64.npy)と **v10 の前処理の Output**(syn_train_v10)
# 
# 設定: GPU T4 x2、INTERNET On(Qwen2.5 をダウンロードする)→ Save & Run All。**合計 約25時間 → 3回に分けて実行**
# - 1回の実行は 10.5時間で自動的に保存して止まる(Kaggle の上限 12時間の前)
# - 続きの実行: 右の **Input → Add Input → Your Work → このノートブック(の Output)** を追加 → もう一度 Save & Run All。保存したところから続く
# - 順番: Qwen(約20時間)→ GPT-2(約4.5時間)→ 最後の評価。全部終わると「全部の学習が終わりました」と出る
# - 最初の数分で「ノートブックの版: Qwen 16,000ステップ・11/22 版」「石碑写真 60 枚」「学習用の列: 800000本」と出ることを確認
# - Qwen の学習が始まって 20ステップで「全体の見込み時間」が出る
# - 毎回の終わりに Output の **results_qwen_trial.zip**(数百KB)ができる。途中でも渡してもらえれば伸び方を確認できる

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

# ---- Qwen の試し(11/22) ----
QWEN_MID = 'Qwen/Qwen2.5-0.5B'   # 試すデコーダ(一番小さい Qwen2.5。GPT-2 small の約4倍の大きさ)
TRIAL_STEPS = 16_000             # 学習ステップ数(v10 と同じ。Qwen・GPT-2 とも同じ)
TRIAL_BS = 64                    # 1ステップの帯の数(v10 と同じ)。メモリが足りなければ自動で半分ずつに分けて計算する
TRIAL_LR, TRIAL_LR_NEW = 5e-5, 1e-3   # デコーダ部分 / 画像パッチ・位置(v7 で一から学習したときと同じ)
TRIAL_WARMUP = 200
TRIAL_CKPT = 2_000               # 何ステップごとに途中評価・保存するか
TIME_LIMIT_H = 10.5              # Kaggle の1回は最大12時間。これを過ぎたら保存して止める → Output を Input に入れて再実行すると続きから
import time; T_START = time.time()
RUN_GPT2_REF = True              # 同じ条件の GPT-2 も一から 16,000ステップ学習して比べる(約4.5時間)
GEN_STEPS = 15                   # 読み取りで出すトークン数の上限(Qwen はめずらしい漢字が 2〜3 トークンになるため 12 → 15)
EVAL_BS = 128
V7_KUZ_P = 0.5
V7_CURRICULUM = [(0.25, (0.5, 0.3, 0.15, 0.05)), (0.5, (0.3, 0.3, 0.2, 0.2)), (1.0, (0.25, 0.25, 0.25, 0.25))]   # 一から学習するので v7 と同じ段階学習
V10_REF = {'楷書': 0.811, 'くずし字': 0.486, '混在': 0.616, 'Kkanji(くずし字漢字)': 0.844, 'K49(くずし字ひらがな)': 0.930}   # 参考: v10(条件が違う)
print('ノートブックの版: Qwen 16,000ステップ・11/25 版(途中結果は一番先のものを使う)')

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
# ===== 8. 学習用の列(v10 と同じ 80万本)とくずし字の列: 列を読むモデルの準備。入力を 64×256 に広げ(1字 64×64)、パッチ 8×8(1字あたり 64トークン)にする =====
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

# ---------- [セル 10] ----------
# ===== Q1. Qwen2.5 をデコーダにした DTrOCR =====
# 画像パッチ(8×8)→ 線形の埋め込み + 学習する位置の埋め込み → Qwen2.5 の層(事前学習済み)→ 字のトークン
# GPT-2 版と同じく「画像のトークンの後ろに文字のトークンを並べ、因果マスクで1字ずつ出す」(元の DTrOCR と同じ使い方)
from transformers import AutoModelForCausalLM
TOKQ = AutoTokenizer.from_pretrained(QWEN_MID)
class QwenCodec(LabelCodec):
    """Qwen には bos が無いので <|im_start|> を始まりの印に使う。終わり = <|endoftext|>"""
    def __init__(self, tok):
        self.tok, self.L = tok, MAX_TEXT_TOKENS
        self.bos = tok.convert_tokens_to_ids('<|im_start|>'); self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.eos
        assert isinstance(self.bos, int) and isinstance(self.eos, int) and self.bos != self.eos, (self.bos, self.eos)
        self.cache = {}
    def ids_of(self, ch): return self.tok(ch, add_special_tokens=False)['input_ids']
codec_q = QwenCodec(TOKQ); codec_g = LabelCodec(TOK[MID])
# 1字あたりのトークン数(Qwen はめずらしい漢字が複数トークン)。列が 16 トークンに入らない分を数える
_nt = {c: len(codec_q.ids_of(c)) for c in set(''.join(syn_tr_labels)) | set(kk_labels) | set(k49_tr_labels)}
_over = sum(1 for t in syn_tr_labels if sum(_nt[c] for c in t) + 2 > MAX_TEXT_TOKENS)
print('Qwen: 1字のトークン数', dict(Counter(_nt.values())), f'/ 16トークンに入らない学習の列 {_over}本({_over / len(syn_tr_labels):.2%})')
print('GPT-2: 1字のトークン数', dict(Counter(len(codec_g.ids_of(c)) for c in _nt)))
print('例:', {c: (codec_q.ids_of(c), TOKQ.decode(codec_q.ids_of(c))) for c in '記念碑之ゑ'})

class QwenOCR(nn.Module):
    def __init__(self, mid):
        super().__init__()
        lm = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32, attn_implementation='sdpa')
        self.body, self.head = lm.model, lm.lm_head          # lm_head は単語の埋め込みと同じ重み(共有)
        self.body.config.use_cache = False
        d = lm.config.hidden_size; self.n_patch = N_PATCH
        self.patch = nn.Conv2d(3, d, kernel_size=V7_PATCH, stride=V7_PATCH)   # 名前が patch. / wpe. の重みは大きい学習率(GPT-2 版と同じ)
        self.wpe = nn.Embedding(N_PATCH, d)                   # 画像の位置(Qwen の RoPE に加えて、2次元の場所を覚えさせる)
        s = float(self.body.embed_tokens.weight.std())        # 単語の埋め込みと同じくらいの大きさで始める
        nn.init.normal_(self.patch.weight, std=s / math.sqrt(3 * V7_PATCH[0] * V7_PATCH[1])); nn.init.zeros_(self.patch.bias)
        nn.init.normal_(self.wpe.weight, std=s)
        self.body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})   # メモリ節約(学習のときだけ)
        print(f'Qwen: 層 {lm.config.num_hidden_layers} / 幅 {d} / 語彙 {lm.config.vocab_size} / 重み {sum(p.numel() for p in self.parameters()) / 1e6:.0f}M')
    def forward(self, pixels, input_ids, input_mask):
        B = pixels.shape[0]
        p = self.patch(pixels).flatten(2).transpose(1, 2) + self.wpe.weight[None]
        x = torch.cat([p, self.body.embed_tokens(input_ids)], 1)
        am = torch.cat([torch.ones(B, self.n_patch, dtype=torch.long, device=x.device), input_mask.long()], 1)
        h = self.body(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state
        return self.head(h[:, self.n_patch:])                # 文字の位置だけ出力 (B, L, V)

def predict(model, codec, imgs, bs=None): return generate(model, codec, imgs, bs or EVAL_BS, steps=GEN_STEPS)[0]
def predict_conf(model, codec, imgs, bs=None): return generate(model, codec, imgs, bs or EVAL_BS, steps=GEN_STEPS)

# ---------- [セル 11] ----------
# ===== Q2. 学習(Qwen → GPT-2 の順)。同じデータの順番・同じステップ数。500ステップごとに評価・保存 =====
import shutil
def curve_point(model, codec, step):
    c = {'step': step}
    for k in ['楷書', 'くずし字', '混在']:
        ii = np.where(SEL[k])[0]
        c[f'cer_{k}'] = cer(read_cols(model, codec, [TESTS[k][i][0] for i in ii], 'stroke'), [TESTS[k][i][1] for i in ii])
    c['cer_きれいな列・楷書'] = cer(read_cols(model, codec, clean_te_gray, 'stroke'), clean_te_labels)
    kk_x, kk_y = test_sets['Kkanji(くずし字漢字)']
    c['kkanji_1000'] = exact(predict(model, codec, kk_x[:1000]), kk_y[:1000])
    return c

def train_trial(name, make_model, codec, ck_path):
    torch.manual_seed(SEED); m = make_model().to(dev); start, curve, info = 0, [], {'micro': TRIAL_BS, 'time_s': 0.0}
    prev_ = [h for h in gin(os.path.basename(ck_path)) if h != ck_path]   # 前回の Output を Input に入れたらそこから
    if not os.path.exists(ck_path) and prev_:   # 前回の Output が複数あっても、一番先まで進んだもの(step が最大)を使う
        steps_ = []
        for h in prev_:
            try: st_ = int(torch.load(h, map_location='cpu', weights_only=False).get('step', 0))
            except Exception as e: print('  読めない:', h, e); continue
            print(f'  Input の途中結果: {h} / step {st_}'); steps_.append((st_, h))
        if steps_:
            st_, h = max(steps_); shutil.copy(h, ck_path); print(f'  → これを使います: {h} (step {st_})')
            import gc; gc.collect()
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        m.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()}); start, curve, info = ck['step'], ck['curve'], ck['info']
        print(f'{name}: 途中から再開 step {start}')
    def save(step):
        torch.save({'state_dict': {k: v.half() for k, v in m.state_dict().items()}, 'hf_id': QWEN_MID if name == 'Qwen2.5-0.5B' else MID,
                    'step': step, 'curve': curve, 'info': info, 'image': [V7_H, V7_W], 'patch': list(V7_PATCH), 'gen_ver': 'trial-1122'}, ck_path)
    if start == 0:
        t_ = time.time(); curve.append(curve_point(m, codec, 0)); print(f'  ◆ {name} step 0', {k: round(v, 3) for k, v in curve[-1].items()}, f'(評価 {time.time() - t_:.0f}s)')
    new = [p for n, p in m.named_parameters() if n.startswith(('patch.', 'wpe.'))]
    old = [p for n, p in m.named_parameters() if not n.startswith(('patch.', 'wpe.'))]
    opt = torch.optim.AdamW([{'params': new, 'lr': TRIAL_LR_NEW}, {'params': old, 'lr': TRIAL_LR}], weight_decay=0.01)
    bases = [TRIAL_LR_NEW, TRIAL_LR]; scaler = torch.amp.GradScaler('cuda'); m.train()
    steps, bs = TRIAL_STEPS, TRIAL_BS; t0 = time.time(); t_seg = time.time(); torch.cuda.reset_peak_memory_stats()
    gs = start
    while gs < steps:
        if time.time() - T_START > TIME_LIMIT_H * 3600:     # 時間切れの前に保存して止める
            info['time_s'] += time.time() - t_seg; save(gs); print(f'  ⏸ {name}: 時間切れが近いので step {gs} で保存して止めます。Output を Input に入れて再実行すると続きから'); break
        f_ = min(1, (gs - start + 1) / TRIAL_WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, gs / steps)))
        for g_, b_ in zip(opt.param_groups, bases): g_['lr'] = b_ * f_
        x_u8, labs = make_batch(gs, bs, steps)
        x = to_pixels(augment(x_u8) if AUGMENT else x_u8)
        lab, lmask = codec.batch(labs); lab, lmask = lab.to(dev), lmask.to(dev)
        mb = info['micro']
        try:
            opt.zero_grad(set_to_none=True); tot, tacc = 0.0, 0.0
            for s in range(0, bs, mb):
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = m(x[s:s + mb], lab[s:s + mb], lmask[s:s + mb])
                loss, acc = loss_and_acc(logits, lab[s:s + mb], lmask[s:s + mb])
                w = len(x[s:s + mb]) / bs; scaler.scale(loss * w).backward(); tot += loss.item() * w; tacc += acc.item() * w
                del logits, loss
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            assert mb > 8, 'メモリが足りません'
            info['micro'] = mb // 2; print(f'  メモリが足りないので {mb} → {mb // 2} 本ずつに分けて計算します(結果は同じ)'); continue
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        info['bad'] = 0 if math.isfinite(tot) else info.get('bad', 0) + 1
        if info['bad']: print(f'  注意: step {gs} の loss が {tot}(fp16 のあふれ)')
        assert info['bad'] < 20, 'fp16 の計算があふれ続けています。ここまでのログを Claude に渡してください'
        if gs - start == 19:
            sp = (time.time() - t0) / 20
            print(f'  {name}: 1ステップ {sp:.2f}秒 → 学習だけで残り約 {sp * (steps - gs) / 60:.0f}分(途中評価は別)/ GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB', flush=True)
        if gs % 100 == 0 or gs == steps - 1:
            print(f'  [{name}] step {gs}/{steps} loss {tot:.3f} acc {tacc:.3f} ({time.time()-t0:.0f}s)', flush=True)
        gs += 1
        if gs % TRIAL_CKPT == 0 or gs == steps:
            info['time_s'] += time.time() - t_seg; info['sec_per_step'] = info['time_s'] / gs; info['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.empty_cache(); t_ = time.time()
            curve.append(curve_point(m, codec, gs)); print(f'  ◆ {name} step {gs}', {k: round(v, 3) for k, v in curve[-1].items()}, f'(評価 {time.time() - t_:.0f}s)', flush=True)
            save(gs); t_seg = time.time()
    del opt; torch.cuda.empty_cache()
    return m, curve, info, gs >= steps

RUNS = {}; ALL_DONE = False
m_q, cq, iq, done_q = train_trial('Qwen2.5-0.5B', lambda: QwenOCR(QWEN_MID), codec_q, f'{RESULT_DIR}/model_strip_qwen_trial.pt')
RUNS['Qwen2.5-0.5B'] = (m_q, codec_q, cq, iq); ALL_DONE = done_q
if RUN_GPT2_REF and done_q:
    m_q.cpu(); torch.cuda.empty_cache()
    m_g, cg, ig, done_g = train_trial('GPT-2(rinna)', lambda: build_model(MID)[0], codec_g, f'{RESULT_DIR}/model_strip_gpt2_trial.pt')
    RUNS['GPT-2(rinna)'] = (m_g, codec_g, cg, ig); ALL_DONE = done_g
print('全部の学習が終わりました → 最後の評価へ' if ALL_DONE else '⏸ まだ続きがあります。この Output を Input に追加して、もう一度 Save & Run All してください(最後の評価は終わったときに行います)')
json.dump({k: {'curve': v[2], 'info': v[3]} for k, v in RUNS.items()}, open(f'{RESULT_DIR}/trial_curves.json', 'w'), ensure_ascii=False, indent=1)

# ---------- [セル 12] ----------
# ===== Q3. 最後の評価(v10 と同じテスト)・図・保存。学習が途中なら途中経過だけ保存 =====
import pandas as pd, matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
rows = []; examples = {}
for name, (model, codec, curve, info) in (RUNS.items() if ALL_DONE else []):
    model.to(dev).eval(); t_ = time.time()
    for k, (imgs, labels) in test_sets.items():
        p = predict(model, codec, imgs); rows.append({'model': name, 'test': k, 'n': len(labels), 'char_acc': float(np.mean([a == b for a, b in zip(p, labels)])), 'exact': float(np.mean([a == b for a, b in zip(p, labels)]))})
    for k in ['楷書', 'くずし字', '混在', '楷書・筆文字', '楷書・影あり', 'くずし字・影あり', 'きれいな列・楷書', 'きれいな列・くずし字']:
        ii = np.where(SEL[k])[0]; labs = [TESTS[k][i][1] for i in ii]
        p = read_cols(model, codec, [TESTS[k][i][0] for i in ii], 'stroke')
        rows.append({'model': name, 'test': k, 'n': len(labs), 'char_acc': 1 - cer(p, labs), 'exact': exact(p, labs)})
        if k in ('楷書', 'くずし字'): examples[f'{name}|{k}'] = [{'truth': a, 'pred': b} for a, b in list(zip(labs, p))[:30]]
    rows.append({'model': name, 'test': '学習の速さ(秒/ステップ)', 'n': TRIAL_STEPS, 'char_acc': info.get('sec_per_step'), 'exact': info.get('peak_gb')})
    print(f'{name}: 評価 {time.time() - t_:.0f}s'); model.cpu(); torch.cuda.empty_cache()
for k, v in V10_REF.items(): rows.append({'model': '参考: v10(7万ステップ以上)', 'test': k, 'n': None, 'char_acc': v, 'exact': None})
df = pd.DataFrame(rows, columns=['model', 'test', 'n', 'char_acc', 'exact']); df.to_csv(f'{RESULT_DIR}/trial_results.csv', index=False, encoding='utf-8-sig')
json.dump(examples, open(f'{RESULT_DIR}/trial_examples.json', 'w'), ensure_ascii=False, indent=1)
pd.set_option('display.width', 240)
if ALL_DONE: display(df.pivot_table(index='test', columns='model', values='char_acc', sort=False).round(3))

# 図: 左 = 学習の伸び(楷書・くずし字の1字の正解率)、右 = 最後の結果
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
col = {'Qwen2.5-0.5B': '#d6662a', 'GPT-2(rinna)': '#2a78d6'}
for name, (_, _, curve, _) in RUNS.items():
    st = [c['step'] for c in curve]
    ax[0].plot(st, [100 * max(0, 1 - c['cer_楷書']) for c in curve], '-o', color=col[name], label=f'{name} Regular')
    ax[0].plot(st, [100 * max(0, 1 - c['cer_くずし字']) for c in curve], '--s', color=col[name], label=f'{name} Cursive')
ax[0].set_xlabel('Training step'); ax[0].set_ylabel('Character accuracy (%)'); ax[0].set_ylim(0, 100); ax[0].legend(fontsize=9); ax[0].yaxis.grid(True, color='#e4e3df')
tests_ = ['楷書', 'くずし字', '混在', 'Kkanji(くずし字漢字)', 'K49(くずし字ひらがな)']; lab_ = ['Regular', 'Cursive', 'Mixed', 'Kuzushiji\nkanji', 'Kuzushiji\nhiragana']
w = 0.8 / len(RUNS)
for j, name in enumerate(RUNS if ALL_DONE else []):
    v = [100 * float(df[(df.model == name) & (df.test == t)].char_acc.iloc[0]) for t in tests_]
    ax[1].bar(np.arange(len(tests_)) + (j - (len(RUNS) - 1) / 2) * w, v, w, color=col[name], label=name, zorder=2)
    for i, vv in enumerate(v): ax[1].text(i + (j - (len(RUNS) - 1) / 2) * w, vv + 1, f'{vv:.0f}', ha='center', fontsize=9)
ax[1].set_xticks(range(len(tests_)), lab_); ax[1].set_ylim(0, 105); ax[1].legend(fontsize=9); ax[1].yaxis.grid(True, color='#e4e3df', zorder=0)
ax[1].set_title(f'After {TRIAL_STEPS} steps from scratch (same data)', fontsize=11)
plt.tight_layout(); plt.savefig(f'{RESULT_DIR}/fig_qwen_trial.png', dpi=200); plt.show()

# 保存: 結果だけの小さな zip(重みは入れない。重みは Output の model_strip_*_trial.pt)
import zipfile
with zipfile.ZipFile('/kaggle/working/results_qwen_trial.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(RESULT_DIR)):
        if f.endswith(('.csv', '.json', '.png')) and f != 'B_train_strip_samples.png': z.write(f'{RESULT_DIR}/{f}', f)
print('→ Output の results_qwen_trial.zip を Claude に渡してください' + ('' if ALL_DONE else '(途中経過。続きを実行してください)') + ':', zipfile.ZipFile('/kaggle/working/results_qwen_trial.zip').namelist())
