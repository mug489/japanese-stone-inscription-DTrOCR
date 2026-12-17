# Repository file guide / ファイル構成と内容

このページは研究リポジトリに掲載されている各ファイルの案内です。ファイル名をクリックすると実物を確認できます。

**主な実験環境はKaggle GPU（NVIDIA T4）です。** 学習・主要OCR評価はKaggle、合成データ生成・前処理・予備検証はCPU、Macでの実写真評価は補助実験として区別しています。[Kaggleでの実験の流れ](reproduction.md)

## 目的別に読む

| 目的 | 最初に開くファイル |
|---|---|
| 研究全体を理解する | [研究の全体像](overview-ja.md) → [研究手法](method.md) |
| モデルと列検出の違いを知る | [実験識別子の対応](experiment-guide.md) |
| 実験結果を見る | [実験結果](../examples/reports/README.md) |
| 実装を確認する | [研究コード](../dtrocr/README.md) |
| 自分で前処理を試す | [実行例](../examples/Preprocessing.ipynb) |
| テスト画像・正解データを探す | [テストデータ案内](../data/test/README.md) |

**区別して読むもの：** `data/test/` はOCRの入力データの案内、`examples/reports/` は過去の研究実験の結果、`tests/` はPythonコードの動作確認です。これらは別の役割を持ちます。

## ルート：研究の入口・実行環境

| ファイル | 内容・役割 |
|---|---|
| [`README.md`](../README.md) | 研究目的、処理フロー、比較手法、主要成果、実行方法、謝辞・参考文献。最初に読む。 |
| [`CITATION.cff`](../CITATION.cff) | 研究リポジトリを引用するための題名・著者識別子・URL。 |
| [`requirements.txt`](../requirements.txt) | 前処理の実行例に必要なNumPy、OpenCV、Matplotlib、Jupyter。 |
| [`requirements-preprocessing.txt`](../requirements-preprocessing.txt) | 前処理だけに必要なNumPyとOpenCV。 |
| [`requirements-research.txt`](../requirements-research.txt) | 学習・評価に使用するPyTorch、Transformersなどの依存ライブラリ一覧。 |
| [`.gitignore`](../.gitignore) | 生成物、モデル重み、環境ファイル、私的データなどをGitの追跡から除外する設定。 |

## docs/：研究内容を理解するための資料

| ファイル | 内容・役割 |
|---|---|
| [`docs/README.md`](../docs/README.md) | 日本語研究資料の目次とおすすめの閲覧順。 |
| [`docs/overview-ja.md`](../docs/overview-ja.md) | 研究背景、先行研究との違い、写真から文字列までの流れ、成果と限界。 |
| [`docs/method.md`](../docs/method.md) | 石碑切り出し、刻線抽出、合成データ生成、列検出、DTrOCRの仕組み。 |
| [`docs/history.md`](../docs/history.md) | 1字認識から列認識・大規模合成学習・Qwen比較までの変更内容と結果。 |
| [`docs/experiment-guide.md`](../docs/experiment-guide.md) | 元の実験IDと具体的なモデル名・列検出方式の対応。1字と最大4字、全出力と高確信度などの条件も説明。 |
| [`docs/evaluation.md`](../docs/evaluation.md) | CER、完全一致率、LCS再現率・適合率などの評価指標と比較上の注意。 |
| [`docs/reproduction.md`](../docs/reproduction.md) | データ準備から学習・評価までの実行順序、環境、現状の再現制約。 |
| [`docs/publication-notes.md`](../docs/publication-notes.md) | 公開範囲、元コードと追加コードの区別、権利確認・未公開資産について。 |
| [`docs/file-guide.md`](../docs/file-guide.md) | この一覧。各フォルダとファイルの役割・閲覧方法を説明。 |

## dtrocr/：画像処理と認識モデルの実装

| ファイル | 内容・役割 |
|---|---|
| [`dtrocr/README.md`](../dtrocr/README.md) | 各モジュールの担当処理と実装の公開状況。 |
| [`dtrocr/__init__.py`](../dtrocr/__init__.py) | Pythonパッケージの初期化用ファイル。 |
| [`dtrocr/rawprep.py`](../dtrocr/rawprep.py) | カラー写真から石碑領域を切り出し、灰色化・CLAHEで明暗を調整。 |
| [`dtrocr/segment.py`](../dtrocr/segment.py) | 刻線の強調、二値化、投影法による列と1文字の候補検出。 |
| [`dtrocr/synth.py`](../dtrocr/synth.py) | 石の質感・文字を組み合わせた合成画像生成、刻線抽出、OCR入力帯への整形。 |
| [`dtrocr/realread.py`](../dtrocr/realread.py) | 実写真の列検出、認識単位の切り出しと読み順の処理。 |
| [`dtrocr/model.py`](../dtrocr/model.py) | GPT-2とQwen2.5を使用する画像パッチ入力型OCRのモデル定義と損失計算。学習済み重みではない。 |

## examples/：実行例・評価プログラム

| ファイル | 内容・役割 |
|---|---|
| [`examples/README.md`](../examples/README.md) | 公開済み実行例、学習・評価スクリプトへのリンク、未公開の元ノートブック一覧。 |
| [`examples/Preprocessing.ipynb`](../examples/Preprocessing.ipynb) | 生成した幾何学模様を使って切り出し・CLAHE・投影法による検出を試すCPU用ノートブック。OCR精度を評価するものではない。 |
| [`examples/mac_eval/README.md`](../examples/mac_eval/README.md) | 補助実験であるMacでの実写真評価に必要な依存関係、入力、実行方法と制約。 |
| [`examples/mac_eval/detector.py`](../examples/mac_eval/detector.py) | 元のマルチスケール法、周辺密度フィルタと候補追加、その対数刻線版を比較する検出処理。 |
| [`examples/mac_eval/projection_detector.py`](../examples/mac_eval/projection_detector.py) | 投影法、対数刻線、列内の空白分割による検出方式。 |
| [`examples/mac_eval/ocr.py`](../examples/mac_eval/ocr.py) | GPT-2の学習済み重みを読み込み、画像から文字列を生成する推論処理。 |
| [`examples/mac_eval/evaluate.py`](../examples/mac_eval/evaluate.py) | 写真と正解ラベルを読み込み、マルチスケール系の3方式を評価してCER・LCSなどを計算する実行コード。 |
| [`examples/mac_eval/evaluate_projection.py`](../examples/mac_eval/evaluate_projection.py) | 投影法系の3方式を評価する実行コード。 |
| [`examples/mac_eval/requirements.txt`](../examples/mac_eval/requirements.txt) | Macでの評価に必要なPythonライブラリ。 |

## examples/reports/：実行済み実験の数値とグラフ

| ファイル | 内容・役割 |
|---|---|
| [`examples/reports/README.md`](../examples/reports/README.md) | 主要結果の読み方、比較条件、考察と詳細CSVへのリンク。 |
| [`examples/reports/decoder_compare_table.csv`](../examples/reports/decoder_compare_table.csv) | 同じ16,000ステップで学習したGPT-2とQwen2.5の合成列・くずし字評価の比較。 |
| [`examples/reports/column_progress.csv`](../examples/reports/column_progress.csv) | 32×128入力から大型入力・影対応・80万合成列までの改良段階別スコア。 |
| [`examples/reports/qwen_learning_curve_run2.csv`](../examples/reports/qwen_learning_curve_run2.csv) | Qwenの別の継続実行における学習ステップ別評価値。最終比較表とは別の実行。 |
| [`examples/reports/A_calibration.json`](../examples/reports/A_calibration.json) | 自動分割・1字認識方式の合成文字2,396字に対する確信度校正結果。 |
| [`examples/reports/cpu_detection_dry_run.csv`](../examples/reports/cpu_detection_dry_run.csv) | 25枚での文字候補数の予備比較。正しい位置の検出数やOCR精度ではない。 |
| [`examples/reports/real_stele_overview.csv`](../examples/reports/real_stele_overview.csv) | 実写真32枚・正解4,569字での継続学習GPT-2とQwenの全出力比較の概要。 |
| [`examples/reports/real_scores_summary.csv`](../examples/reports/real_scores_summary.csv) | Qwenによる実写真評価の24条件の集計。検出方式、1字／かたまり、全出力／高確信度ごとの結果。 |
| [`examples/reports/real_photos_gpt2_six_detectors.csv`](../examples/reports/real_photos_gpt2_six_detectors.csv) | GPT-2のMac評価における検出6方式×認識・出力条件の24条件。文字数、CER、LCS、F1、処理時間など。 |
| [`examples/reports/real_photos_qwen_detection_variants.csv`](../examples/reports/real_photos_qwen_detection_variants.csv) | Qwenの文字充填率、列群フィルタ、読み順補正などを比較した32条件。 |
| [`examples/reports/figures/README.md`](../examples/reports/figures/README.md) | 掲載グラフの元データと評価条件。 |
| [`examples/reports/figures/decoder_comparison.svg`](../examples/reports/figures/decoder_comparison.svg) | GPT-2とQwenの合成楷書・くずし字・混在スコアを比較する棒グラフ。 |

## data/：データセットの説明・テスト入力の配置

| ファイル | 内容・役割 |
|---|---|
| [`data/README.md`](../data/README.md) | 学習・評価データの種類、利用目的、分割方針、公開状況の総覧。 |
| [`data/kuzushiji/README.md`](../data/kuzushiji/README.md) | Kuzushiji-KanjiとKuzushiji-49の公式入手先、利用条件。 |
| [`data/synthetic/README.md`](../data/synthetic/README.md) | 石碑を模した合成列の生成条件と20万・40万・80万列のデータ規模。 |
| [`data/real_steles/README.md`](../data/real_steles/README.md) | 実石碑32枚と正解碑文の概要・未公開状況。 |
| [`data/test/README.md`](../data/test/README.md) | 実写真・合成列・くずし字テストの構成と画像・ラベルの配置方法。 |
| [`data/test/real_steles_summary.csv`](../data/test/real_steles_summary.csv) | 実写真の文字種別の枚数と正解文字数。 |
| [`data/test/real_steles_input_types.csv`](../data/test/real_steles_input_types.csv) | 元写真とCLAHE済み画像の内訳・正解文字数。 |
| [`data/test/real_steles_manifest_template.csv`](../data/test/real_steles_manifest_template.csv) | 写真名・文字種・正解文・画像パスなどの列名だけを含むCSVひな形。正解文の実データではない。 |

## scripts/：主にKaggleで使用した実験コード

| ファイル | 内容・役割 |
|---|---|
| [`scripts/preprocess_image.py`](../scripts/preprocess_image.py) | 任意の写真1枚を読み込み、石碑切り出しとCLAHE済み画像を保存するCLI。 |
| [`scripts/experiments/README.md`](../scripts/experiments/README.md) | 元Kaggleノートブックから書き出した11本のコードの実験目的と実行上の注意。 |
| [`scripts/experiments/01_kuzushiji_decoder_comparison_v2.py`](../scripts/experiments/01_kuzushiji_decoder_comparison_v2.py) | 日本語デコーダの予備比較実験。 |
| [`scripts/experiments/02_single_char_v4.py`](../scripts/experiments/02_single_char_v4.py) | 文字ごとの学習画像を増やし、ノイズ除去を行った1字認識実験。 |
| [`scripts/experiments/03_column_v7_planA_planB.py`](../scripts/experiments/03_column_v7_planA_planB.py) | 自動分割・1字認識と64×256入力による列認識を比較する実験。 |
| [`scripts/experiments/04_prep_v8_log_stroke_shadow.py`](../scripts/experiments/04_prep_v8_log_stroke_shadow.py) | 対数輝度による刻線抽出・影付き合成データの準備と検証。 |
| [`scripts/experiments/05_train_v8.py`](../scripts/experiments/05_train_v8.py) | 影に対応した20万合成列の学習実験。 |
| [`scripts/experiments/06_prep_v10_training_columns.py`](../scripts/experiments/06_prep_v10_training_columns.py) | 80万合成列の学習データ準備。 |
| [`scripts/experiments/07_train_v10.py`](../scripts/experiments/07_train_v10.py) | 80万合成列まで継続学習するGPT-2の実験。 |
| [`scripts/experiments/08_train_qwen_and_gpt2.py`](../scripts/experiments/08_train_qwen_and_gpt2.py) | 同じ学習ステップ数でQwen2.5とGPT-2を比較する実験。 |
| [`scripts/experiments/09_train_gpt2_lr1e4.py`](../scripts/experiments/09_train_gpt2_lr1e4.py) | GPT-2の学習率を1e-4にした比較実験。 |
| [`scripts/experiments/10_eval_real_steles_v10.py`](../scripts/experiments/10_eval_real_steles_v10.py) | 継続学習GPT-2による実石碑評価。 |
| [`scripts/experiments/11_eval_real_steles_qwen.py`](../scripts/experiments/11_eval_real_steles_qwen.py) | Qwen2.5による実石碑評価。 |

## tests/：プログラムの簡易動作テスト

| ファイル | 内容・役割 |
|---|---|
| [`tests/README.md`](../tests/README.md) | CPU簡易テストの実行方法。 |
| [`tests/test_preprocessing.py`](../tests/test_preprocessing.py) | 灰色画像生成、連続区間検出、刻線マップの形状・数値を確認する単体テスト。研究のOCR評価とは別。 |

## 旧フォルダ：移動先への案内のみ

| ファイル | 内容・役割 |
|---|---|
| [`src/README.md`](../src/README.md) | 旧ソースコードの移動先dtrocr/へのリンク。 |
| [`notebooks/README.md`](../notebooks/README.md) | 旧ノートブック案内からexamples/へのリンク。 |
| [`results/README.md`](../results/README.md) | 旧結果フォルダからexamples/reports/へのリンク。 |

## 現在の公開範囲と再現性

- 実験結果のCSV・JSONは掲載済みで、学習を実行せずに読める。
- 実験Pythonコードは元ノートブックからの書き出しであり、全ファイルが単独で実行できることは保証しない。
- 元の学習・評価ノートブック、学習済み重み、実写真・正解碑文、合成テスト配列は未掲載。テストの集計やひな形は実データの代わりにならない。
- コード内の元実験IDは結果との照合のために残す。日付は案内に含めない。
