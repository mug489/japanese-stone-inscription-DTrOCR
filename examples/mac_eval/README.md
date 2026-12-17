# Supplementary real-photo evaluation on Mac / Apple Silicon

The primary research environment was Kaggle GPU, not Mac. These supplementary evaluation scripts compare six detectors using the already trained GPT-2 checkpoint (800,000 synthetic columns); GPU01 compares the multi-scale baseline, stricter density filtering with added candidates (CPU17), and its log-intensity variant (CPU21), while GPU02 evaluates projection-based variants. No retraining is involved. See [main Kaggle workflow](../../docs/reproduction.md).

Install requirements.txt in this directory. The scripts expect the original modules rawprep.py, synth.py, segment.py and realread.py in their import path. From the repository root:

```sh
python -m pip install -r examples/mac_eval/requirements.txt
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate.py --help
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate_projection.py --help
```

The original 32-photo manifest contains unpublished transcriptions and is deliberately excluded. Supply authorized photographs, manifest and checkpoints separately. See [aggregate results](../reports/real_photos_gpt2_six_detectors.csv). The evaluation has not been rerun as part of publication.

## File guide

- [detector.py](detector.py) — 元のマルチスケール法、周辺密度フィルタと候補追加、その対数刻線版を比較する検出処理。
- [projection_detector.py](projection_detector.py) — 投影法、対数刻線、列内の空白分割による検出方式。
- [ocr.py](ocr.py) — GPT-2の学習済み重みを読み込み、画像から文字列を生成する推論処理。
- [evaluate.py](evaluate.py) — 写真と正解ラベルを読み込み、マルチスケール系の3方式を評価してCER・LCSなどを計算する実行コード。
- [evaluate_projection.py](evaluate_projection.py) — 投影法系の3方式を評価する実行コード。
- [requirements.txt](requirements.txt) — Macでの評価に必要なPythonライブラリ。
