# Research experiment scripts

Python exports of the original Kaggle notebooks, the primary research environment, numbered by experimental stage. Model training and the main OCR evaluations were performed mainly with Kaggle NVIDIA T4 GPU acceleration; synthetic data preparation and preliminary image processing used CPU. Shell commands are commented out and embedded module cells are omitted in these exports. They are primarily source records, not guaranteed standalone CLI scripts. The original notebook is the preferred execution format. Setup and input datasets/checkpoints are required. See [Kaggle workflow](../../docs/reproduction.md).

| Script | Experiment |
|---|---|
| [01_kuzushiji_decoder_comparison_v2.py](01_kuzushiji_decoder_comparison_v2.py) | 日本語デコーダの予備比較実験。 |
| [02_single_char_v4.py](02_single_char_v4.py) | 文字ごとの学習画像を増やし、ノイズ除去を行った1字認識実験。 |
| [03_column_v7_planA_planB.py](03_column_v7_planA_planB.py) | 自動分割・1字認識と64×256入力による列認識を比較する実験。 |
| [04_prep_v8_log_stroke_shadow.py](04_prep_v8_log_stroke_shadow.py) | 対数輝度による刻線抽出・影付き合成データの準備と検証。 |
| [05_train_v8.py](05_train_v8.py) | 影に対応した20万合成列の学習実験。 |
| [06_prep_v10_training_columns.py](06_prep_v10_training_columns.py) | 80万合成列の学習データ準備。 |
| [07_train_v10.py](07_train_v10.py) | 80万合成列まで継続学習するGPT-2の実験。 |
| [08_train_qwen_and_gpt2.py](08_train_qwen_and_gpt2.py) | 同じ学習ステップ数でQwen2.5とGPT-2を比較する実験。 |
| [09_train_gpt2_lr1e4.py](09_train_gpt2_lr1e4.py) | GPT-2の学習率を1e-4にした比較実験。 |
| [10_eval_real_steles_v10.py](10_eval_real_steles_v10.py) | 継続学習GPT-2による実石碑評価。 |
| [11_eval_real_steles_qwen.py](11_eval_real_steles_qwen.py) | Qwen2.5による実石碑評価。 |

[Core modules](../../dtrocr/README.md) · [Results](../../examples/reports/README.md). Internal Kaggle identifiers and historical implementation comments may remain to preserve traceability; filenames and public report headings omit execution dates.
