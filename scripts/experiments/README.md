# Research experiment scripts

Python exports of the original Kaggle notebooks, the primary research environment, numbered by experimental stage. Model training and the main OCR evaluations were performed mainly with Kaggle NVIDIA T4 GPU acceleration; synthetic data preparation and preliminary image processing used CPU. Shell commands are commented out and embedded module cells are omitted in these exports. They are primarily source records, not guaranteed standalone CLI scripts. The original notebook is the preferred execution format. Setup and input datasets/checkpoints are required. See [Kaggle workflow](../../docs/reproduction.md).

| Script | Experiment |
|---|---|
| [01_kuzushiji_decoder_comparison_v2.py](01_kuzushiji_decoder_comparison_v2.py) | Preliminary Japanese decoder comparison |
| [02_single_char_v4.py](02_single_char_v4.py) | Single-character OCR with additional examples per character and noise removal |
| [03_column_v7_planA_planB.py](03_column_v7_planA_planB.py) | Compare automatic splitting and single-character OCR with 64 × 256 column recognition |
| [04_prep_v8_log_stroke_shadow.py](04_prep_v8_log_stroke_shadow.py) | Log-intensity stroke extraction and shadowed synthetic data preparation |
| [05_train_v8.py](05_train_v8.py) | Train the shadow-aware model using 200,000 synthetic columns |
| [06_prep_v10_training_columns.py](06_prep_v10_training_columns.py) | Prepare 800,000 synthetic training columns |
| [07_train_v10.py](07_train_v10.py) | Continue GPT-2 training on the 800,000-column dataset |
| [08_train_qwen_and_gpt2.py](08_train_qwen_and_gpt2.py) | Compare GPT-2 and Qwen2.5 at matched training steps |
| [09_train_gpt2_lr1e4.py](09_train_gpt2_lr1e4.py) | Compare GPT-2 at learning rate 1e-4 |
| [10_eval_real_steles_v10.py](10_eval_real_steles_v10.py) | Evaluate the continued-training GPT-2 on real photographs |
| [11_eval_real_steles_qwen.py](11_eval_real_steles_qwen.py) | Evaluate Qwen2.5 on real photographs |

[Core modules](../../dtrocr/README.md) · [Results](../../examples/reports/README.md). Internal Kaggle identifiers and historical implementation comments may remain to preserve traceability; filenames and public report headings omit execution dates.
