# Research experiment scripts

These 11 Python files record separate [Kaggle experiments](../../docs/reproduction.md). The numbers indicate research stages. Running 01 through 11 in sequence will not reproduce the study.

The exports omit embedded module cells. Scripts 02–11 still reference source strings such as `SYNTH_SRC`. Adding [dtrocr/](../../dtrocr/) to the import path alone will leave those variables undefined. Some setup commands are commented out, while others run through `subprocess`. For a runnable example, start with the [CPU notebook](../../examples/Preprocessing.ipynb).

| Script | Experiment |
|---|---|
| [01_kuzushiji_decoder_comparison_v2.py](01_kuzushiji_decoder_comparison_v2.py) | Preliminary Japanese decoder comparison |
| [02_single_char_v4.py](02_single_char_v4.py) | Single-character OCR with additional examples per character and noise removal |
| [03_column_v7_planA_planB.py](03_column_v7_planA_planB.py) | Compare automatic splitting and single-character OCR with 64 × 256 column recognition |
| [04_prep_v8_log_stroke_shadow.py](04_prep_v8_log_stroke_shadow.py) | Log-intensity stroke extraction and shadowed synthetic data preparation |
| [05_train_v8.py](05_train_v8.py) | Train the shadow-aware model using 200,000 synthetic columns |
| [06_prep_v10_training_columns.py](06_prep_v10_training_columns.py) | Generate 400,000 additional columns to combine with the 400,000 from v9 |
| [07_train_v10.py](07_train_v10.py) | Continue GPT-2 training on the 800,000-column dataset |
| [08_train_qwen_and_gpt2.py](08_train_qwen_and_gpt2.py) | Compare GPT-2 and Qwen2.5 at matched training steps |
| [09_train_gpt2_lr1e4.py](09_train_gpt2_lr1e4.py) | Compare GPT-2 at learning rate 1e-4 |
| [10_eval_real_steles_v10.py](10_eval_real_steles_v10.py) | Evaluate the continued-training GPT-2 on real photographs |
| [11_eval_real_steles_qwen.py](11_eval_real_steles_qwen.py) | Evaluate Qwen2.5 on real photographs |

## Reading the experiment records

The original workflow notes for scripts 08–11 mention Claude for reviewing logs or results. Those handoffs are separate from the computations. The scripts write local archives. For scoring, the evaluators read the supplied transcription and compute edit distance and in-order matches in Python.

## How the later experiments connect

Scripts 07–09 use both `syn_train_v9` and `syn_train_v10`, each with a `.npz` image array and a `.json` metadata file. Script 06 produces the v10 pair. The [v9 notebooks](../../notebooks/README.md) cover preparation and training. Both full data pairs and the trained checkpoints are excluded. The original runs also use [stone images, fonts and Kuzushiji data](../../data/README.md).

| Goal | Scripts and additional inputs |
|---|---|
| Continue GPT-2 training | 07 starts from `model_strip_v9.pt` (`gen_ver=3`, at least 16,000 steps) and saves `model_strip_v10.pt`. |
| Compare decoders | 08 and 09 start separate training runs without the v9 OCR checkpoint. See the [synthetic scores](../../examples/reports/decoder_compare_table.csv). |
| Score real photos | 10 uses the GPT-2 v10 checkpoint from 07 for the reported run. Check for `gen_ver=4` in the selected checkpoint. For Qwen, 11 uses `model_strip_qwen_trial.pt` from 08. Both need photographs and a CSV or Excel sheet with `photo` and `truth` for scoring. |

The [Qwen group-filtering and reading-order results](../../examples/reports/real_photos_qwen_detection_variants.csv) come from a [separate notebook](../../notebooks/stele_real_eval_qwen_detect_kaggle_1212.ipynb) with [detect_plus.py](../../dtrocr/detect_plus.py). Script 11 covers the earlier comparison.

[Core modules](../../dtrocr/README.md) · [Results](../../examples/reports/README.md)
