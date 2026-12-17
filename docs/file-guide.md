# Repository file guide

This index explains each published file. Click a filename to inspect it.

For software requirements and hardware, see the [reproduction guide](reproduction.md).

| Goal | Start here |
|---|---|
| Understand the research | [Overview](overview.md) and [method](method.md) |
| Understand model and detector names | [Experiment guide](experiment-guide.md) |
| Inspect recorded results | [Reports](../examples/reports/README.md) |
| Inspect implementation | [Core modules](../dtrocr/README.md) |
| Try preprocessing | [Notebook](../examples/Preprocessing.ipynb) |
| Find evaluation datasets | [Test data](../data/test/README.md) |

Test inputs (data/test/), research outputs (examples/reports/) and software tests (tests/) serve different purposes.

## Root: entry point and dependencies

| File | Contents |
|---|---|
| [`README.md`](../README.md) | Research objective, pipeline, methods, main results, execution environment and references. |
| [`CITATION.cff`](../CITATION.cff) | Citation metadata for this repository. |
| [`requirements.txt`](../requirements.txt) | Dependencies for the interactive preprocessing example. |
| [`requirements-preprocessing.txt`](../requirements-preprocessing.txt) | Minimal NumPy and OpenCV dependencies. |
| [`requirements-research.txt`](../requirements-research.txt) | Research dependencies including PyTorch and Transformers. |
| [`.gitignore`](../.gitignore) | Excludes generated outputs, checkpoints, private data and environment files. |

## docs/: research documentation

| File | Contents |
|---|---|
| [`docs/README.md`](../docs/README.md) | Documentation index and reading order. |
| [`docs/overview.md`](../docs/overview.md) | Background, differences from prior work, pipeline and findings. |
| [`docs/overview-ja.md`](../docs/overview-ja.md) | Illustrated Japanese introduction, results and common questions. |
| [`docs/method.md`](../docs/method.md) | Cropping, stroke extraction, synthetic data, detection and OCR. |
| [`docs/history.md`](../docs/history.md) | Model development and experimental results by stage. |
| [`docs/experiment-guide.md`](../docs/experiment-guide.md) | Descriptive model and detector names, original IDs and evaluation conditions. |
| [`docs/evaluation.md`](../docs/evaluation.md) | CER, exact match, LCS recall and precision, and limitations. |
| [`docs/reproduction.md`](../docs/reproduction.md) | Kaggle GPU workflow, environment and reproduction requirements. |
| [`docs/publication-notes.md`](../docs/publication-notes.md) | Publication scope and redistribution constraints. |
| [`docs/file-guide.md`](../docs/file-guide.md) | This complete file index. |

## dtrocr/: implementation

| File | Contents |
|---|---|
| [`dtrocr/README.md`](../dtrocr/README.md) | Module roles and availability. |
| [`dtrocr/__init__.py`](../dtrocr/__init__.py) | Package initialization. |
| [`dtrocr/rawprep.py`](../dtrocr/rawprep.py) | Monument cropping, grayscale conversion and CLAHE. |
| [`dtrocr/segment.py`](../dtrocr/segment.py) | Stroke extraction, binarization and projection-based character and column candidates. |
| [`dtrocr/synth.py`](../dtrocr/synth.py) | Synthetic stone rendering, stroke extraction and OCR strip formatting. |
| [`dtrocr/realread.py`](../dtrocr/realread.py) | Real-photo column detection and reading-unit extraction. |
| [`dtrocr/model.py`](../dtrocr/model.py) | GPT-2 and Qwen2.5 image-patch OCR model definitions and loss; not trained weights. |

## examples/: demonstrations and supplementary evaluation

| File | Contents |
|---|---|
| [`examples/README.md`](../examples/README.md) | Examples, Kaggle scripts and the notebook inventory. |
| [`examples/Preprocessing.ipynb`](../examples/Preprocessing.ipynb) | Compare candidate boxes on a known pattern and a real photograph. |
| [`examples/mac_eval/README.md`](../examples/mac_eval/README.md) | Supplementary Mac evaluation requirements, inputs and instructions. |
| [`examples/mac_eval/detector.py`](../examples/mac_eval/detector.py) | Multi-scale baseline, stricter density filtering and added candidates, and log-intensity variant. |
| [`examples/mac_eval/projection_detector.py`](../examples/mac_eval/projection_detector.py) | Projection-based variants including log intensity and gap splitting. |
| [`examples/mac_eval/ocr.py`](../examples/mac_eval/ocr.py) | Load trained GPT-2 weights and generate text. |
| [`examples/mac_eval/evaluate.py`](../examples/mac_eval/evaluate.py) | Evaluate three multi-scale detectors on real photos and calculate CER/LCS. |
| [`examples/mac_eval/evaluate_projection.py`](../examples/mac_eval/evaluate_projection.py) | Evaluate three projection-based detectors. |
| [`examples/mac_eval/requirements.txt`](../examples/mac_eval/requirements.txt) | Mac evaluation dependencies. |

## examples/reports/: recorded results

| File | Contents |
|---|---|
| [`examples/reports/README.md`](../examples/reports/README.md) | Main findings, comparison conditions and detailed result links. |
| [`examples/reports/decoder_compare_table.csv`](../examples/reports/decoder_compare_table.csv) | Matched 16,000-step decoder comparison on synthetic columns and Kuzushiji. |
| [`examples/reports/column_progress.csv`](../examples/reports/column_progress.csv) | Scores across column-recognition development stages. |
| [`examples/reports/qwen_learning_curve_run2.csv`](../examples/reports/qwen_learning_curve_run2.csv) | Separate Qwen run, scores by training step. |
| [`examples/reports/A_calibration.json`](../examples/reports/A_calibration.json) | Confidence calibration on 2,396 synthetic characters using automatic splitting. |
| [`examples/reports/cpu_detection_dry_run.csv`](../examples/reports/cpu_detection_dry_run.csv) | Preliminary count comparison on 25 photographs, not OCR accuracy. |
| [`examples/reports/real_stele_overview.csv`](../examples/reports/real_stele_overview.csv) | Overall GPT-2 and Qwen comparison on 32 photographs. |
| [`examples/reports/real_scores_summary.csv`](../examples/reports/real_scores_summary.csv) | 24 Qwen real-photo conditions. |
| [`examples/reports/real_photos_gpt2_six_detectors.csv`](../examples/reports/real_photos_gpt2_six_detectors.csv) | 24 conditions from six detector methods and recognition/output settings. |
| [`examples/reports/real_photos_qwen_detection_variants.csv`](../examples/reports/real_photos_qwen_detection_variants.csv) | 32 conditions covering fill threshold, group filtering and reading order. |
| [`examples/reports/figures/README.md`](../examples/reports/figures/README.md) | Chart sources and evaluation conditions. |
| [Reading order](../examples/reports/figures/reading_order.svg) | An eight-character illustration of how the order of detected regions affects the score. |
| [Real-photo matches](../examples/reports/figures/real_matches.svg) | In-order character matches across four detector settings on 32 photos. |
| [Detection example](../examples/reports/figures/detection_example.png) | Stroke strength, selected pixels and candidate boxes on photo 05346232. |
| [`examples/reports/figures/decoder_comparison.svg`](../examples/reports/figures/decoder_comparison.svg) | Bar chart of GPT-2 and Qwen synthetic-column scores. |

## data/: datasets and evaluation input layout

| File | Contents |
|---|---|
| [`data/README.md`](../data/README.md) | Dataset types, purpose, splitting and availability. |
| [`data/kuzushiji/README.md`](../data/kuzushiji/README.md) | Official sources and usage conditions for Kuzushiji-Kanji and K-49. |
| [`data/synthetic/README.md`](../data/synthetic/README.md) | Synthetic column generation and 200k, 400k and 800k dataset sizes. |
| [`data/real_steles/README.md`](../data/real_steles/README.md) | Real-photo test and reference transcription overview. |
| [`data/test/README.md`](../data/test/README.md) | Test dataset composition and image/label layout. |
| [`data/test/real_steles_summary.csv`](../data/test/real_steles_summary.csv) | Photo and reference-character counts by script. |
| [`data/test/real_steles_input_types.csv`](../data/test/real_steles_input_types.csv) | Raw versus CLAHE input counts. |
| [`data/test/real_steles_manifest_template.csv`](../data/test/real_steles_manifest_template.csv) | Empty manifest header, not actual reference text. |

## scripts/: original Kaggle experiment exports

| File | Contents |
|---|---|
| [`scripts/preprocess_image.py`](../scripts/preprocess_image.py) | Command-line cropping and CLAHE for a single photograph. |
| [`scripts/experiments/README.md`](../scripts/experiments/README.md) | Purpose and execution constraints of the 11 Python exports. |
| [`scripts/experiments/01_kuzushiji_decoder_comparison_v2.py`](../scripts/experiments/01_kuzushiji_decoder_comparison_v2.py) | Preliminary Japanese decoder comparison. |
| [`scripts/experiments/02_single_char_v4.py`](../scripts/experiments/02_single_char_v4.py) | Single-character OCR with additional examples per character and noise removal. |
| [`scripts/experiments/03_column_v7_planA_planB.py`](../scripts/experiments/03_column_v7_planA_planB.py) | Compare automatic splitting and single-character OCR with 64 × 256 column recognition. |
| [`scripts/experiments/04_prep_v8_log_stroke_shadow.py`](../scripts/experiments/04_prep_v8_log_stroke_shadow.py) | Log-intensity stroke extraction and shadowed synthetic data preparation. |
| [`scripts/experiments/05_train_v8.py`](../scripts/experiments/05_train_v8.py) | Train the shadow-aware model using 200,000 synthetic columns. |
| [`scripts/experiments/06_prep_v10_training_columns.py`](../scripts/experiments/06_prep_v10_training_columns.py) | Generate the second 400,000 columns of the 800,000-column training set. |
| [`scripts/experiments/07_train_v10.py`](../scripts/experiments/07_train_v10.py) | Continue GPT-2 training on the 800,000-column dataset. |
| [`scripts/experiments/08_train_qwen_and_gpt2.py`](../scripts/experiments/08_train_qwen_and_gpt2.py) | Compare GPT-2 and Qwen2.5 at matched training steps. |
| [`scripts/experiments/09_train_gpt2_lr1e4.py`](../scripts/experiments/09_train_gpt2_lr1e4.py) | Compare GPT-2 at learning rate 1e-4. |
| [`scripts/experiments/10_eval_real_steles_v10.py`](../scripts/experiments/10_eval_real_steles_v10.py) | Evaluate the continued-training GPT-2 on real photographs. |
| [`scripts/experiments/11_eval_real_steles_qwen.py`](../scripts/experiments/11_eval_real_steles_qwen.py) | Evaluate Qwen2.5 on real photographs. |

## tests/: software smoke tests

| File | Contents |
|---|---|
| [`tests/README.md`](../tests/README.md) | CPU smoke-test instructions. |
| [`tests/test_preprocessing.py`](../tests/test_preprocessing.py) | Tests grayscale output, contiguous runs, stroke-map shape and finite values; not OCR evaluation. |

## Published photographs, examples and notebooks

| File | Contents |
|---|---|
| [Photo index](../data/real_steles/index.md) | 67 source photos paired with 60 CLAHE images. |
| [transcriptions.csv](../data/real_steles/transcriptions.csv) | 60 rows, 25 with nonblank text. |
| [Additional transcriptions](../data/real_steles/transcriptions_additional.csv) | Seven labeled source photographs. |
| [Visual guide](../data/synthetic/README.md) | Source texture, masks, carving types, shadows, mixed scripts and OCR inputs. |
| [Demo files](../data/synthetic/demo/) | Eight model strips in demo.npz, demo.json labels and intermediate PNGs. |
| [synthetic_demo.py](../examples/synthetic_demo.py) | Generate labeled examples using a local Japanese font. |
| [detect_plus.py](../dtrocr/detect_plus.py) | Column grouping and reading order. |
| [Kaggle notebooks](../notebooks/README.md) | v9 synthesis, v9 training and Qwen detector evaluation. |

## Availability and reproducibility

Recorded CSV and JSON results can be read without training. Python exports may require original notebook setup and are not guaranteed standalone scripts. The [availability notes](publication-notes.md) distinguish the 60-photo release and illustrative samples from the full training and benchmark data.
