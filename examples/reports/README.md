# Results and discussion

## Synthetic columns

| Script | Columns | GPT-2 score | Qwen2.5 score | Qwen exact match |
|---|---:|---:|---:|---:|
| Regular | 322 | 43.2% | 92.8% | 85.1% |
| Cursive | 333 | 26.2% | 69.1% | 45.9% |
| Mixed | 335 | 30.1% | 76.6% | 56.7% |

Each decoder trained for 16,000 steps. Character score is 1 − CER. Exact match counts entire columns read correctly. Learning rates were 1e-4 for GPT-2 and 5e-5 for Qwen.

GPT-2 scored 43.2% on regular script in the [decoder comparison](decoder_compare_table.csv). In the [development series](column_progress.csv), v10 inherited v9 weights and trained for another 16,000 steps on 800,000 columns. That longer training history yielded about 81%. We use 43.2% for the matched step comparison.

## Real photographs

The 31 newly labeled photos are excluded from these results. The [evaluation set](../../data/test/README.md) contains 26 regular and six mixed inscriptions with 4,569 reference characters. We retained all single-character predictions. Recall divides the number of in-order matches by the reference length. Precision divides it by the output length.

### Models

| Model | Detector | Output | Matches | Recall | Precision |
|---|---|---:|---:|---:|---:|
| GPT-2 (v10) | Multiscale (v2) | 2,873 | 831 | 18.1% | 28.9% |
| Qwen2.5 | Multiscale (v2) | 6,714 | 928 | 20.31% | 13.82% |

The [Mac repeat](real_photos_gpt2_six_detectors.csv) produced 2,874 GPT-2 characters with 831 matches. The cause of the one-character difference is unknown.

### Changing the Qwen2.5 detector

Each row adds one change while keeping the model fixed.

| Setting | Output | Matches | Recall | Precision |
|---|---:|---:|---:|---:|
| Multiscale (v2) | 6,714 | 928 | 20.31% | 13.82% |
| Lower minimum fill from 0.6 to 0.3 | 7,209 | 958 | 20.97% | 13.29% |
| Remove small groups | 4,291 | 906 | 19.83% | 21.11% |
| Correct reading order | 4,291 | 1,026 | 22.46% | 23.91% |

Correcting reading order added 120 matches after group filtering and 98 relative to the baseline. Most of the 4,569 reference characters still went unmatched.

## Experiment files

| File | Contents |
|---|---|
| [decoder_compare_table.csv](decoder_compare_table.csv) | Decoder comparison on columns and Kuzushiji |
| [column_progress.csv](column_progress.csv) | Model development |
| [qwen_learning_curve_run2.csv](qwen_learning_curve_run2.csv) | Separate Qwen continuation run |
| [real_stele_overview.csv](real_stele_overview.csv) | Real-photo model comparison |
| [real_scores_summary.csv](real_scores_summary.csv) | 24 Qwen conditions |
| [real_photos_qwen_detection_variants.csv](real_photos_qwen_detection_variants.csv) | 32 Qwen detection settings |
| [real_photos_gpt2_six_detectors.csv](real_photos_gpt2_six_detectors.csv) | Six detectors on Mac |
| [cpu_detection_dry_run.csv](cpu_detection_dry_run.csv) | Preliminary CPU candidate counts |
| [A_calibration.json](A_calibration.json) | Confidence calibration for automatic segmentation |

[Detailed results from the earlier release](https://github.com/mug489/japanese-stone-inscription-DTrOCR/blob/6d8599f9a28264d013eef712fc45e4cc69b71b8c/examples/reports/README.md)
