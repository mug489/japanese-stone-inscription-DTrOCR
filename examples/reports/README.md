# Experimental results

The chart shows how well two models read preselected synthetic columns. On a real photograph, the system must also find the text and reconstruct its reading order. See [how the scores work](../../docs/evaluation.md) and the [model and detector names](../../docs/experiment-guide.md).

![Decoder comparison](figures/decoder_comparison.svg)

| File | Contents |
|---|---|
| [decoder_compare_table.csv](decoder_compare_table.csv) | Matched 16,000-step decoder comparison |
| [real_scores_summary.csv](real_scores_summary.csv) | Qwen real-photo evaluation, 24 conditions; fractions rather than percentages, CER may exceed 1 |
| [real_stele_overview.csv](real_stele_overview.csv) | All-prediction comparison on 32 real photographs and 4,569 reference characters |
| [column_progress.csv](column_progress.csv) | Column-recognition results by development stage |
| [A_calibration.json](A_calibration.json) | Confidence calibration for 2,396 synthetic characters using automatic splitting and single-character recognition (Plan A) |
| [qwen_learning_curve_run2.csv](qwen_learning_curve_run2.csv) | Separate Qwen continued run, not the final comparison run |
| [cpu_detection_dry_run.csv](cpu_detection_dry_run.csv) | Preliminary CPU candidate counts |
| [real_photos_gpt2_six_detectors.csv](real_photos_gpt2_six_detectors.csv) | Supplementary Mac evaluation of six detector methods using trained GPT-2 |
| [real_photos_qwen_detection_variants.csv](real_photos_qwen_detection_variants.csv) | Qwen detector filtering and reading-order comparison |
| [figures/](figures/README.md) | Charts derived from aggregate results |

## Findings

After 16,000 steps, Qwen2.5 scored higher on all ten synthetic and Kuzushiji tests. Training took 4.65 seconds per step for Qwen and 0.92–1.13 seconds for GPT-2. Each condition in the final comparison used one run.

The [learning curve](qwen_learning_curve_run2.csv) comes from a separate Qwen run. It uses 1,000 Kuzushiji-Kanji samples, compared with 5,000 in the final test. The separate run scored 92.1% on regular script and 68.5% on cursive script. The final run scored 92.8% and 69.1%.

On real photographs, replacing the continued-training GPT-2 with Qwen increased predicted characters from 2,873 to 6,714, recall from 18.1% to 20.3%, and reduced precision from 28.9% to 13.8%. High-confidence regular-script chunks achieved 20.1% recall and approximately 71% precision.

## Preliminary CPU evaluation

For 25 resized photographs, estimated candidate counts capped by reference character count were 1,891 with 672 excess candidates at fill threshold 0.6, 1,982 with 744 excess at 0.3, and 1,591 with 319 excess after group filtering. These are count proxies, not spatially validated detections or OCR accuracy. This is separate from the OCR evaluations below.

## Supplementary real-photo detector comparison (Mac, continued-training GPT-2)

32 photographs, 4,569 reference characters, single-character recognition, all predictions. The same checkpoint was used across six detector methods.

| Detector | LCS matched characters | F1 |
|---|---:|---:|
| Original multi-scale detection | 831 | 22.33% |
| Stricter density filter and additional candidates (CPU17) | 801 | 21.44% |
| Above plus log-intensity stroke extraction (CPU21) | 746 | 19.97% |
| Projection | 85 | 3.53% |
| Projection plus log intensity | 114 | 4.67% |
| Projection plus gap splitting | 83 | 3.46% |

[All 24 conditions](real_photos_gpt2_six_detectors.csv). Better synthetic detection F1 does not necessarily improve real-photo OCR. Identical Mac and Kaggle evaluation inputs have not been confirmed.

## Qwen2.5 column filtering and reading order (Kaggle GPU)

32 photographs, 4,569 reference characters, single-character recognition, all predictions. No retraining.

| Configuration | LCS matched | Predicted characters | Recall | Precision |
|---|---:|---:|---:|---:|
| Original multi-scale detection | 928 | 6,714 | 20.31% | 13.82% |
| Relax fill threshold from 0.6 to 0.3 | 958 | 7,209 | 20.97% | 13.29% |
| Above plus small-group removal | 906 | 4,291 | 19.83% | 21.11% |
| Above plus vertical reading-order correction | 1,026 | 4,291 | 22.46% | 23.91% |

[All 32 conditions](real_photos_qwen_detection_variants.csv). With the character count fixed at 4,291, correcting the order raised the number of matches from 906 to 1,026. All four settings used the same model and photos.

## Limitations

The complete benchmark inputs, training logs and per-photo scores are unavailable. The GPT-2 model continued to 800,000 synthetic columns (original ID v10) is separate from the matched 16,000-step GPT-2 comparison.

Result table headers and descriptive labels are provided in English. Numeric results are unchanged. Original base experiment identifiers are retained; translated suffixes describe the corresponding detector settings. These aggregate tables are for inspection, not guaranteed drop-in replacements for the original Japanese-keyed experiment outputs.
