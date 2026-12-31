# Results and discussion

## Thesis results

| Location in the thesis | Data | How to read the results |
|---|---|---|
| Figure 10(a) | [Cropped inputs](paired_16k/figure10a.csv) | Each row identifies the source file and test. “No stone” is clean regular script. “Kanji” uses exact matches. |
| Figure 10(b–c) | [Photographs](table6.csv) | Select 16,000 steps, improved detector and single characters. Compare all and high-confidence outputs. |
| Table 6 | [All conditions](table6.csv) | Sixteen matched conditions from [paired_64](paired_64/summary.csv) and two reference rows for GPT-2 v10 from [compare_64](compare_64/summary.csv). Group means up to four characters (chunk in the source). |
| Figure 11(a) | [Results by script](paired_64/by_script.csv) | Use the improved detector and single characters. The [dataset guide](../../data/test/README.md) explains the 47 regular and 17 mixed photographs. |

Figure 10(a) combines the two font tests from the [original run](paired_16k/summary.csv) with three tests using [previously unused character images](paired_16k/unused_kuzushiji.csv). The GPT-2 regular-script repeat scored 13.7%. The figure uses the original 13.8%. The original cursive, mixed and single-kanji scores are retained for comparison only.

For Table 6, compute percentages from the pooled counts, then round once to one decimal. For example, 694 / 6,708 gives 10.3% directly. Rounding the displayed 10.35% again would give a different result. The 64,000-step GPT-2 also used different training settings.

### Interpreting the comparison

- Figure 8 shows how the synthetic test was selected. Of 600 regular columns, 351 met the distance limit (mean D ≤ 5.34) and 322 also passed the legibility check. Performance on these crops cannot measure detection in photographs.
- The high-confidence condition uses the mean log probability of generated tokens including the end token. Both models used the same heuristic cutoff of −0.5. On 237 text-free patches, Qwen2.5 generated text on 99%, but only 5% yielded high-confidence text (Section 3.5).
- The detector was tuned on 25 photographs, including 24 in the evaluation. On the other 40, Qwen2.5 recall and precision were 11.1% and 7.4%. GPT-2 achieved 5.3% and 10.6% (Section 4.3). Ten photos contributed 63% of the reference characters. LCS measures text order without checking locations.

## OCR results with a training pool of 799,955 synthetic columns

Both models drew from **799,955 synthetic inscription columns** (399,978 from v9 and 399,977 from v10). The pool contained 265,459 regular, 384,866 cursive and 149,630 mixed columns. Each training example had a 50% chance of being sampled from this pool with replacement. The other examples were assembled from Kuzushiji-Kanji and K49 images.

The table reports results on separate evaluation samples.

We trained both models for 16,000 updates with a batch size of 64 and a decoder learning rate of 5e-5. The training sequence and validation fingerprints match. Qwen2.5 scored higher on all five tests in this run.

| Test | Evaluation samples | Metric | GPT-2 | Qwen2.5-0.5B |
|---|---:|---|---:|---:|
| Regular | 322 | 1 − CER | 13.8% | 92.1% |
| Cursive | 324 | 1 − CER | 27.2% | 72.4% |
| Mixed | 341 | 1 − CER | 20.6% | 83.3% |
| Clean regular | 300 | 1 − CER | 21.3% | 95.9% |
| Kuzushiji-Kanji | 1352 | Exact match | 52.1% | 94.5% |

The cursive, mixed and Kuzushiji-Kanji rows use only kuzushiji images that no stage of training had used. In the first version of these tests, 90% of the kuzushiji kanji images set aside for testing had also been available when the synthetic training columns were made, because the images had been split twice with different character sets. The first scores (GPT-2, Qwen2.5) were 20.0% and 75.4% for cursive, 14.6% and 79.7% for mixed, and 53.7% and 96.8% for Kuzushiji-Kanji. The regular and clean regular tests use fonts and were not affected. [All test sets](paired_16k/unused_kuzushiji.csv)

Each model started from its pretrained language model. We matched the OCR training schedule (seed 0, 200 warmup steps, learning rate 1e-3 for new parameters, 8 × 8 patches). Each model saw 1,024,000 training examples including repeats. Each ran once. Model size, vocabulary and pretraining differ, so the scores cannot isolate the effect of architecture.

The first four rows measure 1 − character error rate across columns. The last row measures exact matches on individual characters. The saved scores of the regular and clean regular tests lack per-column predictions, so we cannot recover LCS precision, recall or F1. The earlier run used different learning rates and different sample counts for cursive and mixed columns. Differences across runs cannot be attributed to learning rate alone.

[First version (CSV)](paired_16k/summary.csv) · [GPT-2 JSON](paired_16k/fair_gpt2.json) · [Qwen JSON](paired_16k/fair_qwen.json) · [Synthetic stats](paired_16k/synthetic_stats.json)

## Earlier synthetic comparison with different learning rates

| Script | Columns | GPT-2 score | Qwen2.5 score | Qwen exact match |
|---|---:|---:|---:|---:|
| Regular | 322 | 43.2% | 92.8% | 85.1% |
| Cursive | 333 | 26.2% | 69.1% | 45.9% |
| Mixed | 335 | 30.1% | 76.6% | 56.7% |

Each decoder trained for 16,000 steps. Character score is 1 − CER. Exact match counts entire columns read correctly. Learning rates were 1e-4 for GPT-2 and 5e-5 for Qwen.

GPT-2 scored 43.2% on regular script in the [decoder comparison](decoder_compare_table.csv). In the [development series](column_progress.csv), v10 inherited v9 weights and trained for another 16,000 steps on 800,000 columns. That longer training history yielded about 81%.

## Matched OCR models on 64 photographs

The evaluation covers **64 photographs of stone inscriptions and 5,690 reference characters** (47 regular, 17 mixed). Both models trained for 16,000 OCR updates and read the same saved regions for each detector.

This evaluation replaces an earlier one on 67 photographs. We left out three photographs of printed information boards, corrected the reference text of one photograph that had the text of another monument, and gave photographs of the same monument the same script label.

The primary comparison uses the improved detector, single-character regions and all outputs. Qwen2.5 achieved **an F1-score of 11.20%** versus **8.09% for GPT-2**. GPT-2 had higher precision. Filtering Qwen2.5 outputs raised the F1-score to 16.23%, but 36 of 64 photos had zero matching characters.

| Model | Detector | Unit | Output | Recall | Precision | F1-score | CER ↓ |
|---|---|---|---|---:|---:|---:|---:|
| GPT-2 16k | improved | chunk | all | 4.43% | 17.34% | 7.06% | 101.55% |
| GPT-2 16k | improved | chunk | high | 1.11% | 52.07% | 2.17% | 98.91% |
| GPT-2 16k | improved | single | all | 5.43% | 15.82% | 8.09% | 105.36% |
| GPT-2 16k | improved | single | high | 3.51% | 32.26% | 6.34% | 97.63% |
| GPT-2 16k | standard | chunk | all | 4.92% | 10.27% | 6.65% | 114.13% |
| GPT-2 16k | standard | chunk | high | 1.09% | 34.07% | 2.11% | 98.96% |
| GPT-2 16k | standard | single | all | 6.01% | 9.04% | 7.22% | 126.92% |
| GPT-2 16k | standard | single | high | 3.55% | 18.77% | 5.97% | 100.63% |
| Qwen2.5 16k | improved | chunk | all | 11.18% | 11.85% | 11.50% | 131.39% |
| Qwen2.5 16k | improved | chunk | high | 7.98% | 70.94% | 14.34% | 92.20% |
| Qwen2.5 16k | improved | single | all | 12.20% | 10.35% | 11.20% | 146.73% |
| Qwen2.5 16k | improved | single | high | 9.82% | 46.58% | 16.23% | 91.67% |
| Qwen2.5 16k | standard | chunk | all | 11.55% | 6.54% | 8.35% | 200.00% |
| Qwen2.5 16k | standard | chunk | high | 7.17% | 60.00% | 12.81% | 93.32% |
| Qwen2.5 16k | standard | single | all | 12.36% | 5.55% | 7.66% | 239.54% |
| Qwen2.5 16k | standard | single | high | 9.10% | 29.79% | 13.95% | 96.19% |

High confidence retains mean log probabilities ≥ −0.5 after rounding to three decimals. This threshold is uncalibrated across models. Matches are the length of the longest common subsequence (LCS) for each photo. We sum the reference, predicted and matching character counts across all 64 photographs. F1-score equals twice the total matches divided by the sum of reference and predicted characters. No complete transcript matched in any condition. With all single-character outputs, the improved detector raised the F1-score for both models, although GPT-2 recall fell from 6.01% to 5.43%.

[CSV](paired_64/summary.csv) · [By script](paired_64/by_script.csv) · [aggregate.py](paired_64/aggregate.py)

Run `python aggregate.py /path/to/real_scores_per_photo.csv` with pandas in a fresh directory using the private paired-1 per-photo MPS output. The script leaves out the information boards and applies the corrections above. The two CSV files contain totals and ratios. No retraining or new detection was needed.

[Earlier checkpoints on the same 64 photos (CSV)](compare_64/summary.csv) · [By script](compare_64/by_script.csv). GPT-2 v10 used continued training, so its training budget differs from the matched runs.

The earlier evaluation on 67 photographs, before the corrections, is kept in [paired_67](paired_67/summary.csv) and [compare_67](compare_67/summary.csv). Do not mix its values with those above.

## Experiment files

| File | Contents |
|---|---|
| [decoder_compare_table.csv](decoder_compare_table.csv) | Decoder comparison on columns and Kuzushiji |
| [column_progress.csv](column_progress.csv) | Model development |
| [qwen_learning_curve_run2.csv](qwen_learning_curve_run2.csv) | Separate Qwen continuation run |
| [cpu_detection_dry_run.csv](cpu_detection_dry_run.csv) | Preliminary CPU candidate counts |
| [A_calibration.json](A_calibration.json) | Confidence calibration for automatic segmentation |
