# Results and discussion

## OCR results with a training pool of 799,955 synthetic columns

Both models drew from **799,955 synthetic inscription columns** (399,978 from v9 and 399,977 from v10). The pool contained 265,459 regular, 384,866 cursive and 149,630 mixed columns. Each training example had a 50% chance of being sampled from this pool with replacement. The other examples were assembled from Kuzushiji-Kanji and K49 images.

The table reports results on separate evaluation samples.

We trained both models for 16,000 updates with a batch size of 64 and a decoder learning rate of 5e-5. The training sequence and validation fingerprints match. Qwen2.5 scored higher on all five tests in this run.

| Test | Evaluation samples | Metric | GPT-2 | Qwen2.5-0.5B |
|---|---:|---|---:|---:|
| Regular | 322 | 1 − CER | 13.8% | 92.1% |
| Cursive | 325 | 1 − CER | 20.0% | 75.4% |
| Mixed | 340 | 1 − CER | 14.6% | 79.7% |
| Clean regular | 300 | 1 − CER | 21.3% | 95.9% |
| Kuzushiji-Kanji | 1000 | Exact match | 53.7% | 96.8% |

Each model started from its pretrained language model. We matched the OCR training schedule (seed 0, 200 warmup steps, learning rate 1e-3 for new parameters, 8 × 8 patches). Each model saw 1,024,000 training examples including repeats. Each ran once. Model size, vocabulary and pretraining differ, so the scores cannot isolate the effect of architecture.

The first four rows measure 1 − character error rate across columns. The last row measures exact matches on individual characters. The saved scores lack per-column predictions, so we cannot recover LCS precision, recall or F1. The earlier run used different learning rates and different sample counts for cursive and mixed columns. Differences across runs cannot be attributed to learning rate alone.

[CSV](paired_16k/summary.csv) · [GPT-2 JSON](paired_16k/fair_gpt2.json) · [Qwen JSON](paired_16k/fair_qwen.json) · [Synthetic stats](paired_16k/synthetic_stats.json)

## Earlier synthetic comparison with different learning rates

| Script | Columns | GPT-2 score | Qwen2.5 score | Qwen exact match |
|---|---:|---:|---:|---:|
| Regular | 322 | 43.2% | 92.8% | 85.1% |
| Cursive | 333 | 26.2% | 69.1% | 45.9% |
| Mixed | 335 | 30.1% | 76.6% | 56.7% |

Each decoder trained for 16,000 steps. Character score is 1 − CER. Exact match counts entire columns read correctly. Learning rates were 1e-4 for GPT-2 and 5e-5 for Qwen.

GPT-2 scored 43.2% on regular script in the [decoder comparison](decoder_compare_table.csv). In the [development series](column_progress.csv), v10 inherited v9 weights and trained for another 16,000 steps on 800,000 columns. That longer training history yielded about 81%.

## Matched OCR models on 67 photographs

The reference sheet flags `IMG_9730.JPG` as a printed information board. We excluded its 745 characters from all 16 conditions after inference. This leaves **67 photographs and 6,391 reference characters** (53 regular, 14 mixed). Both models trained for 16,000 OCR updates and read the same saved regions for each detector.

The primary comparison uses the improved detector, single-character regions and all outputs. Qwen2.5 achieved **16.93% micro F1** versus **12.28% for GPT-2**. GPT-2 had higher precision. Filtering Qwen2.5 outputs raised micro F1 to 25.09%, but 37 of 67 photos had zero matching characters.

| Model | Detector | Unit | Output | Recall | Precision | Micro F1 | Macro F1 | CER ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|
| GPT-2 16k | improved | chunk | all | 6.57% | 22.16% | 10.14% | 4.44% | 98.80% |
| GPT-2 16k | improved | chunk | high | 2.11% | 60.27% | 4.08% | 1.58% | 97.92% |
| GPT-2 16k | improved | single | all | 8.51% | 22.03% | 12.28% | 5.60% | 101.31% |
| GPT-2 16k | improved | single | high | 6.16% | 42.59% | 10.77% | 4.17% | 94.91% |
| GPT-2 16k | standard | chunk | all | 6.98% | 14.07% | 9.33% | 5.10% | 110.39% |
| GPT-2 16k | standard | chunk | high | 2.10% | 46.21% | 4.01% | 1.73% | 97.97% |
| GPT-2 16k | standard | single | all | 8.72% | 12.91% | 10.40% | 5.78% | 121.39% |
| GPT-2 16k | standard | single | high | 6.01% | 27.71% | 9.88% | 4.76% | 97.76% |
| Qwen2.5 16k | improved | chunk | all | 17.51% | 18.57% | 18.02% | 9.11% | 121.55% |
| Qwen2.5 16k | improved | chunk | high | 14.43% | 75.33% | 24.22% | 7.84% | 85.96% |
| Qwen2.5 16k | improved | single | all | 18.28% | 15.77% | 16.93% | 8.96% | 135.85% |
| Qwen2.5 16k | improved | single | high | 16.07% | 57.21% | 25.09% | 9.31% | 85.53% |
| Qwen2.5 16k | standard | chunk | all | 17.31% | 10.32% | 12.93% | 8.66% | 184.53% |
| Qwen2.5 16k | standard | chunk | high | 13.47% | 66.95% | 22.43% | 8.64% | 87.42% |
| Qwen2.5 16k | standard | single | all | 18.20% | 8.69% | 11.76% | 8.23% | 220.22% |
| Qwen2.5 16k | standard | single | high | 15.29% | 41.31% | 22.32% | 9.31% | 89.83% |

High confidence retains mean log probabilities ≥ −0.5 after rounding to three decimals. This threshold is uncalibrated across models. Micro F1 pools longest common subsequence (LCS) counts over photos, dividing twice the total LCS by total predicted plus reference length. Macro F1 averages per-photo F1. No complete transcript matched in any condition. With all single-character outputs, the improved detector raised micro F1 for both models, although GPT-2 recall fell from 8.72% to 8.51%.

[CSV](paired_67/summary.csv) · [32 + 35](paired_67/by_set.csv) · [By script](paired_67/by_script.csv) · [aggregate.py](paired_67/aggregate.py)

Run `python aggregate.py /path/to/real_scores_per_photo.csv` with pandas in a fresh directory using the private paired-1 MPS output for 68 photos. The three CSV files contain ratios. No retraining or new detection was needed.

## Historical comparison including the board (68 photos, GPT-2 v10)

The earlier comparison used **68 photographs and 7,136 reference characters** (54 regular and 14 mixed). Both models read the same detected regions for each detector. The 68 photos include the original 32 and 36 more.

The highest F1 across 16 conditions was **32.74%** for Qwen2.5 with improved detection, single-character recognition and confidence filtering. Keeping all predictions in that setting gave the highest recall (23.95%). GPT-2 with improved detection and high-confidence groups of up to four characters gave the highest precision (78.93%).

| Model | Detector | Unit | Output filter | Output | Matches | Recall | Precision | F1 | CER |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| GPT-2 v10 | improved | single | all | 4058 | 1537 | 21.54% | 37.88% | 27.46% | 92.39% |
| GPT-2 v10 | improved | single | high confidence | 2262 | 1451 | 20.33% | 64.15% | 30.88% | 81.81% |
| GPT-2 v10 | improved | chunk | all | 2678 | 1369 | 19.18% | 51.12% | 27.90% | 86.11% |
| GPT-2 v10 | improved | chunk | high confidence | 1533 | 1210 | 16.96% | 78.93% | 27.92% | 83.66% |
| GPT-2 v10 | standard | single | all | 6314 | 1388 | 19.45% | 21.98% | 20.64% | 118.08% |
| GPT-2 v10 | standard | single | high confidence | 2850 | 1276 | 17.88% | 44.77% | 25.56% | 88.17% |
| GPT-2 v10 | standard | chunk | all | 3623 | 1200 | 16.82% | 33.12% | 22.31% | 95.84% |
| GPT-2 v10 | standard | chunk | high confidence | 1624 | 1025 | 14.36% | 63.12% | 23.40% | 86.95% |
| Qwen2.5 | improved | single | all | 8170 | 1709 | 23.95% | 20.92% | 22.33% | 125.87% |
| Qwen2.5 | improved | single | high confidence | 2485 | 1575 | 22.07% | 63.38% | 32.74% | 80.23% |
| Qwen2.5 | improved | chunk | all | 6859 | 1611 | 22.58% | 23.49% | 23.02% | 114.17% |
| Qwen2.5 | improved | chunk | high confidence | 1813 | 1415 | 19.83% | 78.05% | 31.62% | 80.77% |
| Qwen2.5 | standard | single | all | 14208 | 1569 | 21.99% | 11.04% | 14.70% | 204.79% |
| Qwen2.5 | standard | single | high confidence | 3074 | 1386 | 19.42% | 45.09% | 27.15% | 86.90% |
| Qwen2.5 | standard | chunk | all | 11642 | 1453 | 20.36% | 12.48% | 15.48% | 174.93% |
| Qwen2.5 | standard | chunk | high confidence | 1875 | 1217 | 17.05% | 64.91% | 27.01% | 84.50% |

The standard detector uses v2 with minimum fill 0.6. The improved detector lowers fill to 0.3, removes small isolated groups and corrects reading order. This comparison measures their combined effect. GPT-2 v10 inherited earlier weights, so the cumulative OCR training budgets differed.

Matches count the longest common subsequence per photo. Recall divides total matches by reference characters and precision divides by output characters. F1 = 2 × matches / (reference + output). CER divides total edit distance by reference length and can exceed 100% with insertions. High confidence retains regions with mean token log probability ≥ −0.5.

For the original 32 photos, improved Qwen reproduced 1,026 matches from 4,291 output characters (22.46% recall, 23.91% precision). The GPT-2 standard detector produced 2,873 characters with 829 matches in this run, compared with 831 in the earlier table. The reason remains unknown. Both comparisons use single characters and all predictions.

[All conditions with F1](compare_68/summary.csv) · [Previous 32 and added 36](compare_68/by_set.csv) · [By script](compare_68/by_script.csv) · [Notebook](../../notebooks/05_real_stele_eval/stele_real_eval_compare_gpt2_qwen.ipynb)

CSV scores are fractions. Set and script breakdowns use all predictions.

## Historical results on 32 photographs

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
