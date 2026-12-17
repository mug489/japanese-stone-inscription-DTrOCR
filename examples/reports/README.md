# Experimental results

[日本語の結果と図解](../../docs/overview-ja.md#結果をどう読むか) · [Synthetic columns](#synthetic-columns) · [Real photographs](#real-photographs) · [Source files](#source-files)

A cropped column tests **recognition**. A photograph tests the entire process, including finding the text and deciding which part to read next. The two scores have different denominators.

## Synthetic columns

**Which model reads a selected column more accurately?** Both models trained for 16,000 steps. The chart shows the character score (1 − character error rate). A missed, extra or substituted character lowers the score. The table below asks a stricter question.

![Character scores for three writing styles. Qwen2.5 scored 92.8%, 69.1% and 76.6% on regular, cursive and mixed columns.](figures/decoder_comparison.svg)

**How often was every character in a column correct?**

| Style | Columns | GPT-2 exact match | Qwen2.5 exact match |
|---|---:|---:|---:|
| Regular | 322 | 25.2% | 85.1% |
| Cursive | 333 | 16.5% | 45.9% |
| Mixed | 335 | 14.0% | 56.7% |

Qwen2.5 read more columns perfectly in all three groups. Even so, fewer than half of the cursive columns were completely correct. For visual examples, compare [regular and cursive strokes](../../data/synthetic/README.md).

Qwen2.5 scored higher on all ten [recorded tests](decoder_compare_table.csv). It took 4.65 seconds per training step, compared with 0.92 seconds for the GPT-2 run shown above. The learning rates were 0.00005 for Qwen2.5 and 0.0001 for GPT-2. Each condition ran once.

## Real photographs

**Does changing the detector help if the recognition model stays fixed?** The [Kaggle experiment](../../notebooks/stele_real_eval_qwen_detect_kaggle_1212.ipynb) used the same Qwen2.5 weights on 32 photos with 4,569 reference characters. Each row adds one change and keeps all single-character predictions.

![In-order matches rose from 928 to 958, fell to 906 and rose to 1,026 after ordering](figures/real_matches.svg)

| Step | Output characters | In-order matches | Recall | Precision |
|---|---:|---:|---:|---:|
| 1. Original multi-scale detector | 6,714 | 928 | 20.31% | 13.82% |
| 2. Allow more gaps in each column | 7,209 | 958 | 20.97% | 13.29% |
| 3. Remove small isolated groups | 4,291 | 906 | 19.83% | 21.11% |
| 4. Correct the reading order | 4,291 | 1,026 | 22.46% | 23.91% |

1. **Allow gaps.** The detector measures how much of the column height the character boxes cover. Lowering the minimum from 60% to 30% let more regions through. Output increased by 495 characters, with 30 additional matches.
2. **Remove isolated groups.** The system discarded 2,918 output characters, including 52 matches. A larger share of the remaining output matched the reference, although total coverage fell.
3. **Read top to bottom.** The [ordering rule](../../docs/overview.md#why-can-the-right-characters-appear-in-the-wrong-order) added 120 in-order matches. Ignoring order gives 1,139 matches in both steps 3 and 4. The gain came from arranging the same characters more accurately.

The overall increase from step 1 to step 4 was **98 matches**. To check the counts in the [CSV](real_photos_qwen_detection_variants.csv), select `method=char` and `which=all`, and omit the variants with a 20-pixel minimum. Multiply `lcs_recall` by 4,569 and round to the nearest integer. [How matching works](../../docs/evaluation.md)

### What if we only keep confident predictions?

With the final detector setting, filtering predictions by model confidence makes the output more reliable but less complete.

| Output policy | Characters returned | In-order matches | Recall | Precision |
|---|---:|---:|---:|---:|
| All | 4,291 | 1,026 | 22.46% | 23.91% |
| High confidence only | 1,362 | 943 | 20.64% | 69.24% |

The filter drops 83 matches. Even with higher precision, this short output covers only about one fifth of the reference. In the notebook, `CONF_T = -0.5` is a threshold on the mean log probability of generated tokens.

## Other experiments

### Model comparison on photographs

With the original detector, [GPT-2 and Qwen2.5](real_stele_overview.csv) produced 2,873 and 6,714 characters respectively. Qwen2.5 had higher recall (20.3% vs. 18.1%) and lower precision (13.8% vs. 28.9%). The GPT-2 model here had continued training through the 800,000-column stage. Different training histories prevent attributing the difference to model architecture alone.

### Separate training run

The [learning curve](qwen_learning_curve_run2.csv) comes from a separate Qwen run. It uses 1,000 Kuzushiji-Kanji samples, compared with 5,000 in the final test. The separate run scored 92.1% on regular script and 68.5% on cursive script. The final run scored 92.8% and 69.1%.

### Preliminary CPU check

The [CPU test](cpu_detection_dry_run.csv) counted candidate regions on 25 resized photos. For each photo, counts up to the reference length went into the middle column. Additional candidates went into the last column.

| Setting | Candidates up to reference length | Excess candidates |
|---|---:|---:|
| Minimum fill 60% | 1,891 | 672 |
| Minimum fill 30% | 1,982 | 744 |
| Minimum fill 30% with group filtering | 1,591 | 319 |

A box around a leaf can offset a missed character in this count. See the [actual detector output](figures/detection_example.png) for an example. These counts cannot measure OCR accuracy.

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

[All 24 conditions](real_photos_gpt2_six_detectors.csv). Better synthetic detection F1 does not necessarily improve real-photo OCR. The Mac baseline returned 2,874 characters, one more than the 2,873 in the separate model comparison. We have not confirmed that the Mac and Kaggle runs used identical inputs.

## Source files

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
| [figures/](figures/README.md) | Detection example, reading-order diagram and result charts |

## Limitations

The complete benchmark inputs, training logs and per-photo scores are unavailable. The GPT-2 model continued to 800,000 synthetic columns (original ID v10) is separate from the matched 16,000-step GPT-2 comparison.

Result table headers and descriptive labels are provided in English. Numeric results are unchanged. Original base experiment identifiers are retained; translated suffixes describe the corresponding detector settings. These aggregate tables are for inspection, not guaranteed drop-in replacements for the original Japanese-keyed experiment outputs.
