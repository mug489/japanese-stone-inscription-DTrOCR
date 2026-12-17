# How to read the scores

The study asks two questions. Can the model read a selected column? How much of a whole inscription can the system recover when it also has to find the writing?

## A four-character example

Suppose the reference reads **庚申供養**. The system returns **庚申養** and skips 供. This is an illustrative example.

| Measure | Calculation | Result |
|---|---|---:|
| Character error rate (CER) | One missing character out of four | 25% |
| Character score | 1 − CER | 75% |
| Exact match | The complete strings differ | No |
| Recall | Three in-order matches out of four reference characters | 75% |
| Precision | Three in-order matches out of three predicted characters | 100% |

Here, every predicted character is correct, but the transcription is incomplete. If the output were **庚申供養塔**, the added 塔 would lower precision to 4/5 (80%) while recall would reach 4/4 (100%).

## Synthetic columns

CER is the fewest insertions, deletions and substitutions needed to correct the output, divided by the reference length. Too many insertions can push CER above 100%, making 1 − CER negative. Exact match gives credit only when the entire column is correct.

The [comparison table](../examples/reports/decoder_compare_table.csv) reports percentages. The synthetic tests use held-out textures, fonts and glyphs. The selected examples passed checks for visible strokes and resemblance to stone. Performance on these samples does not estimate performance on arbitrary photographs.

## Real photographs

The longest common subsequence (LCS) counts characters that appear in both texts in the same relative order. They can have gaps. For example, 石碑 and 碑石 contain the same characters but have an LCS length of only one.

The evaluator computes matches for each photograph, then sums the counts. In the final [Qwen reading-order experiment](../examples/reports/real_photos_qwen_detection_variants.csv), the system matched 1,026 characters across 32 photographs.

- **Recall** was 1,026 / 4,569 = **22.46%**. The denominator is the reference length.
- **Precision** was 1,026 / 4,291 = **23.91%**. The denominator is the output length.

The CSV stores these values as fractions. Use the rows with `method=char` and `which=all` to check the comparison in the [README](../README.md#experimental-results). LCS measures text order but cannot tell whether each box was in the right place.

## Other comparisons

- The [CPU detection test](../examples/reports/cpu_detection_dry_run.csv) counts candidate regions. A box around a leaf can replace a missed character in the count.
- `high_conf` excludes low-confidence predictions. It can increase precision while reducing recall.
- [Kim et al.](https://doi.org/10.3390/engproc2026143036) reported 96.4% token accuracy including the end-of-sequence token. The unit and scoring rule differ from the character measures here.
