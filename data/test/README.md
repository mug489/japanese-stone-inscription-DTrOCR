# Evaluation datasets

This directory describes the datasets used to evaluate stone-inscription OCR. The [photo index](../real_steles/index.md) links to the public images and both transcription files.

## Current reference data

The worksheet named 正解 in `石碑入力.xlsx` lists 152 distinct filenames in the `photo` column. We count nonblank `truth` values after trimming whitespace. Different views of one monument count separately. Draft readings are excluded.

| Scope | Photos | With transcription | Without transcription |
|---|---:|---:|---:|
| Entire worksheet | 152 | 70 | 82 |
| [Public collection](../real_steles/index.md) | 145 | 63 | 82 |
| Outside the public collection | 7 | 7 | 0 |

The 63 public references come from 25 rows in the [initial CSV](../real_steles/transcriptions.csv) and the first 38 of 85 data rows in the [additional CSV](../real_steles/transcriptions_additional.csv).

| Script | Labeled photos | Normalized characters |
|---|---:|---:|
| Regular | 51 | 6,141 |
| Mixed | 10 | 776 |
| Cursive | 2 | 110 |
| Total | 63 | 7,027 |

[Public reference counts](public_transcriptions_summary.csv) count photos, including different views of the same monument. We apply NFKC normalization and remove whitespace, selected punctuation, column separators and unreadable markers.

All 82 photos without reference text are available for inspection and preprocessing. These include 35 initial images and the last 47 rows of the additional CSV. Exclude blank references from OCR scoring.

The 31 labeled photos in data rows 8–38 of the additional CSV include 25 regular, four mixed and two cursive photos (2,458 characters). The notes identify five pairs of views of the same monument. These 31 photos were outside the original 32-photo evaluation.

## Matched OCR models on 67 photographs

The evaluation covers **67 photographs and 6,391 reference characters** (53 regular, 14 mixed). Both models trained for 16,000 OCR updates and read the same saved regions for each detector.

The original 32 photos contribute 4,569 characters and the 35 additions contribute 1,822. Of the 67 photos, 60 are public and seven are private. Different views count separately. [CSV](../../examples/reports/paired_67/summary.csv)

## Earlier checkpoints (GPT-2 v10, 67 photos)

The 67 photos comprise 53 regular (5,557 characters) and 14 mixed (834 characters). The original 32 contribute 4,569 characters and the additional 35 contribute 1,822. Inputs comprise 19 high-resolution views, six preprocessed images and 42 new photographs.

Seven references and some original images are private. The public files alone do not reproduce the full evaluation.

[Results](../../examples/reports/README.md)

## Historical evaluation (32 photographs)

The Mac evaluation covered 32 vertical inscription photographs and 4,569 reference characters. See [dataset summary](real_steles_summary.csv) and [input-type summary](real_steles_input_types.csv).

| Script | Photos | Reference characters |
|---|---:|---:|
| Regular | 26 | 4,166 |
| Cursive | 0 | 0 |
| Mixed | 6 | 403 |
| Total | 32 | 4,569 |

The table uses the corrected labels for DBBA89C0 and 507C1C75. Both are regular script. The original manifest classified them as cursive. The correction moves 691 reference characters to the regular group and leaves the total unchanged. No model was rerun for this correction.

The original manifest identifies 26 raw photographs and 6 preprocessed (CLAHE) inputs. Do not substitute arbitrary resized photos: the input type affects preprocessing. The reference transcription follows right-to-left column order, with top-to-bottom reading within each column. The original transcription may contain column separators and unreadable-character markers; preserve the evaluator's normalization procedure.

### Recommended local layout

```text
data/test/real_steles/
    images/
    manifest.csv
```

Use the [manifest header](real_steles_manifest_template.csv), matching the columns required by the [Mac evaluation scripts](../../notebooks/06_mac_eval/README.md). Each image must correspond to exactly one manifest row. The empty template is not the original reference transcription and cannot reproduce the benchmark.

The historical evaluation used the following inputs.

- 19 separate high-resolution photographs of the same monuments as 19 of the initial 60. These alternate photographs are unavailable.
- Six public CLAHE images from the initial set (DBBA89C0, 835622EF, 95E3298F, C06D3000, D79481BA and PXL_20260705_072339797).
- Seven [additional photographs](../real_steles/original/) listed in the first seven data rows of the [additional CSV](../real_steles/transcriptions_additional.csv).

The [earlier detection notebook](../../notebooks/README.md) reads only the initial 60 CLAHE files and scores the 25 nonblank references (3,627 normalized characters). It skips all 85 additional photos. The Mac evaluator requires the exact 32-photo manifest.


See the [results](../../examples/reports/README.md) and the [earlier dataset description](https://github.com/mug489/japanese-stone-inscription-DTrOCR/blob/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/test/README.md).
