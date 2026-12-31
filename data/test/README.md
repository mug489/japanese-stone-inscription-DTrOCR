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
| Regular | 49 | 5,987 |
| Mixed | 12 | 930 |
| Cursive | 2 | 110 |
| Total | 63 | 7,027 |

[Public reference counts](public_transcriptions_summary.csv) count photos, including different views of the same monument. We apply NFKC normalization and remove whitespace, selected punctuation, column separators and unreadable markers.

All 82 photos without reference text are available for inspection and preprocessing. These include 35 initial images and the last 47 rows of the additional CSV. Exclude blank references from OCR scoring.

The 31 labeled photos in data rows 8–38 of the additional CSV include 25 regular, four mixed and two cursive photos (2,458 characters). The notes identify five pairs of views of the same monument.

## Evaluation on 64 photographs

| Script | Photos | Reference characters |
|---|---:|---:|
| Regular | 47 | 4,526 |
| Mixed | 17 | 1,164 |
| Total | 64 | 5,690 |

We count different views of a monument separately. The inputs include 19 alternate high-resolution views, five preprocessed images from the initial collection and 40 new photographs. Photographs of the same monument have the same script label, so 507C1C75 and DD67BE82 now count as mixed.

Three photographs of printed information boards (IMG_9735, IMG_9768 and PXL_20260705_072339797) are left out, because they are not stone inscriptions. The reference of IMG_9775 was corrected. It shows the same monument as IMG_9774 but had the text of another one.

The public collection covers 57 of the 64 photos. Seven evaluation photographs were withheld, mainly because of personal names or modern poems. Sixteen photographs are available at reduced resolution. The public files alone cannot reproduce the full evaluation. See [Table 6](../../examples/reports/table6.csv) for the aggregate counts.

[Results](../../examples/reports/README.md) · [All conditions](../../examples/reports/paired_64/summary.csv) · [By script](../../examples/reports/paired_64/by_script.csv)
