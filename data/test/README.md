# Evaluation datasets

This directory describes the datasets used to evaluate stone-inscription OCR. The [photo index](../real_steles/index.md) links to the public images and both transcription files.

## Real stone inscriptions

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

Of the [67 source photographs](../real_steles/index.md), 32 have reference text. The evaluation used these inputs for the corresponding inscriptions:

- 19 separate high-resolution photographs of the same monuments as 19 of the initial 60. These alternate photographs are unavailable.
- Six public CLAHE images from the initial set (DBBA89C0, 835622EF, 95E3298F, C06D3000, D79481BA and PXL_20260705_072339797).
- Seven [additional photographs](../real_steles/original/) identified in the [additional CSV](../real_steles/transcriptions_additional.csv).

The [public evaluation notebook](../../notebooks/README.md) reads only the initial 60 CLAHE files and scores the 25 nonblank references (3,627 normalized characters). It skips the seven additional photos. The Mac evaluator requires the exact 32-photo manifest.


The 25 references contain 3,627 characters after normalization. See the [results](../../examples/reports/README.md) and the [earlier dataset description](https://github.com/mug489/japanese-stone-inscription-DTrOCR/blob/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/test/README.md).
