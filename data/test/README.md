# Evaluation datasets

This directory describes the datasets used to evaluate stone-inscription OCR. The [photo index](../real_steles/index.md) links to the public images and both transcription files.

## Real stone inscriptions

The original Mac evaluation manifest contains 32 vertical inscription photographs and 4,569 reference characters. See [dataset summary](real_steles_summary.csv) and [input-type summary](real_steles_input_types.csv).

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

Use the [manifest header](real_steles_manifest_template.csv), matching the columns required by the [Mac evaluation scripts](../../examples/mac_eval/README.md). Each image must correspond to exactly one manifest row. The empty template is not the original reference transcription and cannot reproduce the benchmark.

Of the [67 source photographs](../real_steles/README.md), 32 have reference text. The evaluation used these inputs for the corresponding inscriptions:

- 19 separate high-resolution photographs of the same monuments as 19 of the initial 60. These alternate photographs are unavailable.
- Six public CLAHE images from the initial set (DBBA89C0, 835622EF, 95E3298F, C06D3000, D79481BA and PXL_20260705_072339797).
- Seven [additional photographs](../real_steles/original/) identified in the [additional CSV](../real_steles/transcriptions_additional.csv).

The [public evaluation notebook](../../notebooks/README.md) reads only the initial 60 CLAHE files and scores the 25 nonblank references (3,627 normalized characters). It skips the seven additional photos. The Mac evaluator requires the exact 32-photo manifest.

## Synthetic inscription test columns

The study evaluates synthetic regular, cursive, mixed, brush-script, shadowed and clean columns. Training and test material should be separated by stone texture, font and glyph source as described in the [method](../../docs/method.md). The [eight demonstration samples](../synthetic/README.md) are separate from the unpublished test arrays. The [reported scores](../../examples/reports/decoder_compare_table.csv) are not substitutes for test images and labels.

## Kuzushiji official test data

Obtain Kuzushiji-49 and Kuzushiji-Kanji from the [CODH dataset repository](https://github.com/rois-codh/kmnist). Use the original experiment's preprocessing and sample selection; the complete official data is not necessarily identical to the selected research evaluation subsets.

Attribution: "KMNIST Dataset" (created by CODH), adapted from "Kuzushiji Dataset" (created by NIJL and others), doi:10.20676/00000341; CC BY-SA 4.0.

## Distribution

Release only photographs and reference transcriptions whose redistribution is permitted. Keep the original unmodified test set privately for comparison. If only a permitted subset is published, identify the subset and do not compare its results directly against the original full test set. For large files use a GitHub Release or a separately documented data repository.
