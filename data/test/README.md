# Evaluation datasets / テストデータ

This directory describes the datasets used to evaluate stone-inscription OCR. It does not yet contain the actual test photographs or reference transcriptions.

## Real stone inscriptions

The original Mac evaluation manifest contains 32 vertical inscription photographs and 4,569 reference characters. See [dataset summary](real_steles_summary.csv) and [input-type summary](real_steles_input_types.csv).

| Script | Photos | Reference characters |
|---|---:|---:|
| Regular (楷書) | 24 | 3,475 |
| Cursive (くずし字) | 2 | 691 |
| Mixed (混在) | 6 | 403 |
| Total | 32 | 4,569 |

The original manifest identifies 26 raw photographs and 6 preprocessed (CLAHE) inputs. Do not substitute arbitrary resized photos: the input type affects preprocessing. The reference transcription follows right-to-left column order, with top-to-bottom reading within each column. The original transcription may contain column separators and unreadable-character markers; preserve the evaluator's normalization procedure.

### Recommended local layout

```text
data/test/real_steles/
    images/
    manifest.csv
```

Use the [manifest header](real_steles_manifest_template.csv), matching the columns required by the [Mac evaluation scripts](../../examples/mac_eval/README.md). Each image must correspond to exactly one manifest row. The empty template is not the original reference transcription and cannot reproduce the benchmark.

Full-size photographs are not included in the supplied research ZIP. The original data documentation mentions a separate photograph archive, but its downloadable release could not be verified. Reference transcriptions and thumbnails exist in the research archive, but some entries contain copyrighted text; these are not published here pending review. Do not describe a partial release as the original 32-photo benchmark.

## Synthetic inscription test columns

The study evaluates synthetic regular, cursive, mixed, brush-script, shadowed and clean columns. Training and test material should be separated by stone texture, font and glyph source as described in the [method](../../docs/method.md). The original test arrays are not included in the supplied ZIP. The [reported scores](../../examples/reports/decoder_compare_table.csv) are not substitutes for test images and labels.

## Kuzushiji official test data

Obtain Kuzushiji-49 and Kuzushiji-Kanji from the [CODH dataset repository](https://github.com/rois-codh/kmnist). Use the original experiment's preprocessing and sample selection; the complete official data is not necessarily identical to the selected research evaluation subsets.

Attribution: "KMNIST Dataset" (created by CODH), adapted from "Kuzushiji Dataset" (created by NIJL and others), doi:10.20676/00000341; CC BY-SA 4.0.

## Distribution

Release only photographs and reference transcriptions whose redistribution is permitted. Keep the original unmodified test set privately for comparison. If only a permitted subset is published, identify the subset and do not compare its results directly against the original full test set. For large files use a GitHub Release or a separately documented data repository. No actual test image or transcription has been added in this change.
