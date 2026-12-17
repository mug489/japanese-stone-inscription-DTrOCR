# Datasets

| Dataset | Purpose | Availability |
|---|---|---|
| Kuzushiji-Kanji / K-49 | Cursive character training and evaluation | Obtain separately from CODH |
| Synthetic inscription columns | Synthetic OCR training and evaluation | [Eight illustrated samples with labels and arrays](synthetic/README.md). Full training arrays unavailable. |
| Real monument photographs | Real-world evaluation and stone textures | [67 source photographs](real_steles/index.md) and 60 preprocessed versions |
| Ground truth | Real inscription evaluation | 32 transcriptions across the [initial 60 photos](real_steles/transcriptions.csv) (25 labeled) and the [seven additional photos](real_steles/transcriptions_additional.csv) (all labeled) |

Training and test materials are separated by stone photograph, font and cursive glyph source. Check that different photographs of the same monument do not leak across splits. Real-photo references use human transcription and attributed published transcriptions, not AI-generated readings.

Photographs, transcriptions, fonts and model weights require review of redistribution permissions, licenses, personal information and photographic metadata. Private Kaggle or Google Drive links are not published. Large assets may require separate distribution.

## Evaluation datasets

See [test dataset structure and availability](test/README.md) for the 32 real photographs, synthetic columns, official Kuzushiji data, and image/label layout. Aggregate experiment results are not test inputs.

The [file guide](../docs/file-guide.md) distinguishes dataset summaries from experimental result tables.
