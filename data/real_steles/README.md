# Stone photographs

[Photo index](index.md) · [Source photographs](original/) · [Preprocessed images](batch_output/final/) · [Evaluation inputs](../test/README.md)

The collection contains **67 source photographs**. There are 32 reference transcriptions. The other 35 photos can supply stone textures but are excluded from scoring.

| Set | Source photos | With text | Without text | Transcriptions |
|---|---:|---:|---:|---|
| Initial | 60 | 25 | 35 | [transcriptions.csv](transcriptions.csv) |
| Additional | 7 | 7 | 0 | [transcriptions_additional.csv](transcriptions_additional.csv) |
| Total | 67 | 32 | 35 | |

The initial 60 photos also have cropped, contrast-enhanced versions. Many source files were resized to 1,024 pixels on the long side. The seven additional photos show regular script and retain their capture resolution. The source files omit location and capture-time metadata.

## Matching photos to text

The initial CSV names the preprocessed files. Their source filenames omit `_clahe` and may have a different extension. The [index](index.md) pairs each source with its processed version where available. The additional CSV names source files directly.

| CSV column | Meaning |
|---|---|
| `photo` | Filename under `batch_output/final/` (initial) or `original/` (additional) |
| `script` | Recorded script category. A blank means unspecified. |
| `truth` | Entered transcription. Read top to bottom within a column, from the right column to the left. ／ marks a column boundary and 〓 marks an unreadable character. |
| `note` | 横書き marks horizontal writing where indicated in the source sheet. |
| `status` | Initial CSV only. `provided` means nonblank text, which can be partial or uncertain. `missing` rows should be skipped when scoring. |

The CSV preserves the text as entered apart from surrounding whitespace. Private hyperlinks, working notes and preliminary AI readings are excluded. Skip blank references. Do not repeat cropping or CLAHE on the processed files. Keep photographs of the same monument together when creating new training and test splits.

The [32-photo evaluation](../test/README.md) used six public CLAHE images, the seven additional photographs and 19 alternate high-resolution photos that are unavailable. The public notebook scores only the 25 labeled CLAHE images.
