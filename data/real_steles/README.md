# Original 60 stone photographs ／ 元の石碑写真60枚

[Photographs](batch_output/final/) · [Transcriptions (CSV)](transcriptions.csv) · [Photo index](index.md) · [How the photographs are used](../synthetic/README.md)

This collection contains 60 previously cropped, contrast-enhanced (CLAHE) photographs. The filenames match the original photo set. **25 photographs have a reference transcription and 35 have no usable text entry.** A missing transcription means the text has not been supplied. The image can still provide stone texture.

公開対象は当初の60枚です。正解表の写真名と実ファイルを照合しました。正解文は入力済みの内容を使用し、空欄をAIで補っていません。同じ石碑を別の角度から撮影した写真もあります。

| CSV column | Meaning |
|---|---|
| `photo` | Exact filename under `batch_output/final/` |
| `script` | Recorded script category. A blank means unspecified. |
| `truth` | Entered transcription. Read top to bottom within a column, from the right column to the left. ／ marks a column boundary and 〓 marks an unreadable character. |
| `note` | 横書き marks horizontal writing where indicated in the source sheet. |
| `status` | `provided` means nonblank text, which can be partial or uncertain. `missing` rows should be skipped when scoring. |

The CSV preserves the text as entered apart from surrounding whitespace. Private hyperlinks, working notes and preliminary AI readings are excluded. Do not apply cropping or CLAHE a second time. Keep photographs of the same monument together when creating new training and test splits.

The [32-photo benchmark](../test/README.md) used a different selection and resolution. Its 4,569 reference characters and published scores do not describe this folder.
