# Publication notes

Repository organization follows the supplied Japanese OCR research repository (implementation, examples, reports, requirements and citation information). Its source files, license and citation metadata have not been copied wholesale. The original stone-inscription modules published earlier are preserved under dtrocr/. The CPU demonstration and smoke tests were newly authored for this repository.

## What is included

- [60 preprocessed photographs](../data/real_steles/README.md) with 25 nonblank transcription entries. The public CSV omits private links and preliminary AI drafts.
- [Eight synthetic examples](../data/synthetic/README.md) with images, NumPy arrays and labels.
- [Three Kaggle notebooks](../notebooks/README.md), [11 Python exports](../scripts/experiments/README.md) and the [detector extension](../dtrocr/detect_plus.py).

## Checkpoint inventory

The following checksums identify archived files. They come from storage metadata. These earlier models cannot replace the v10 or Qwen weights used in the final comparison.

| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| `model_strip_v6.pt` | 268834332 | `9a9b7c903419c24926f74e083ba64c06dbddafe4bc02316335c1c70bea56b876` |
| `model_strip_v7.pt` | 269178460 | `0ec45f96c95168e73fb1edf8e15fa7178b03ed755008d83359888dcbd861fa3b` |

The v9 notebook starts from `model_strip_v8.pt` by default. Later runs require `model_strip_v9.pt`, `model_strip_v10.pt` or `model_strip_qwen_trial.pt` depending on the stage. The full `syn_train_v9` and `syn_train_v10` arrays and metadata, original raw files, benchmark manifest and model binaries are not bundled. GPU training and benchmark OCR have not been rerun for this release.

The photographs, texts, fonts and third-party glyphs have separate sources. This repository does not assign a new license to them. See [Kuzushiji attribution](../data/kuzushiji/README.md).
