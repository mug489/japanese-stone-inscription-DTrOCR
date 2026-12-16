# Image Preprocessing and Evaluation for Historical Stone Inscription Recognition Using LLM-Based Decoder-Only OCR

An undergraduate research project adapting DTrOCR (Decoder-only Transformer for Optical Character Recognition) to historical Japanese stone inscriptions. The project investigates automatic image preprocessing, synthetic inscription data, vertical text detection, and comparison of Japanese GPT-2 and Qwen2.5 decoders.

**日本語：** 歴史的石碑の刻字を写真から読み取るための卒業研究です。研究の詳しい説明は [日本語研究ガイド](docs/README.md) をご覧ください。

## Overview

```mermaid
flowchart LR
 A[Stone photograph] --> B[Crop and CLAHE]
 B --> C[Column detection]
 C --> D[Stroke extraction and strip]
 D --> E[DTrOCR]
 E --> F[Text and evaluation]
 G[Synthetic columns and Kuzushiji] --> E
```

The OCR system uses 64 × 256 image strips and 8 × 8 patches (v7 onward). The goal is automatic reading without manually specifying character regions.

## Repository structure

| Directory | Description |
|---|---|
| [dtrocr/](dtrocr/README.md) | Research implementation: published preprocessing and baseline segmentation modules |
| [examples/](examples/README.md) | Executable examples and research notebook index |
| [examples/reports/](examples/reports/README.md) | Experimental reports, CSV/JSON and figures |
| [data/](data/README.md) | Dataset sources, preparation and availability |
| [docs/](docs/README.md) | Research background, methods, experiment history and reproducibility |
| [scripts/](scripts/preprocess_image.py) | Command-line preprocessing example |
| [tests/](tests/README.md) | CPU smoke tests |

## Getting started

```bash
git clone https://github.com/mug489/japanese-stone-inscription-DTrOCR.git
cd japanese-stone-inscription-DTrOCR
python -m pip install -r requirements.txt
python scripts/preprocess_image.py input.jpg output.png
```

For an interactive demonstration, open [Preprocessing.ipynb](examples/Preprocessing.ipynb). It demonstrates the published CPU modules, not full OCR.

## Experimental results

Selected synthetic columns, 16,000 training steps (character score = 1 − CER):

| Test | GPT-2 (lr 1e-4) | Qwen2.5-0.5B |
|---|---:|---:|
| Regular script | 43.2% | 92.8% |
| Kuzushiji | 26.2% | 69.1% |
| Mixed | 30.1% | 76.6% |

![Decoder comparison](examples/reports/figures/decoder_comparison.svg)

On 32 real vertical inscription photographs (4,569 reference characters), the continued-training GPT-2 v10 achieved LCS recall/precision of 18.1%/28.9%, while Qwen2.5 achieved 20.3%/13.8% (detector v2, single-character units, all predictions). The synthetic score and real-photo recall are different metrics. See [reports](examples/reports/README.md) for experiment settings, v1–v10 history, and CPU-only detector tests.

## Acknowledgments

This work follows Masato Fujitake's DTrOCR research and the Japanese OCR adaptation by D. Kim, N. Bogach and E. Pyshkin. See the [reference research repository](https://github.com/s1310036/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture). The adaptation acknowledges [Arvind Rajan's DTrOCR implementation](https://github.com/arvindrajan92/DTrOCR). We use PyTorch, OpenCV and Hugging Face Transformers, including [rinna Japanese GPT-2 small](https://huggingface.co/rinna/japanese-gpt2-small), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [CODH Kuzushiji datasets](https://github.com/rois-codh/kmnist).

## References

- Fujitake, M. DTrOCR: Decoder-only Transformer for Optical Character Recognition. WACV 2024.
- Kim, D., Bogach, N., Pyshkin, E. LLM for Japanese Text OCR: Automating Kuzushiji Recognition Using Decoder-Only OCR Architecture. Engineering Proceedings 143(1), 36, 2026.
- Clanuwat et al. Deep Learning for Classical Japanese Literature. arXiv:1812.01718, 2018.

## Availability

Research in progress. Published code currently covers preprocessing and baseline segmentation. Full training notebooks, final model implementation, checkpoints, raw photographs, and ground-truth transcriptions are not yet published; full reproduction is not possible from the repository alone. Results reflect the supplied records through December 14, 2026. The December 12 CPU candidate-count experiment is not a GPU OCR evaluation. Licensing and third-party redistribution terms must be reviewed before further release. See [publication notes](docs/publication-notes.md).
