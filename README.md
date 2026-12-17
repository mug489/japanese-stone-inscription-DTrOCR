# Image Preprocessing and Evaluation for Historical Stone Inscription Recognition Using LLM-Based Decoder-Only OCR

An undergraduate research project adapting DTrOCR (Decoder-only Transformer for Optical Character Recognition) to historical Japanese stone inscriptions. The project investigates automatic image preprocessing, synthetic inscription data, vertical text detection, and comparison of Japanese GPT-2 and Qwen2.5 decoders.

**Start here** · [Research overview](docs/overview.md) · [See synthetic images](data/synthetic/README.md) · [Try the CPU demo](#cpu-demo) · [View results](examples/reports/README.md) · [References](#references) · [Find a file](docs/file-guide.md)

The CPU demo generates its own image and locates text candidates. Reading the text requires trained OCR weights, which are not included. You can inspect the recorded results without running the experiments.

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

The OCR system uses 64 × 256 image strips and 8 × 8 patches for the larger-input column-recognition models. The goal is automatic reading without manually specifying character regions.

## How do we create labeled training images?

We choose a text such as **石碑** before making the image. A real photograph supplies the stone texture. We render the chosen characters on that texture, extract the strokes and rotate the column into a horizontal image. This gives us an image and a known answer without manually transcribing the source stone. See [references 8 and 9](#references) for earlier work on synthetic text.

![石碑 from a font mask to a synthetic inscription, extracted strokes and the final OCR input](data/synthetic/pipeline.png)

[Compare carving styles, shadows, column lengths and cursive writing](data/synthetic/README.md) · [Browse the 60 source photographs](data/real_steles/index.md) · [Open the reference CSV](data/real_steles/transcriptions.csv)

To follow the example in [synthetic_demo.py](examples/synthetic_demo.py), look for three functions in [synth.py](dtrocr/synth.py). `make_synthetic_column_items` renders the letters, `stroke_map_rect` extracts the strokes and `to_strip` rotates the column 90° counterclockwise so that the first character appears on the left.

## What is being compared?

The system has two separate components: a **text detector**, which finds candidate inscription regions in the photograph, and an **OCR model**, which converts those regions to text. Changing the detector does not retrain the OCR model.

| Component | Method | Meaning |
|---|---|---|
| OCR model | Continued-training GPT-2 (800k synthetic columns) | Japanese GPT-2 small, trained progressively with larger synthetic datasets, log-intensity stroke extraction and 64 × 256 strips |
| OCR model | Fresh GPT-2 comparison model | Same decoder family with a newly initialized image-input stage, trained for 16,000 steps on the comparison dataset |
| OCR model | Qwen2.5-0.5B comparison model | Pretrained Qwen language model with a new image-input stage, trained for the same number of steps |
| Text detector | Projection-based detection | Locates columns using sums of stroke pixels across the image |
| Text detector | Multi-scale detection | Searches locally at nine assumed character sizes and two stroke polarities |
| Text detector | Multi-scale detection + group filtering + reading-order correction | Relaxes the column fill threshold, removes small isolated column groups and corrects vertical reading order |

The original experiment identifiers (such as OCR v10 and detector v2) are different numbering systems. See [method and identifier guide](docs/experiment-guide.md) for their exact meanings.

## Repository structure

**[Complete file guide](docs/file-guide.md)** — an index of the published files, including source code, experiment outputs and dataset documentation.

| Directory | Description |
|---|---|
| [dtrocr/](dtrocr/README.md) | Research implementation: preprocessing, synthetic data, column detection and decoder model definitions |
| [examples/](examples/README.md) | CPU preprocessing and synthetic image generation |
| [notebooks/](notebooks/README.md) | Kaggle notebooks for v9 preparation, GPT-2 training and Qwen detector comparison |
| [examples/reports/](examples/reports/README.md) | Experimental reports, CSV/JSON and figures |
| [data/](data/README.md) | Dataset sources, preparation and availability |
| [docs/](docs/README.md) | Research background, methods, experiment history and reproducibility |
| [scripts/](scripts/) | [Preprocess one photo](scripts/preprocess_image.py) or [inspect the 11 Kaggle exports and their inputs](scripts/experiments/README.md) |
| [tests/](tests/README.md) | CPU smoke tests |

## Experimental environment

**Kaggle Notebooks with NVIDIA T4 GPU acceleration were the primary research environment.** Model training, continued training, decoder comparisons and the main OCR evaluations were conducted mainly on Kaggle GPUs. CPU processing was used for synthetic data generation, image preprocessing and preliminary detector experiments. Mac / Apple Silicon evaluation was supplementary, using an already trained GPT-2 model rather than training it again.

| Environment | Purpose |
|---|---|
| Kaggle GPU (NVIDIA T4) | Main OCR training and evaluation |
| CPU | Synthetic image generation, preprocessing and preliminary detector validation |
| Mac (Apple Silicon) | Supplementary real-photo detector comparison using a trained checkpoint |

See [Kaggle experiment workflow](docs/reproduction.md) and [original experiment code](scripts/experiments/README.md).

## CPU demo

Run these commands to check the installation. The three tests generate their own inputs.

```bash
git clone https://github.com/mug489/japanese-stone-inscription-DTrOCR.git
cd japanese-stone-inscription-DTrOCR
python -m pip install -r requirements-preprocessing.txt
python -m unittest discover -s tests -v
```

**Without a photo**, launch [Preprocessing.ipynb](examples/Preprocessing.ipynb) from the repository root and run all cells. The notebook creates a geometric sample in `outputs/demo_input.png` and displays the crop, columns and candidate boxes.

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook examples/Preprocessing.ipynb
```

**With your own photo**, replace `input.jpg` with its path. The command saves a contrast-enhanced grayscale image. If it prints `crop box (working resolution): None`, it processed the whole image.

```bash
python scripts/preprocess_image.py input.jpg outputs/preprocessed.png
```

## Experimental results

[Synthetic columns](examples/reports/decoder_compare_table.csv) at 16,000 training steps (character score = 1 − CER). The GPT-2 model here starts with a fresh image-input stage. The [real-photo comparison](examples/reports/real_stele_overview.csv) below uses the continued-training GPT-2 model.

| Test | GPT-2 (lr 1e-4) | Qwen2.5-0.5B |
|---|---:|---:|
| Regular script | 43.2% | 92.8% |
| Cursive (Kuzushiji) | 26.2% | 69.1% |
| Mixed | 30.1% | 76.6% |

![Decoder comparison](examples/reports/figures/decoder_comparison.svg)

On 32 real vertical inscription photographs (4,569 reference characters), the continued-training GPT-2 model using 800,000 synthetic columns achieved LCS recall/precision of 18.1%/28.9%, while Qwen2.5 achieved 20.3%/13.8% (multi-scale detection, single-character units, all predictions). The synthetic score and real-photo recall are different metrics.

In an additional evaluation using the same Qwen2.5 model, filtering small column groups and correcting reading order increased the LCS match count from 928 to 1,026 (recall 20.31% → 22.46%, precision 13.82% → 23.91%). A supplementary Mac evaluation with the continued-training GPT-2 model found that the original multi-scale detector (831 matched characters) outperformed the stricter-filter detector with added candidates (801) and its log-intensity variant (746) on real photographs. The Mac and Kaggle results do not isolate the effect of the decoder. See [reports](examples/reports/README.md) for experiment settings, the model development history, and CPU-only detector tests.

## Acknowledgments

This project builds on Masato Fujitake’s DTrOCR and its application to Japanese cursive writing by Damir Kim, Natalia Bogach and Evgeny Pyshkin. The Japanese OCR project credits [Arvind Rajan’s DTrOCR implementation](https://github.com/arvindrajan92/DTrOCR).

- [Authors’ repository linked in the paper](https://github.com/KimDamir/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture) · [ETLTC branch consulted for this project](https://github.com/s1310036/LLM-for-Japanese-Text-OCR-Automating-Kuzushiji-Recognition-Using-Decoder-only-OCR-Architecture/tree/ETLTC)
- [rinna Japanese GPT-2 small](https://huggingface.co/rinna/japanese-gpt2-small) · [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [CODH Kuzushiji datasets](https://github.com/rois-codh/kmnist)

## References

Numbers follow the thesis introduction. For the OCR architecture, start with [Fujitake (3)](https://openaccess.thecvf.com/content/WACV2024/papers/Fujitake_DTrOCR_Decoder-Only_Transformer_for_Optical_Character_Recognition_WACV_2024_paper.pdf) and [Kim et al. (4)](https://doi.org/10.3390/engproc2026143036).

| No. | Paper | Connection to this study |
|---|---|---|
| 1 | T. Clanuwat, A. Lamb and A. Kitamoto. [KuroNet: Pre-Modern Japanese Kuzushiji Character Recognition with Deep Learning](https://arxiv.org/abs/1910.09433). ICDAR, 2019, pp. 607–614. | Locating and recognizing cursive characters on a page. |
| 2 | T. Clanuwat et al. [Deep Learning for Classical Japanese Literature](https://arxiv.org/abs/1812.01718). 2018. | Source of the [Kuzushiji datasets](data/kuzushiji/README.md) used for training and evaluation. |
| 3 | M. Fujitake. [DTrOCR: Decoder-Only Transformer for Optical Character Recognition](https://openaccess.thecvf.com/content/WACV2024/papers/Fujitake_DTrOCR_Decoder-Only_Transformer_for_Optical_Character_Recognition_WACV_2024_paper.pdf). WACV, 2024, pp. 8025–8035. | The [OCR model](dtrocr/model.py) feeds image patches to a decoder that generates text. |
| 4 | D. Kim, N. Bogach and E. Pyshkin. [LLM for Japanese Text OCR: Automating Kuzushiji Recognition Using Decoder-Only OCR Architecture](https://doi.org/10.3390/engproc2026143036). *Engineering Proceedings* 143(1), 36, 2026. | Japanese GPT-2 adaptation of DTrOCR for kuzushiji. This study applies the approach to carved text. |
| 5 | A. Jain and J. Ahn. [InscriberNet: A Novel Framework for Chinese Character Recognition in Stone Inscriptions using CNNs and Swin Transformer](https://doi.org/10.5194/isprs-archives-XLVIII-M-9-2025-629-2025). *ISPRS Archives* XLVIII-M-9-2025, pp. 629–636, 2025. | Related work on recognizing Chinese characters carved in stone. |
| 6 | P. Jena et al. [Unveiling Text in Challenging Stone Inscriptions: A Character-Context-Aware Patching Strategy for Binarization](https://arxiv.org/abs/2601.03609). 2026. | Separating faint inscription strokes from an uneven stone surface. |
| 7 | A. Sharma et al. [EpiSAM: Character Segmentation in Challenging Stone Inscriptions](https://arxiv.org/abs/2606.28859). 2026. | Character segmentation on weathered stone. Our [detector](dtrocr/realread.py) searches for vertical columns at multiple scales. |
| 8 | M. Jaderberg et al. [Synthetic Data and Artificial Neural Networks for Natural Scene Text Recognition](https://arxiv.org/abs/1406.2227). 2014. | Rendering known text to generate labeled training examples. |
| 9 | A. Gupta, A. Vedaldi and A. Zisserman. [Synthetic Data for Text Localisation in Natural Images](https://openaccess.thecvf.com/content_cvpr_2016/papers/Gupta_Synthetic_Data_for_CVPR_2016_paper.pdf). CVPR, 2016, pp. 2315–2324. | Combining text with photographic backgrounds. Our [examples](data/synthetic/README.md) use textures sampled from real stones. |
| 10 | Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). 2024. | Background on the Qwen2.5-0.5B decoder in the [comparison with GPT-2](examples/reports/decoder_compare_table.csv). |

## Availability

The [60-photo collection](data/real_steles/README.md) contains 25 entered transcriptions and 35 blank entries. The historical results above used a separate [32-photo evaluation set](data/test/README.md). The [eight demonstration strips](data/synthetic/demo/) illustrate the input format. The full training arrays, benchmark inputs and trained checkpoints are not bundled. See [availability and model records](docs/publication-notes.md).
