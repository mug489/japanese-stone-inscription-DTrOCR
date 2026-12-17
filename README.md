# Reading Japanese stone inscriptions from photographs

[日本語版](https://github.com/mug489/thesis) · [日本語で処理を追う](docs/overview-ja.md) · [日本語で結果を読む](docs/overview-ja.md#結果をどう読むか) · [Method](#from-stone-to-text) · [Results](#experimental-results) · [CPU demo](#cpu-demo) · [File guide](docs/file-guide.md) · [References](#references)

**Can a computer find and read a vertical inscription without anyone marking the characters first?** This undergraduate thesis tests optical character recognition (OCR) on Japanese stone monuments. Shadows can hide a groove, and a crack can look like a stroke. The system has to decide both **where the writing is** and **what it says**.

| Research question | What we found |
|---|---|
| [Can the model read a cropped column?](#how-well-did-the-models-read-synthetic-columns) | Qwen2.5 read **85.1%** of 322 synthetic regular-script columns without a single error. |
| [Can it recover an inscription from a photo?](#what-happened-on-real-photographs) | Across 32 photographs, the system matched **1,026 of 4,569 characters** in order. Correcting the reading order accounted for 120 additional matches. |

The first test scores whole columns. The second counts individual characters and includes the task of finding them.

## From stone to text

1. **Find the stone.** Suppress green vegetation and blue sky, select a likely monument, then increase local contrast to reveal faint grooves.
2. **Find the writing.** Look for vertical groups of strokes at different sizes. Read from top to bottom within each column, starting with the rightmost column.
3. **Read each region.** Turn a character or a short column into a horizontal image. A decoder-only Transformer called DTrOCR generates text one token at a time.
4. **Check the reading.** Compare the output with a human transcription, keeping track of both missing and extra characters.

![A photograph of 庚申供養塔 with stroke strength, selected pixels and boxes drawn by the baseline detector](examples/reports/figures/detection_example.png)

**Why is this difficult?** The reference text for [this photo](data/real_steles/batch_output/final/05346232-3D0D-4CF8-B331-788BB2AEE242_clahe.jpg) contains five characters, **庚申供養塔**. The simple detector in the [CPU demo](examples/Preprocessing.ipynb) drew eight red boxes. Some cover plants on the left. Others group several characters together. A box is only a guess about where to read.

### Why reading order matters

Suppose a vertical column splits into two regions. The lower one sits slightly farther right. If the system starts with the rightmost region, it reads 若松 before 会津. Grouping the two regions into one column lets it read from the top down.

![Illustration of an eight-character inscription. Sorting fragments vertically changes 若松会津 to 会津若松 and raises in-order matches from six to eight.](examples/reports/figures/reading_order.svg)

The numbers show the order in which the system visits each region. This is a [worked example](docs/overview.md#why-can-the-right-characters-appear-in-the-wrong-order). The [experiment below](#what-happened-on-real-photographs) measures the effect on actual photographs.

[Follow each step in the code](docs/overview.md) · [Read the method](docs/method.md)

## Where do the training labels come from?

Start with the word **石碑** (“stone monument”). Sample the surface of a real stone, then render the chosen characters on it. The answer is known before the image is made. This makes it possible to train on many examples even when few real photographs have transcriptions.

![The characters 石碑 rendered on stone, converted to a stroke map and rotated into an OCR input](data/synthetic/pipeline.png)

The first panel is the design. The third shows which strokes the software recovered from the textured image. The model sees the last panel. Rotating the column 90° to the left puts 石 first. Black space fills the unused width.

[Compare carving styles, shadows and cursive writing](data/synthetic/README.md) · [Browse all 67 photographs](data/real_steles/index.md) · [Reference text for the initial set](data/real_steles/transcriptions.csv) · [Seven additional transcriptions](data/real_steles/transcriptions_additional.csv)

## Experimental results

### How well did the models read synthetic columns?

Both models trained for 16,000 steps. The score below is **1 − character error rate**. Each added, missing or replaced character lowers the score. A score of 92.8% does not mean 92.8% of whole columns were perfect.

| Writing style | Test columns | Japanese GPT-2 | Qwen2.5-0.5B |
|---|---:|---:|---:|
| Regular | 322 | 43.2% | 92.8% |
| Cursive (kuzushiji) | 333 | 26.2% | 69.1% |
| Mixed | 335 | 30.1% | 76.6% |

For regular script, Qwen2.5 read **85.1% of entire columns** without an error. The table uses GPT-2 at a learning rate of 0.0001 and Qwen2.5 at 0.00005. [All test conditions and exact matches](examples/reports/decoder_compare_table.csv)

### What happened on real photographs?

The real-photo evaluation used **32 photographs with 4,569 reference characters**. Here the system also had to find the writing. A match counts when the character appears in the correct relative order.

![In-order matches across four detector settings, starting at 928 and ending at 1,026](examples/reports/figures/real_matches.svg)

Each row adds one change. Allowing more gaps recovered 30 additional matches. Removing isolated groups then cut output by 2,918 characters but lost 52 matches. **Correcting the reading order added 120 matches**, from 906 to 1,026, while keeping the output length at 4,291. The overall gain from the first to the last setting was 98.

| Question about the final setting | Calculation | Result |
|---|---:|---:|
| How much of the reference did we recover? (Recall) | 1,026 / 4,569 | **22.46%** |
| How much of the output matched? (Precision) | 1,026 / 4,291 | **23.91%** |

Most of the inscription text remains unrecovered. The totals alone cannot separate missed regions, incorrect readings and ordering errors.

[Compare all four settings](examples/reports/README.md#real-photographs) · [Check the arithmetic](docs/evaluation.md) · [Open the source data](examples/reports/real_photos_qwen_detection_variants.csv)

## CPU demo

The [interactive notebook](examples/Preprocessing.ipynb) shows how the detector finds columns and character candidates. It starts with a simple pattern, then lets you try a photograph from the collection. No GPU or trained model is needed for these steps.

```bash
git clone https://github.com/mug489/japanese-stone-inscription-DTrOCR.git
cd japanese-stone-inscription-DTrOCR
python -m pip install -r requirements.txt
python -m jupyter notebook examples/Preprocessing.ipynb
```

For a new, unprocessed photo, replace `input.jpg` with its path. This command saves a grayscale image. A crop box of `None` means it used the entire photograph.

```bash
python scripts/preprocess_image.py input.jpg outputs/preprocessed.png
```

## Repository structure

| Goal | Start here |
|---|---|
| Understand the research | [Overview](docs/overview.md) · [Method](docs/method.md) · [Research notes](docs/README.md) |
| Inspect the code | [Core modules](dtrocr/README.md) · [Examples](examples/README.md) · [CPU tests](tests/README.md) |
| Check the results | [Tables and figures](examples/reports/README.md) · [Model and detector versions](docs/experiment-guide.md) |
| Inspect the data | [Datasets](data/README.md) · [Eight labeled examples](data/synthetic/demo/) |
| Follow the training procedure | [Kaggle notebooks](notebooks/README.md) · [11 experiment exports](scripts/experiments/README.md) · [Reproduction guide](docs/reproduction.md) |

## Availability

The thesis is titled *Image Preprocessing and Evaluation for Historical Stone Inscription Recognition Using LLM-Based Decoder-Only OCR*.

The [public collection](data/real_steles/README.md) contains **67 source photographs**, 32 with reference text and 35 without. The 60 preprocessed images are derived from the initial 60 photographs. The [32-photo evaluation](data/test/README.md) used six of those preprocessed images, seven additional photographs and 19 separate high-resolution photographs of the same monuments. Those 19 files remain unavailable, so the public collection alone cannot reproduce the reported scores.

Training and the main OCR evaluations ran on Kaggle with NVIDIA T4 GPUs. The [Mac evaluation](examples/mac_eval/README.md) tested detectors with an existing GPT-2 model. Full OCR requires [trained weights and other inputs](docs/publication-notes.md) that are absent from this repository.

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
