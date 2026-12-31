# Reading Japanese stone inscriptions from photographs

[Thesis results](examples/reports/README.md#thesis-results) · [References](#references)

How much of an inscription can a computer read from a photograph without a person marking the characters first? This repository accompanies *Image Preprocessing and Evaluation for Historical Stone Inscription Recognition Using LLM-Based Decoder-Only OCR*. The submitted draft cites [revision 40e9aa8](https://github.com/mug489/japanese-stone-inscription-DTrOCR/tree/40e9aa88b8aa971b5042a37d66b9e0df8d628414).

[Japanese research repository](https://github.com/mug489/thesis)

## Where to start

| Topic | Guide |
|---|---|
| Experiment results | [Results and discussion](examples/reports/README.md) |
| 152 photo records, 145 public photographs and synthetic images | [Datasets](data/README.md) |
| How we simulate carved text | [Synthetic examples](data/synthetic/cpu_samples/README.md) |
| Images used for training | [Training samples](data/synthetic/train_samples/README.md) |
| Training and evaluation | [Notebook guide](notebooks/README.md) |
| Image processing and models | [OCR implementation](dtrocr/README.md) |

## Main results

### OCR results with a training pool of 799,955 synthetic columns

Both models drew from **799,955 synthetic inscription columns** (399,978 from v9 and 399,977 from v10). The pool contained 265,459 regular, 384,866 cursive and 149,630 mixed columns. Each training example had a 50% chance of being sampled from this pool with replacement. The other examples were assembled from Kuzushiji-Kanji and K49 images.

Figure 10(a) evaluates cropped inputs. “Clean regular” corresponds to “No stone” in the figure. [Figure 10(a) data and sources](examples/reports/paired_16k/figure10a.csv)

We trained both models for 16,000 updates with a batch size of 64 and a decoder learning rate of 5e-5. The training sequence and validation fingerprints match. Qwen2.5 scored higher on all five tests in this run.

| Test | Evaluation samples | Metric | GPT-2 | Qwen2.5-0.5B |
|---|---:|---|---:|---:|
| Regular | 322 | 1 − CER | 13.8% | 92.1% |
| Cursive | 324 | 1 − CER | 27.2% | 72.4% |
| Mixed | 341 | 1 − CER | 20.6% | 83.3% |
| Clean regular | 300 | 1 − CER | 21.3% | 95.9% |
| Kuzushiji-Kanji | 1352 | Exact match | 52.1% | 94.5% |

The cursive, mixed and Kuzushiji-Kanji rows use only kuzushiji images that no stage of training had used. In the first version of these tests, 90% of the kuzushiji kanji images set aside for testing had also been available when the synthetic training columns were made, because the images had been split twice with different character sets. The first scores (GPT-2, Qwen2.5) were 20.0% and 75.4% for cursive, 14.6% and 79.7% for mixed, and 53.7% and 96.8% for Kuzushiji-Kanji. The regular and clean regular tests use fonts and were not affected. [All test sets](examples/reports/paired_16k/unused_kuzushiji.csv)

[Scores, settings and earlier experiments](examples/reports/README.md)

### Matched OCR models on 64 photographs

The evaluation covers **64 photographs of stone inscriptions and 5,690 reference characters** (47 regular, 17 mixed). Both models trained for 16,000 OCR updates and read the same saved regions for each detector.

This evaluation replaces an earlier one on 67 photographs. We left out three photographs of printed information boards, corrected the reference text of one photograph that had the text of another monument, and gave photographs of the same monument the same script label.

| Model | Detector | Unit | Output | Recall | Precision | F1-score | CER ↓ |
|---|---|---|---|---:|---:|---:|---:|
| GPT-2 16k | improved | single | all | 5.43% | 15.82% | 8.09% | 105.36% |
| GPT-2 16k | improved | single | high | 3.51% | 32.26% | 6.34% | 97.63% |
| Qwen2.5 16k | improved | single | all | 12.20% | 10.35% | 11.20% | 146.73% |
| Qwen2.5 16k | improved | single | high | 9.82% | 46.58% | 16.23% | 91.67% |

[Figure 10(b–c) and Table 6](examples/reports/table6.csv) report percentages to one decimal place. For example, Qwen2.5 matched 694 of 6,708 output characters and 559 of 1,200 after filtering. Precision rose from 10.3% to 46.6% while recall fell from 12.2% to 9.8%. Both recall values use 5,690 reference characters.

We sum the reference, predicted and matching character counts across all 64 photographs. F1-score equals twice the total matches divided by the sum of reference and predicted characters.

The primary comparison uses the improved detector, single-character regions and all outputs. Qwen2.5 achieved **an F1-score of 11.20%** versus **8.09% for GPT-2**. GPT-2 had higher precision. Filtering Qwen2.5 outputs raised the F1-score to 16.23%, but 36 of 64 photos had zero matching characters.

[All 16 conditions and earlier runs](examples/reports/README.md) · [CSV](examples/reports/paired_64/summary.csv) · [Dataset](data/test/README.md)

## Environment

We trained and evaluated the main models on an NVIDIA T4 GPU on Kaggle. We generated synthetic data and preprocessed images on CPU. We also evaluated trained models on a Mac.

### Try preprocessing locally

Run `python -m pip install -r requirements.txt` from the repository root. The [dependency list](requirements.txt) also covers training and evaluation.

[preprocess_image.py](scripts/preprocess_image.py) locates the monument in a color photo, converts the crop to grayscale and adjusts its contrast. Replace `photo.jpg` with your own file path.

```bash
python scripts/preprocess_image.py photo.jpg outputs/stone.png
```

The [preprocessing tests](tests/README.md) run without a photograph.

## References

The midterm presentation cited the original DTrOCR paper (3), its application to Japanese cursive text (4), and the Kuzushiji dataset paper (2).

| No. | Paper | Connection to this study |
|---|---|---|
| 1 | T. Clanuwat, A. Lamb and A. Kitamoto. [KuroNet: Pre-Modern Japanese Kuzushiji Character Recognition with Deep Learning](https://arxiv.org/abs/1910.09433). ICDAR, 2019, pp. 607–614. | Locating and recognizing cursive characters on a page. |
| 2 | T. Clanuwat et al. [Deep Learning for Classical Japanese Literature](https://arxiv.org/abs/1812.01718). 2018. | Source of the [Kuzushiji datasets](data/kuzushiji/README.md) used for training and evaluation. |
| 3 | M. Fujitake. [DTrOCR: Decoder-Only Transformer for Optical Character Recognition](https://arxiv.org/abs/2308.15996). WACV, 2024, pp. 8025–8035. | The [OCR model](dtrocr/model.py) feeds image patches to a decoder that generates text. |
| 4 | D. Kim, N. Bogach and E. Pyshkin. [LLM for Japanese Text OCR: Automating Kuzushiji Recognition Using Decoder-Only OCR Architecture](https://www.mdpi.com/2673-4591/143/1/36). *Engineering Proceedings* 143(1), 36, 2026. | Japanese GPT-2 adaptation of DTrOCR for kuzushiji. This study applies the approach to carved text. |
| 5 | A. Jain and J. Ahn. [InscriberNet: A Novel Framework for Chinese Character Recognition in Stone Inscriptions using CNNs and Swin Transformer](https://isprs-archives.copernicus.org/articles/XLVIII-M-9-2025/629/2025/isprs-archives-XLVIII-M-9-2025-629-2025.html). *ISPRS Archives* XLVIII-M-9-2025, pp. 629–636, 2025. | Related work on recognizing Chinese characters carved in stone. |
| 6 | P. Jena et al. [Unveiling Text in Challenging Stone Inscriptions: A Character-Context-Aware Patching Strategy for Binarization](https://arxiv.org/abs/2601.03609). 2026. | Separating faint inscription strokes from an uneven stone surface. |
| 7 | A. Sharma et al. [EpiSAM: Character Segmentation in Challenging Stone Inscriptions](https://arxiv.org/abs/2606.28859). 2026. | Character segmentation on weathered stone. Our [detector](dtrocr/realread.py) searches for vertical columns at multiple scales. |
| 8 | M. Jaderberg et al. [Synthetic Data and Artificial Neural Networks for Natural Scene Text Recognition](https://arxiv.org/abs/1406.2227). 2014. | Rendering known text to generate labeled training examples. |
| 9 | A. Gupta, A. Vedaldi and A. Zisserman. [Synthetic Data for Text Localisation in Natural Images](https://arxiv.org/abs/1604.06646). CVPR, 2016, pp. 2315–2324. | Combining text with photographic backgrounds. Our [examples](data/synthetic/README.md) use textures sampled from real stones. |
| 10 | Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). 2024. | Background on the Qwen2.5-0.5B decoder in the [comparison with GPT-2](examples/reports/decoder_compare_table.csv). |
