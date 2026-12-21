# Reading Japanese stone inscriptions from photographs

[References](#references)

How much of an inscription can a computer read from a photograph without a person marking the characters first? This is the English edition of the [Japanese research repository](https://github.com/mug489/thesis).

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

### Matched training on synthetic columns

We trained both models for 16,000 updates with a batch size of 64 and a decoder learning rate of 5e-5. The training sequence and validation fingerprints match. Qwen2.5 scored higher on all five tests in this run.

| Test | Samples | Metric | GPT-2 | Qwen2.5-0.5B |
|---|---:|---|---:|---:|
| Regular | 322 | 1 − CER | 13.8% | 92.1% |
| Cursive | 325 | 1 − CER | 20.0% | 75.4% |
| Mixed | 340 | 1 − CER | 14.6% | 79.7% |
| Clean regular | 300 | 1 − CER | 21.3% | 95.9% |
| Kuzushiji-Kanji | 1000 | Exact match | 53.7% | 96.8% |

[Scores, settings and earlier experiments](examples/reports/README.md)

### Real photographs

The 68-photo results below use earlier checkpoints, including GPT-2 v10. Real-photo results for the paired models are pending.

The earlier comparison used **68 photographs and 7,136 reference characters** (54 regular and 14 mixed). Both models read the same detected regions for each detector. The 68 photos include the original 32 and 36 more.

The table shows the improved detector with one character per region. The confidence threshold is −0.5.

| Model | Detector | Unit | Output filter | Output | Matches | Recall | Precision | F1 | CER |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| GPT-2 v10 | improved | single | all | 4058 | 1537 | 21.54% | 37.88% | 27.46% | 92.39% |
| GPT-2 v10 | improved | single | high confidence | 2262 | 1451 | 20.33% | 64.15% | 30.88% | 81.81% |
| Qwen2.5 | improved | single | all | 8170 | 1709 | 23.95% | 20.92% | 22.33% | 125.87% |
| Qwen2.5 | improved | single | high confidence | 2485 | 1575 | 22.07% | 63.38% | 32.74% | 80.23% |

The highest F1 across 16 conditions was **32.74%** for Qwen2.5 with improved detection, single-character recognition and confidence filtering. Keeping all predictions in that setting gave the highest recall (23.95%). GPT-2 with improved detection and high-confidence groups of up to four characters gave the highest precision (78.93%).

[All 16 conditions](examples/reports/README.md) · [Evaluation data](data/test/README.md) · [Comparison notebook](notebooks/05_real_stele_eval/stele_real_eval_compare_gpt2_qwen.ipynb)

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
