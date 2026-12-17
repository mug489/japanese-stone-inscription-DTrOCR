# Reading Japanese stone inscriptions from photographs

How much of an inscription can a computer read from a photograph without a person marking the characters first? This is the English edition of the [Japanese research repository](https://github.com/mug489/thesis).

## Where to start

| Topic | Guide |
|---|---|
| Experiment results | [Results and discussion](examples/reports/README.md) |
| 67 source photographs and synthetic images | [Datasets](data/README.md) |
| How we simulate carved text | [Synthetic examples](data/synthetic/cpu_samples/README.md) |
| Images used for training | [Training samples](data/synthetic/train_samples/README.md) |
| Training and evaluation | [Notebook guide](notebooks/README.md) |
| Image processing and models | [OCR implementation](dtrocr/README.md) |

## Main results

### Synthetic inscriptions

| Column type | GPT-2 | Qwen2.5-0.5B | Qwen exact match |
|---|---:|---:|---:|
| Regular | 43.2% | 92.8% | 85.1% |
| Cursive | 26.2% | 69.1% | 45.9% |
| Mixed | 30.1% | 76.6% | 56.7% |

The two model columns show character scores (1 − CER) after 16,000 steps on the same data. In a separate experiment, GPT-2 reached about 81% on regular script after continued training from v7 through v10.

### Real photographs

The evaluation covered 32 photos with 4,569 reference characters. Of these photos, 26 show regular script and six show mixed script.

| Model | Output characters | Recall | Precision |
|---|---:|---:|---:|
| GPT-2 (v10) | 2,873 | 18.1% | 28.9% |
| Qwen2.5 | 6,714 | 20.3% | 13.8% |
| Qwen2.5 with improved column detection and reading order | 4,291 | 22.46% | 23.91% |

Recall measures the share of reference characters matched in order. Precision measures the share of output characters matched in order. These metrics cannot be compared directly with the synthetic character score. See the [evaluation inputs](data/test/README.md) for the photo breakdown.

## Environment

We trained and evaluated the main models on an NVIDIA T4 GPU on Kaggle. We generated synthetic data and preprocessed images on CPU. We also evaluated trained models on a Mac.

### Try preprocessing locally

Run `python -m pip install -r requirements.txt` from the repository root. The [dependency list](requirements.txt) also covers training and evaluation.

[preprocess_image.py](scripts/preprocess_image.py) locates the monument in a color photo, converts the crop to grayscale and adjusts its contrast. Replace `photo.jpg` with your own file path.

```bash
python scripts/preprocess_image.py photo.jpg outputs/stone.png
```

The [preprocessing tests](tests/README.md) run without a photograph.
