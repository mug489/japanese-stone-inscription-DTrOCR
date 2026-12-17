# Reproduction guide

## Primary environment: Kaggle GPU

The main experiments used Kaggle Notebooks with NVIDIA T4 GPU acceleration and Python, PyTorch, Hugging Face Transformers, OpenCV and NumPy. Exact dependency versions are not yet pinned.

| Environment | Purpose |
|---|---|
| Kaggle GPU | GPT-2 training and continued training, Qwen2.5 comparison, main synthetic and real-photo OCR evaluations |
| CPU | Synthetic training-data generation, preprocessing and preliminary detector validation |
| Mac / Apple Silicon | Supplementary real-photo detector comparison using a trained GPT-2 checkpoint, without retraining |

## Kaggle experiment workflow

1. Create a Kaggle notebook and select a GPU accelerator in Settings for training and OCR evaluation.
2. Consult [data preparation](../data/README.md) and attach the required training and test datasets, permitted fonts, code and checkpoints.
3. Perform CPU preprocessing and synthetic column generation. The 800,000-column training dataset consists of two 400,000-column parts.
4. Train or continue training on Kaggle GPU. The Qwen2.5/GPT-2 comparison uses 16,000 steps, batch size 64 and decoder learning rate 5e-5; GPT-2 is also tested at 1e-4.
5. Evaluate synthetic columns and real photographs separately and compare with the [reported results](../examples/reports/README.md).
6. If needed, run the [supplementary Mac evaluation](../examples/mac_eval/README.md) with trained weights.

See the [11 Python exports of the original Kaggle experiments](../scripts/experiments/README.md). The [three published notebooks](../notebooks/README.md) read the original 60 preprocessed photographs. Full training data, weights and the historical test manifest are still required to reproduce the reported experiments. The reported scores come from the original runs.

## Local CPU demonstration

For a ready-made example, run the [notebook](../examples/Preprocessing.ipynb) with the dependencies in [requirements.txt](../requirements.txt). To process your own raw photo instead, replace `input.jpg` below with its path.

```bash
python -m pip install -r requirements-preprocessing.txt
python scripts/preprocess_image.py input.jpg output.png
```

This command saves the cropped, contrast-enhanced image.
