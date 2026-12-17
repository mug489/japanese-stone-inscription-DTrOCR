# Kaggle notebooks

These notebooks use the [60 public images](../data/real_steles/README.md). Attach the **contents of data/real_steles** as a Kaggle dataset, keeping `transcriptions.csv` beside `batch_output/final/`. Load only this folder as the photo source. Each notebook checks the 60 filenames before processing.

| Stage | Notebook | Additional inputs and outputs |
|---|---|---|
| 1 · Prepare | [v9 synthesis](stele_v9_prep_kaggle.ipynb) | CPU, [Kuzushiji](../data/kuzushiji/README.md) and fonts. Writes `syn_train_v9.npz` and `syn_train_v9.json` for 400,000 generation attempts. |
| 2 · Train | [v9 GPT-2](stele_v9_kaggle_1117.ipynb) | GPU, preparation output, fonts, Kuzushiji and `model_strip_v8.pt` by default. Saves `model_strip_v9.pt`. |
| Separate evaluation | [Qwen detector comparison](stele_real_eval_qwen_detect_kaggle_1212.ipynb) | GPU and `model_strip_qwen_trial.pt` at 16,000 steps. Compares four detection and reading-order settings without training. |

The first two notebooks form a sequence. The third uses a separately trained Qwen model. Use a fresh Kaggle session per notebook. Their setup cells download dependencies and the model loaders expect trusted checkpoint files.

The public versions retain the experiment logic but restrict photo selection to the supplied table. The original training run also used later textures. The original evaluation included additional photos and higher-resolution inputs. Scores from this 60-photo release cannot reproduce the [historical 32-photo benchmark](../data/test/README.md). Only rows with a nonblank `truth` are scored.

[Python exports](../scripts/experiments/README.md) · [CPU demo](../examples/Preprocessing.ipynb) · [Synthetic examples](../data/synthetic/README.md)
