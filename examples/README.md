# Examples and experiments

## Main research environment: Kaggle GPU

Kaggle Notebooks with NVIDIA T4 GPU acceleration were used mainly for model training and OCR evaluation. The CPU demonstration and Mac evaluation below are supplementary; they are not the main research execution environment. See [Kaggle workflow](../docs/reproduction.md) and [original experiment Python exports](../scripts/experiments/README.md).

## Supplementary examples

- [Visual guide](../data/synthetic/README.md) — compare engraving, shadows and cursive scripts, or [generate eight examples](synthetic_demo.py).

- [Preprocessing.ipynb](Preprocessing.ipynb) — CPU demonstration of crop, CLAHE, stroke extraction and projection-based segmentation; uses a generated geometric placeholder, not a real inscription.
- [Mac evaluation](mac_eval/README.md) — supplementary GPT-2 evaluation scripts and detector comparison.
- [Original experiment Python exports](../scripts/experiments/README.md) — 11 training, preprocessing and evaluation scripts.
- [Reports](reports/README.md) — tables, learning curves and results for the research experiments.

## Original training and evaluation notebooks

The [three linked notebooks](../notebooks/README.md) are available for the original 60 images. Other names below describe the research sequence and are not downloads.

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | stele_v8_prep_kaggle.ipynb | CPU log-intensity stroke extraction and shadow experiment (200k training columns) |
| Before v10 | [v9 preparation](../notebooks/stele_v9_prep_kaggle.ipynb) and [v9 training](../notebooks/stele_v9_kaggle_1117.ipynb) | Generate the first 400k columns and train the GPT-2 checkpoint used to initialize v10 |
| 2 | stele_v10_prep_kaggle.ipynb | Generate 400k new columns on CPU, bringing the total to 800k with v9 |
| 3 | stele_v10_kaggle.ipynb | GPU continued training of GPT-2 on the 800k-column dataset |
| 4 | stele_qwen16k_kaggle.ipynb | GPU Qwen/GPT-2 comparison |
| 5 | stele_gpt2_lr1e4_kaggle.ipynb | GPT-2 learning-rate comparison |
| 6 | stele_real_eval_kaggle.ipynb | Kaggle GPU real-photo evaluation of the continued-training GPT-2 (800k columns) |
| 7 | stele_real_eval_qwen_kaggle.ipynb | Kaggle GPU Qwen real-photo evaluation |
| Experimental | [Qwen detector evaluation](../notebooks/stele_real_eval_qwen_detect_kaggle_1212.ipynb) | Qwen detector changes and reading-order evaluation; results in reports |
| Experimental | stele_page_eval_kaggle.ipynb | Page-level evaluation; not executed in provided records |

Kaggle input datasets, permitted fonts and checkpoints are needed for original experiments. See [reproduction](../docs/reproduction.md).

See [the experiment guide](../docs/experiment-guide.md) for original model and detector identifiers.
