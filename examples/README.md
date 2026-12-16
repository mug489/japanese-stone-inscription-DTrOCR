# Examples and experiments

## Run an example

- [Preprocessing.ipynb](Preprocessing.ipynb) — CPU demonstration of crop, CLAHE, stroke extraction and projection-based segmentation; uses a generated geometric placeholder, not a real inscription.
- [Mac evaluation](mac_eval/README.md) — original GPT-2 evaluation scripts and detector comparison.
- [Original experiment Python exports](../scripts/experiments/README.md) — 11 training, preprocessing and evaluation scripts.
- [Reports](reports/README.md) — tables, learning curves and results for the research experiments.

## Original training and evaluation notebooks

The original notebooks exist in the research archive, but are not yet published here. Descriptive notebook names (without date suffixes) and the intended execution order are listed below. These are planned publication names, not current download links.

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | stele_v8_prep_kaggle.ipynb | CPU log-intensity stroke extraction and shadow experiment (200k training columns) |
| 2 | stele_v10_prep_kaggle.ipynb | CPU generation of 800k synthetic training columns |
| 3 | stele_v10_kaggle.ipynb | GPU continued training of GPT-2 on the 800k-column dataset |
| 4 | stele_qwen16k_kaggle.ipynb | GPU Qwen/GPT-2 comparison |
| 5 | stele_gpt2_lr1e4_kaggle.ipynb | GPT-2 learning-rate comparison |
| 6 | stele_real_eval_kaggle.ipynb | Real-photo evaluation of the continued-training GPT-2 (800k columns) |
| 7 | stele_real_eval_qwen_kaggle.ipynb | Qwen real-photo evaluation |
| Experimental | stele_real_eval_qwen_detect_kaggle.ipynb | Qwen detector changes and reading-order evaluation; results in reports |
| Experimental | stele_page_eval_kaggle.ipynb | Page-level evaluation; not executed in provided records |

Kaggle input datasets, permitted fonts and checkpoints are needed for original experiments. See [reproduction](../docs/reproduction.md).

See [the experiment guide](../docs/experiment-guide.md) for original model and detector identifiers.
