# Examples and experiments

## Run an example

- [Preprocessing.ipynb](Preprocessing.ipynb) — CPU demonstration of crop, CLAHE, stroke extraction and projection-based segmentation; uses a generated geometric placeholder, not a real inscription.
- [Reports](reports/README.md) — tables, learning curves and results for the research experiments.

## Original training and evaluation notebooks

The original notebooks exist in the research archive, but are not yet published here. Their names and intended execution order are recorded below.

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | stele_v8_prep_kaggle.ipynb | CPU log-stroke and shadow experiment |
| 2 | stele_v10_prep_kaggle_1119.ipynb | CPU synthetic training columns |
| 3 | stele_v10_kaggle_1119.ipynb | GPU v10 continued training |
| 4 | stele_qwen16k_kaggle_1125.ipynb | GPU Qwen/GPT-2 comparison |
| 5 | stele_gpt2_lr1e4_kaggle_1129.ipynb | GPT-2 learning-rate comparison |
| 6 | stele_real_eval_kaggle_1122.ipynb | v10 real-photo evaluation |
| 7 | stele_real_eval_qwen_kaggle_1207.ipynb | Qwen real-photo evaluation |
| Experimental | stele_real_eval_qwen_detect_kaggle_1212.ipynb | CPU detector changes; formal GPU result not confirmed |
| Experimental | stele_page_eval_kaggle_1119b.ipynb | Page-level evaluation; not executed in provided records |

Kaggle input datasets, permitted fonts and checkpoints are needed for original experiments. See [reproduction](../docs/reproduction.md).
