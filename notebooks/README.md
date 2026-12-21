# Kaggle and Colab notebooks

The 24 notebooks trace the experiments from the first decoder comparison to real photographs. They include unsuccessful runs such as v1 and v6. Each opening cell summarizes the experiment. Filename suffixes distinguish revisions. The full training arrays and checkpoints must be supplied separately.

The public v9 preparation and training notebooks and the Qwen detector comparison use [60 preprocessed images](../data/real_steles/index.md). Attach `transcriptions.csv` and `batch_output/final/` side by side in Kaggle. The detector comparison scores the 25 labeled images. See the [evaluation breakdown](../data/test/README.md).

## 1. Preliminary decoders

- [Compare GPT-2 decoders](01_preliminary_decoders/kuzushiji_decoder_comparison_kaggle.ipynb) — Compare small and extra-small decoders on Kuzushiji and regular kanji. The small model performed better. Training on regular kanji alone did not converge.
- [Repeat the decoder comparison](01_preliminary_decoders/kuzushiji_decoder_comparison_kaggle_v2.ipynb) — Adjust the training setup to address the failed regular-kanji stage and check whether the ranking persists. The small decoder still performed better.
- [Poster experiments](01_preliminary_decoders/poster_experiments_kaggle.ipynb) — Compare decoders across seeds, test preprocessing on degraded images and inspect representative predictions. Save the figures for the poster.

## 2. Single characters, v1–v4

- [v1 · Single-character synthetic inscriptions](02_synthetic_single_char_v1-v4/synthetic_stele_kaggle.ipynb) — Render known characters on real stone textures. Compare training on cursive characters alone with mixed training. The synthetic score was 0%. The decoding procedure differed from the reference implementation.
- [v2 · Correct token decoding](02_synthetic_single_char_v1-v4/synthetic_stele_kaggle_v2.ipynb) — Train with teacher forcing and decode one token at a time to support labels split into several tokens. Kuzushiji recognition improved, but the synthetic score remained 0%.
- [v3 · Extract strokes](02_synthetic_single_char_v1-v4/synthetic_stele_kaggle_v3.ipynb) — Convert stone images to white strokes on a black background. Compare the inputs with the earlier setup. Synthetic accuracy reached 3.9%.
- [v4 · Focus the character inventory](02_synthetic_single_char_v1-v4/synthetic_stele_kaggle_v4.ipynb) — Train on more examples per selected character and suppress texture noise. Synthetic accuracy reached 29.6%.

## 3. Column models, v6–v10

Files containing `_prep_` generate data on CPU. Run the training notebooks on GPU.

- [v6 · Read columns on Colab](03_column_models_v6-v10/stele_columns_colab_v6.ipynb) — Rotate vertical columns into 32 × 128 strips. The regular-script character score was only 5%.
- [v10 · Train on 800,000 columns](03_column_models_v6-v10/stele_v10_kaggle_1119.ipynb) — Combine the v9 batch with 400,000 new columns generated with a different seed. Continue from v9 for 16,000 steps and use the v8 test set. Regular script reached about 81%.
- [v10 · Prepare the second batch on CPU](03_column_models_v6-v10/stele_v10_prep_kaggle_1119.ipynb) — Generate another 400,000 columns using the same settings and a new random seed. Combine these with the v9 batch for training.
- [v7 · Compare segmentation with column recognition](03_column_models_v6-v10/stele_v7_kaggle.ipynb) — Plan A segments characters automatically and reads them with v4. Plan B reads 64 × 256 strips. Regular-script scores were 25% and 41% respectively.
- [v7 · Prepare data on CPU](03_column_models_v6-v10/stele_v7_prep_kaggle.ipynb) — Separate data generation from GPU training. Save the inputs required by the single-character and column experiments.
- [v8 · Continue from v7](03_column_models_v6-v10/stele_v8_kaggle.ipynb) — Start from Plan B, use log-intensity stroke extraction, simulate shadows and train on 200,000 columns. Regular script reached 66%.
- [v8 · Prepare data on CPU](03_column_models_v6-v10/stele_v8_prep_kaggle.ipynb) — Generate 200,000 columns with the new lighting and stroke extraction settings for continued training.
- [v9 · Train on 400,000 columns](03_column_models_v6-v10/stele_v9_kaggle_1117.ipynb) — Continue from v8 for 16,000 steps. Verify the checkpoint against the v8 test set at step zero. Regular script reached 77%. The public version reads the initial 60 photographs.
- [v9 · Prepare data on CPU](03_column_models_v6-v10/stele_v9_prep_kaggle.ipynb) — Generate 400,000 synthetic columns. This public version restricts the source photos to the initial 60 images in the transcription table.

## 4. Decoder comparison

The 12-hour Kaggle session limit required four runs. Resume from saved checkpoints.

- [GPT-2 · Repeat at a learning rate of 1e-4](04_decoder_comparison_qwen_gpt2/stele_gpt2_lr1e4_kaggle_1129.ipynb) — Change only the decoder learning rate. Keep the data order, batch size of 64, 16,000 steps and tests fixed. The regular-script score rose from 8.9% to 43.2%. Reuse the Qwen results.
- [Qwen2.5 and GPT-2 · First run](04_decoder_comparison_qwen_gpt2/stele_qwen16k_kaggle_1122.ipynb) — Compare decoder architectures on the same 800,000 training columns. Save progress to resume within the Kaggle session limit. This run covers the first 6,000 steps.
- [Qwen2.5 and GPT-2 · Runs two and three](04_decoder_comparison_qwen_gpt2/stele_qwen16k_kaggle_1124.ipynb) — Resume the comparison from 6,000 steps. This version corrects the vertical axis of the learning curve.
- [Qwen2.5 and GPT-2 · Final run](04_decoder_comparison_qwen_gpt2/stele_qwen16k_kaggle_1125-1.ipynb) — Select the checkpoint with the greatest step count, finish 16,000 Qwen steps and train GPT-2 at 5e-5. The regular-script scores were 92.8% for Qwen and 8.9% for GPT-2.

## 5. Evaluation on photographs

[Matched OCR models on 67 photographs](../examples/reports/paired_67/summary.csv) · [aggregate.py](../examples/reports/paired_67/aggregate.py)

**Historical comparison including the board (68 photos, GPT-2 v10)**

[Compare GPT-2 v10 and Qwen2.5 on 68 photographs](05_real_stele_eval/stele_real_eval_compare_gpt2_qwen.ipynb) · [CSV](../examples/reports/compare_68/summary.csv)

Of 70 transcribed photos in the workbook, 68 qualified. Two cursive photographs were excluded. Regular script accounts for 54 photos and 6,302 characters, and mixed script for 14 photos and 834 characters. The original 32 contribute 4,569 characters and the additional 36 contribute 2,567. Inputs comprise 19 alternate high-resolution views, six preprocessed images and 43 new photographs.

The recorded run used a reference table embedded in the notebook. All 68 normalized references and script labels matched the workbook. The public release omits the embedded table, private images and per-photo text. The 63 public transcriptions include two cursive entries and exclude seven references used here. The public files alone cannot reproduce the run.

- [Real photographs · GPT-2](05_real_stele_eval/stele_real_eval_kaggle_1122.ipynb) — Detect and read text with the trained GPT-2 column model. Compare predictions with the reference transcriptions for 32 photos. The v10 baseline produced 2,873 characters with 18.1% recall and 28.9% precision.
- [Real photographs · Qwen2.5 detector variants](05_real_stele_eval/stele_real_eval_qwen_detect_kaggle_1212.ipynb) — Hold the model fixed. Compare the baseline, reduce minimum fill from 0.6 to 0.3, remove isolated groups and finally order fragments from top to bottom within each right-to-left column. The recorded 32-photo results changed from 20.31% recall and 13.82% precision to 22.46% and 23.91%. The public notebook scores 25 preprocessed photos (3,627 characters). Its inputs differ from the historical 32 photos (4,569 characters).
- [Real photographs · Qwen2.5](05_real_stele_eval/stele_real_eval_qwen_kaggle_1207.ipynb) — Use the same photographs and detection conditions as the GPT-2 experiment. Baseline recall was 20.3% and precision was 13.8%.

## 6. Supplementary Mac evaluation

[Run the six detectors](06_mac_eval/README.md) with a trained GPT-2 checkpoint. The evaluation scripts are `evaluate.py` and `evaluate_projection.py`. The supporting modules are `detector.py`, `projection_detector.py` and `ocr.py`.

[Mac results](../examples/reports/real_photos_gpt2_six_detectors.csv) · [All results](../examples/reports/README.md) · [Qwen detector table](../examples/reports/real_photos_qwen_detection_variants.csv)
