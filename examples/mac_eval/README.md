# Supplementary real-photo evaluation on Mac / Apple Silicon

The primary research environment was Kaggle GPU, not Mac. These supplementary evaluation scripts compare six detectors using the already trained GPT-2 checkpoint (800,000 synthetic columns); GPU01 compares the multi-scale baseline, stricter density filtering with added candidates (CPU17), and its log-intensity variant (CPU21), while GPU02 evaluates projection-based variants. No retraining is involved. See [main Kaggle workflow](../../docs/reproduction.md).

Install requirements.txt in this directory. The scripts expect the original modules rawprep.py, synth.py, segment.py and realread.py in their import path. From the repository root:

```sh
python -m pip install -r examples/mac_eval/requirements.txt
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate.py --help
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate_projection.py --help
```

## Check the inputs

The [manifest template](../../data/test/real_steles_manifest_template.csv) contains only the header. Both scripts validate the entire [32-photo dataset](../../data/test/README.md) before applying `--limit`. Each row needs a unique `key`, a distinct `image_path` relative to `--photos`, and an `input_type` of `raw` or `clahe`. Each `n_truth` must equal the length of the normalized `truth` string, totaling 4,569 characters.

With the original inputs in the documented layout, check the manifest and file paths without loading a model.

```sh
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate.py \
  --photos data/test/real_steles/images \
  --manifest data/test/real_steles/manifest.csv --check
```

## Run order

1. Run `evaluate.py` with the same photo and manifest paths, replacing `--check` with `--model checkpoints/model_strip_v10.pt --out outputs/multiscale`. Omit `--limit` for the full reference run.
2. Run `evaluate_projection.py` with the same inputs and settings. Use `--out outputs/projection --reference outputs/multiscale/run_info.json` so it can verify the first run. Each run needs a fresh output directory.

The complete 32-photo inputs, manifest and checkpoint are unpublished. The [60-image source collection](../../data/real_steles/README.md) has a different layout and selection. See the [recorded results](../reports/real_photos_gpt2_six_detectors.csv) to compare all six detectors without rerunning OCR.

## File guide

- [detector.py](detector.py) — original multi-scale detection, stricter surrounding-density filtering with additional candidates, and its log-intensity variant.
- [projection_detector.py](projection_detector.py) — projection-based detection, log-intensity processing and gap splitting.
- [ocr.py](ocr.py) — load trained GPT-2 weights and generate text from images.
- [evaluate.py](evaluate.py) — load images and references, evaluate three multi-scale variants and calculate CER and LCS.
- [evaluate_projection.py](evaluate_projection.py) — evaluate three projection variants.
- [requirements.txt](requirements.txt) — Python dependencies for Mac evaluation.
