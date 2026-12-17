# Supplementary real-photo evaluation on Mac / Apple Silicon

The primary research environment was Kaggle GPU, not Mac. These supplementary evaluation scripts compare six detectors using the already trained GPT-2 checkpoint (800,000 synthetic columns); GPU01 compares the multi-scale baseline, stricter density filtering with added candidates (CPU17), and its log-intensity variant (CPU21), while GPU02 evaluates projection-based variants. No retraining is involved. See [main Kaggle workflow](../../docs/reproduction.md).

Install requirements.txt in this directory. The scripts expect the original modules rawprep.py, synth.py, segment.py and realread.py in their import path. From the repository root:

```sh
python -m pip install -r examples/mac_eval/requirements.txt
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate.py --help
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate_projection.py --help
```

The original 32-photo manifest contains unpublished transcriptions and is deliberately excluded. Supply authorized photographs, manifest and checkpoints separately. See [aggregate results](../reports/real_photos_gpt2_six_detectors.csv). The evaluation has not been rerun as part of publication.

## File guide

- [detector.py](detector.py) — original multi-scale detection, stricter surrounding-density filtering with additional candidates, and its log-intensity variant.
- [projection_detector.py](projection_detector.py) — projection-based detection, log-intensity processing and gap splitting.
- [ocr.py](ocr.py) — load trained GPT-2 weights and generate text from images.
- [evaluate.py](evaluate.py) — load images and references, evaluate three multi-scale variants and calculate CER and LCS.
- [evaluate_projection.py](evaluate_projection.py) — evaluate three projection variants.
- [requirements.txt](requirements.txt) — Python dependencies for Mac evaluation.
