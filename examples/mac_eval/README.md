# Real-photo evaluation on Mac / Apple Silicon

Original evaluation scripts compare six detectors using the GPT-2 v10 checkpoint; GPU01 evaluates the multi-scale baseline, CPU17 and CPU21, while GPU02 evaluates projection-based variants. No retraining is involved.

Install requirements.txt in this directory. The scripts expect the original modules rawprep.py, synth.py, segment.py and realread.py in their import path. From the repository root:

```sh
python -m pip install -r examples/mac_eval/requirements.txt
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate.py --help
PYTHONPATH=dtrocr:examples/mac_eval python examples/mac_eval/evaluate_projection.py --help
```

The original 32-photo manifest contains unpublished transcriptions and is deliberately excluded. Supply authorized photographs, manifest and checkpoints separately. See [aggregate results](../reports/real_photos_gpt2_six_detectors.csv). The evaluation has not been rerun as part of publication.
