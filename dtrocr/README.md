# DTrOCR research implementation

| Module | Role | Status |
|---|---|---|
| [rawprep.py](rawprep.py) | HSV-based stone cropping and CLAHE; input photograph → grayscale image | Published original module |
| [segment.py](segment.py) | Stroke extraction, projection, column and character candidates | Published original baseline module |
| [synth.py](synth.py) | Synthetic stone rendering, stroke maps, image strips | Published original research module |
| [realread.py](realread.py) | Automatic column detection and reading units | Published original research module |
| [detect_plus.py](detect_plus.py) | Filter small column groups and restore vertical reading order | Importing this module wraps realread.detect_columns for the current session. Set CLUSTER and ORDER to enable the two options. |
| [model.py](model.py) | GPT-2 and Qwen2.5 image-patch OCR model definitions and training loss | Extracted from the original comparison script; [Kaggle notebooks](../notebooks/README.md) available |

The original synthesis and real-reading modules use flat imports; add dtrocr/ to PYTHONPATH when running the original research scripts. The published files are not a complete OCR package. Install [research dependencies](../requirements-research.txt) to inspect the neural model classes. The extracted model definitions have not been rerun with pretrained or OCR checkpoints. See [Preprocessing.ipynb](../examples/Preprocessing.ipynb) for a CPU example. The crop output is limited to a default long edge of 1600 px by the published rawprep module; use the settings documented in the relevant experiment for reproduction.
