# OCR implementation

| Module | Purpose |
|---|---|
| [rawprep.py](rawprep.py) | Locate the monument, crop, convert to grayscale and apply CLAHE |
| [segment.py](segment.py) | Extract strokes, binarize and find character candidates using projections |
| [synth.py](synth.py) | Render synthetic inscriptions and prepare model inputs |
| [realread.py](realread.py) | Detect columns at multiple scales and crop recognition regions |
| [model.py](model.py) | Define GPT-2 and Qwen2.5 recognition models |
| [detect_plus.py](detect_plus.py) | Filter small groups and correct reading order |
| [__init__.py](__init__.py) | Initialize the package |

The modules define the models. Trained weights are not included. See the [notebook guide](../notebooks/README.md).
