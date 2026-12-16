# DTrOCR research implementation

| Module | Role | Status |
|---|---|---|
| [rawprep.py](rawprep.py) | HSV-based stone cropping and CLAHE; input photograph → grayscale image | Published original module |
| [segment.py](segment.py) | Stroke extraction, projection, column and character candidates | Published original baseline module |
| synth.py | Synthetic stone rendering, stroke maps, image strips | Original research file not yet published |
| realread.py | Automatic column detection and reading units | Original research file not yet published |
| [model.py](model.py) | GPT-2 and Qwen2.5 image-patch OCR model definitions and training loss | Extracted from the original comparison script; training notebooks pending |

The published files are not a complete OCR package. Install [research dependencies](../requirements-research.txt) to inspect the neural model classes. The extracted model definitions have not been rerun with pretrained or OCR checkpoints. See [Preprocessing.ipynb](../examples/Preprocessing.ipynb) for a CPU example. The crop output is limited to a default long edge of 1600 px by the published rawprep module; use the settings documented in the relevant experiment for reproduction.
