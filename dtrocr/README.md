# How the OCR modules fit together

For a working example, open [Preprocessing.ipynb](../examples/Preprocessing.ipynb). It shows where a simple detector finds text. The full recognizer needs trained model weights.

| File | Input | Output |
|---|---|---|
| [rawprep.py](rawprep.py) | A color photograph | A grayscale crop with stronger local contrast, the crop coordinates and the working image |
| [segment.py](segment.py) | A grayscale image | A stroke map, a binary mask, column positions and possible character boxes |
| [realread.py](realread.py) | A preprocessed photograph | Candidate columns and regions for reading one character or up to four at a time |
| [detect_plus.py](detect_plus.py) | Columns found by realread | Optionally filtered and reordered columns |
| [synth.py](synth.py) | Stone textures and known characters, or a cropped text image | Synthetic training examples and fixed-size image strips |
| [model.py](model.py) | Image patches and preceding text tokens | Scores for possible next tokens using GPT-2 or Qwen2.5 |

## Which detector should I look at?

The CPU notebook uses `segment.segment`. It counts stroke pixels along each axis. The real-photo experiments also use `realread.detect_columns_v2`, which looks for writing at several sizes. Importing `detect_plus` wraps the detector in the current Python process. Its `CLUSTER` and `ORDER` flags start disabled.

The original scripts import modules by filename. For the [Mac scripts](../examples/mac_eval/README.md), add `dtrocr/` to `PYTHONPATH` as shown there. The [Kaggle exports](../scripts/experiments/README.md) have additional dependencies.

## What is an image strip?

The [synthetic demo](../examples/synthetic_demo.py) calls three functions in [synth.py](synth.py).

1. `make_synthetic_column_items` renders a known string on a stone texture.
2. `stroke_map_rect` emphasizes the lines of the rendered characters.
3. `to_strip` rotates the result to the left and fills unused space with black.

The demo sets the height to 64 pixels and width to 256. The older module defaults are 32 and 128. Use the size expected by the [model version](../docs/experiment-guide.md).

[Visual walkthrough](../data/synthetic/README.md) · [Model and data availability](../docs/publication-notes.md)
