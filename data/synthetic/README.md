# From a stone photograph to an OCR example

**Where does the correct answer come from?** We choose the text before rendering it. For example, we take a photograph of a stone, sample its surface and add the two characters 石碑. We already know the answer even if the original inscription is hard to read.

**合成画像の正解は、先に決めた文字です。** ここでは「石碑」を使います。写真からは石の質感を取り出します。元の碑文を「石碑」と読み取ったわけではありません。

## 1. Where the stone comes from ／ 石の質感を取り出す

![Source photograph, four example patches, tiled texture and a digitally engraved 石碑](texture.png)

Small patches with little visible lettering are selected from [photograph 88500254](../real_steles/batch_output/final/88500254-404A-4288-9BF7-792AD1E4F833_1_105_c_clahe.jpg). Blending several patches produces a new background. The four squares illustrate the pool of available patches.

## 2. What the model sees ／ OCRに渡す画像

![The chosen glyphs, a synthetic column, extracted strokes and a 64 by 256 model input](pipeline.png)

| Stage | What to look for |
|---|---|
| Text mask ／ 文字の形 | White pixels specify where the font strokes go. This is the design used to render the letters. |
| Synthetic stone ／ 合成画像 | Light, shadow and wear make the letters appear carved. |
| Stroke map ／ 刻線抽出 | Bright regions are the strokes recovered from the synthetic image. Gaps and extra marks can remain. |
| OCR input ／ モデル入力 | Rotate the entire column 90° counterclockwise. 石 moves to the left, followed by 碑. Unused space on the right is black. |

The model receives the **last image**. The training label remains **石碑**. The labels above the strip are explanatory annotations.

## 3. Same text, four appearances ／ 同じ文字を彫り方と影で比較

![Four 石碑 examples with matching stroke maps and model inputs](styles.png)

Read each pair from left to right. The left image is synthetic and the right image shows the recovered strokes. The bottom row shows the actual model inputs.

- **Incised ／ 陰刻** — The strokes form grooves.
- **Paint-filled ／ 塗り入り** — Paint makes the grooves lighter than their surroundings in this example.
- **Raised ／ 浮き彫り** — The edges of raised strokes catch the light.
- **In shadow ／ 影あり** — Part of the same inscription is darkened. Compare the strokes of 石 with the first pair.

## 4. One to four characters ／ 文字数が変わるとどうなるか

All examples use the same input size. Shorter columns generally leave more black space at the right. The final row illustrates a difficult case where some strokes almost disappear.

| Label | Synthetic column | Extracted strokes | Model input (height 64 × width 256) |
|---|:---:|:---:|:---:|
| 山 · 1 | ![山](demo/05_column.png) | ![山 strokes](demo/05_strokes.png) | ![山 strip](demo/05_strip.png) |
| 会津 · 2 | ![会津](demo/08_column.png) | ![会津 strokes](demo/08_strokes.png) | ![会津 strip](demo/08_strip.png) |
| 記念碑 · 3 | ![記念碑](demo/06_column.png) | ![記念碑 strokes](demo/06_strokes.png) | ![記念碑 strip](demo/06_strip.png) |
| 庚申供養 · 4 | ![庚申供養](demo/07_column.png) | ![庚申供養 strokes](demo/07_strokes.png) | ![庚申供養 strip](demo/07_strip.png) |

## 5. Cursive and mixed scripts ／ くずし字と混在

The earlier research illustration below uses historical glyph images. From left to right, compare cursive writing, cursive writing under shadow, a mix of font and cursive characters, and raised cursive lettering. The bottom row shows the strokes **before rotation**. These four illustrations are separate from the eight downloadable samples.

![Four cursive examples with extracted strokes, including shadow, mixed writing and raised lettering](cursive.png)

Glyph source — [Kuzushiji-Kanji, CODH](https://github.com/rois-codh/kmnist), adapted from the Kuzushiji Dataset created by NIJL and others, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Inspect the examples

[demo.npz](demo/demo.npz) contains eight strips. [demo.json](demo/demo.json) records labels, source filenames, carving styles, shadow settings and seeds. Rows 1–4 correspond to section 3. Rows 5–8 are 山, 記念碑, 庚申供養 and 会津. The [PNG files](demo/) include the text masks, columns, stroke maps and strips.

From the repository root, inspect the data with NumPy.

```python
import json
from pathlib import Path
import numpy as np

folder = Path("data/synthetic/demo")
meta = json.loads((folder / "demo.json").read_text(encoding="utf-8"))
with np.load(folder / "demo.npz", allow_pickle=False) as data:
    strips = data["strips"]
print(strips.shape, strips.dtype)  # (8, 64, 256) uint8
print(meta["labels"][0])           # 石碑
```

To generate examples, install NumPy, OpenCV and Pillow, then pass the path of a Japanese font to [synthetic_demo.py](../../examples/synthetic_demo.py). Output goes to `outputs/synthetic_demo/`. Fonts and library versions can affect rendering.

```bash
python -m pip install -r requirements-preprocessing.txt Pillow
python examples/synthetic_demo.py /path/to/NotoSerifCJK-Regular.ttc
```

These are new teaching examples generated with [synth.py](../../dtrocr/synth.py). They were not sampled from the reported 800,000 training columns. The original v9 and v10 data pairs are listed in the [experiment guide](../../scripts/experiments/README.md).
