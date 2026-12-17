# 28 synthetic inscriptions generated on CPU

The [CPU notebook](CPU_Samples.ipynb) uses short, readable inscriptions to show the generation process. The [actual training samples](../train_samples/README.md) contain random sequences of one to four characters.

![Each rendered column above its extracted strokes](gallery.png)

| Script | Columns | Method | Example |
|---|---:|---|---|
| Regular | 9 | Typeset kanji | 庚申供養 |
| Hiragana | 5 | Typeset hiragana | なむあみだぶつ |
| Cursive | 7 | Individual handwritten glyphs | 南無阿弥陀仏 |
| Mixed | 7 | Printed and cursive glyphs together | 山の神 |

The examples vary the carving (incised, filled, raised or no stone), shadows, Mincho and Gothic fonts, and textures from four [photographs](../../real_steles/original/). Training also used brush fonts. White lettering on black accounts for 20% of training columns.

## One column through the pipeline

![Rendering, extracted strokes and rotated input](steps.png)

Rotating 90° counterclockwise places the first character on the left.

![All 28 model inputs](inputs.png)

| File | Contents |
|---|---|
| `images/NN_synthetic.png` | Rendered column, 96 pixels wide |
| `images/NN_stroke.png` | Extracted strokes |
| `images/NN_input.png` | 64 × 256 model input |
| [manifest.json](manifest.json) | Text, script, cursive positions, carving, shadow, font, source photo and seed |
| [Kuzushiji samples](../../kuzushiji/README.md) | Glyphs and their sources |

As in v8–v10, stroke extraction uses log intensity and a 15-pixel window.
