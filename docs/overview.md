# How the system reads a stone inscription

[日本語の解説](overview-ja.md) · [Visual examples](../data/synthetic/README.md) · [Results](../examples/reports/README.md)

A photograph gives the computer pixels, but no indication of which marks are writing. The **detector** decides where to look. The **recognizer** turns each selected image into text. A good recognizer can still miss a whole line if the detector never passes it that line.

## What changes when the writing is carved in stone?

[Kim and colleagues](https://doi.org/10.3390/engproc2026143036) applied a decoder-only Transformer to Japanese cursive writing. On stone, a groove can appear bright on one edge and dark on the other. Tree shadows and erosion add marks that resemble strokes. This study combines a stone-specific image generator, automatic column detection and a comparison of two language models.

## Follow one photograph through the code

| Question | Operation | Code to inspect |
|---|---|---|
| Where is the monument? | Exclude likely vegetation and sky. Rank the remaining shapes and crop the original image. | [rawprep.py](../dtrocr/rawprep.py) — `detect_box`, `prep_raw` |
| Where are the columns? | The demo totals stroke pixels along each axis. Later experiments search at several character sizes. | [segment.py](../dtrocr/segment.py) — `segment` and [realread.py](../dtrocr/realread.py) — `detect_columns_v2` |
| Which column comes first? | Remove isolated groups and join vertically aligned fragments. Start at the right. | [detect_plus.py](../dtrocr/detect_plus.py) — `_filter`, `_order` |
| What image goes into the recognizer? | Emphasize strokes, rotate each region left and pad it to 64 pixels high by 256 wide. | [synth.py](../dtrocr/synth.py) — `stroke_map_rect`, `to_strip` |
| How does an image become text? | Split the strip into 8 × 8 pixel patches. Use those patches and the text generated so far to predict the next token. | [model.py](../dtrocr/model.py) — `DTrOCR`, `QwenOCR` |
| How much of the inscription was recovered? | Compare the predicted sequence with the transcription in reading order. | [Scoring example](evaluation.md) · [Evaluator](../examples/mac_eval/evaluate.py) — `lcs`, `score` |

## Why can the right characters appear in the wrong order?

In this illustration, the inscription reads **会津若松記念石碑**. The detector has split the right column in two. The lower half, 若松, sits slightly farther right. Sorting regions by their horizontal centers puts it ahead of 会津. The numbers show which region the system reads first, second and third.

![Three numbered regions read as 若松会津記念石碑 before correction and 会津若松記念石碑 after correction](../examples/reports/figures/reading_order.svg)

The [ordering rule](../dtrocr/detect_plus.py) groups fragments when their horizontal overlap covers at least half the width of the narrower fragment. It reads each group from the top down. The number of characters matching the reference in order rises from **6 to 8**. This diagram illustrates the rule. The [32-photo experiment](../examples/reports/README.md#real-photographs) measures its effect on actual OCR output.

## Why generate images?

Of the [67 source photographs](../data/real_steles/index.md), 32 have transcriptions. The [generator](../examples/synthetic_demo.py) starts with known text and renders it on stone texture. A single label can produce several examples with different lighting or carving styles.

![Four renderings of the same two characters and their extracted strokes](../data/synthetic/styles.png)

In these synthetic examples, the text region has already been selected. The [real-photo results](../examples/reports/README.md) include the extra difficulty of finding and ordering the text.

[Detailed method](method.md) · [Model development](history.md) · [What can be reproduced](reproduction.md)
