# Experiment guide: models and detection methods

## Separate the components
The system detects text regions, recognizes their contents, then assembles and evaluates text in reading order. OCR training identifiers and detector identifiers are independent; for example, training v2 and detector v2 refer to different methods.

## Recognition models

| Description | Original identifier | Input / training change |
|---|---|---|
| Initial single-character OCR | v1 | Initial implementation |
| Teacher forcing and autoregressive generation | v2 | Corrected training and inference |
| Stroke extraction | v3 | Stone-specific preprocessing |
| 40 images per character and noise removal | v4 | More training examples and improved preprocessing |
| Extended training plan | v5 | Planned only |
| Small-input column recognition | v6 | 32 × 128 |
| Automatic splitting and single-character OCR | Plan A | Split characters and recognize with v4 |
| Larger-input column recognition | v7 / Plan B | 64 × 256, 8 × 8 patches |
| Shadow-aware 200k columns | v8 | Log-intensity strokes and shadowed data |
| Expanded textures and fonts, 400k columns | v9 | Expanded materials and data |
| Continued-training GPT-2, 800k columns | v10 | 64 × 256, continued training |
| Matched-step GPT-2 comparison | GPT-2 lr5e-5 / lr1e-4 | New image-input stage, 16,000 steps |
| Matched-step Qwen2.5-0.5B comparison | Qwen2.5 lr5e-5 | New image-input stage, 16,000 steps |

The 800k figure denotes synthetic dataset size, not total sample exposures or real monuments. Matched steps do not mean matched training time, parameter count, vocabulary or pretraining.

## Text detection methods

| Description | Original identifier | Mechanism |
|---|---|---|
| Projection | Detector v1 | Sum stroke pixels by horizontal position |
| Multi-scale detection | Detector v2 | Search locally at nine sizes and two stroke polarities |
| Projection and multi-scale combination | v1+v2 | Combine non-overlapping candidates |
| Stricter surrounding-density filter and added candidates | CPU17 / GPU01-B | Stricter surrounding density ratio, supplemented by projection and multi-scale support |
| Above plus log-intensity strokes | CPU21 / GPU01-C | Add log-intensity stroke extraction |
| Projection plus log intensity | Projection + log | Apply log intensity in projection |
| Projection plus gap splitting | Projection + gap split | Split long gaps inside columns |
| Multi-scale with relaxed fill threshold | v2 fill 0.3 | Reduce the threshold from 0.6 to 0.3 |
| Relaxed fill threshold and group filter | Qwen group-filter condition | Remove small isolated column groups |
| Above plus reading-order correction | Qwen reading-order condition | Correct vertical reading order |

CPU17 and CPU21 are detector experiment identifiers, not CPU models or speed measurements. See [detector.py](../examples/mac_eval/detector.py).

## Evaluation conditions

| Label | Meaning |
|---|---|
| char / single character | Recognize one character at a time |
| chunk | Recognize units of up to four characters |
| all | No confidence filtering |
| high_conf | Keep high-confidence predictions |
| at least 20 px | Detected character region short side is at least 20 pixels |

Synthetic 1 − CER and real-photo LCS recall and precision are distinct metrics. See [evaluation](evaluation.md). Original code and checkpoint identifiers are retained for traceability; descriptive labels do not indicate newly trained models.
