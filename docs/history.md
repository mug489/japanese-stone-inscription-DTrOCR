# Model development

Descriptive names identify each change. Original identifiers in parentheses are retained to match source code and result tables.

| Model or experiment | Main change | Reported result |
|---|---|---|
| Initial single-character recognition (v1) | Initial implementation | Synthetic single-character 0% |
| Teacher forcing and autoregressive generation (v2) | Corrected training and inference procedure | Synthetic single-character 0%; Kuzushiji-Kanji 58.7% |
| Stroke extraction (v3) | Enhanced dark grooves and bright strokes | Synthetic single-character 3.9% |
| More examples per character (v4) | Restricted character set, 40 images per character, noise removal | Synthetic single-character 29.6% |
| Extended training and brush script plan (v5) | Carried into later experiments | Not executed |
| Small-input column recognition (v6) | 32 × 128 input for multiple characters | Synthetic columns 5–8% |
| Automatic splitting and single-character OCR (Plan A) | Split columns and recognize characters individually | Regular synthetic columns 25% |
| Larger-input column recognition (v7 / Plan B) | 64 × 256 input, 8 × 8 patches | Regular synthetic columns 41% |
| Shadow-aware 200k-column model (v8) | Log-intensity strokes and shadowed data | Regular synthetic columns 66% |
| Expanded textures and fonts, 400k columns (v9) | More stone textures and fonts | Regular synthetic columns 77% |
| Continued-training GPT-2, 800k columns (v10) | Expanded synthetic training set | Regular synthetic columns 81% |
| Qwen2.5-0.5B comparison | New image-input stage plus pretrained Qwen, 16,000 steps | Regular synthetic columns 92.8% |

The first four models use single-character evaluation; later models use column evaluation. Conditions differ across stages. The larger-input through 800k-column stages are continued training; Qwen belongs to a separate experiment series. Data volume and training exposure change together, so the effect of data volume alone cannot be isolated.

## Detector development (separate from OCR training)
Multi-scale detection replaced projection-only detection to improve local candidate search. Supplementary Mac experiments compared stricter surrounding-density filtering with added candidates (CPU17) and a log-intensity variant (CPU21). Neither outperformed the original multi-scale method on real-photo GPT-2 OCR.

In a separate Qwen2.5 real-photo evaluation, fill-threshold relaxation, group filtering and reading-order correction increased the LCS match count from 928 to 1,026 without retraining.

[Experiment identifiers](experiment-guide.md) · [Results](../examples/reports/README.md)
