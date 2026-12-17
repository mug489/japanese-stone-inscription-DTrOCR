# Samples from the training set

We randomly selected 24 columns from each of two 400,000-column batches. Each pair shows the synthetic image before preprocessing and the saved 64 × 256 model input after stroke extraction and rotation.

## v9

![24 samples from v9](v9.png)

## v10

![24 samples from v10](v10.png)

## Reconstructing the source images

Only the model inputs were saved during generation. We recreated the source images with the same stone photos, glyphs, fonts, settings and random seeds. We then applied the same preprocessing and compared the results with the saved inputs.

- Text and script sequences matched across all 800,000 columns.
- Carving styles matched for all 48 sampled columns.
- Mean absolute pixel differences ranged from 0 to 0.94 on a 0–255 scale. All ten samples without stone matched exactly. Library versions may explain the small differences on textured backgrounds.

## Training distribution

Both batches use the same proportions.

| Feature | Distribution |
|---|---|
| Length | 1–4 characters, 25% each |
| Text | Random character sequences |
| Script | 48% cursive, 33% printed, 19% mixed |
| Rendering | 36% raised, 28% incised, 20% without stone, 16% filled |
| Shadows | 30% of columns on stone |
| Fonts | 32 standard fonts including Mincho and Gothic, plus 14 brush and textbook fonts |

Samples without stone show white characters on black. Some columns include fragments of adjacent characters at the ends.

In the [v9 and v10 contact sheets](v9.png), the reconstructed columns are 96 pixels wide before preprocessing. The processed strips are the original training inputs. [samples.csv](samples.csv) records the text, script, cursive positions, carving, shadows, font, stone photograph, training index and pixel difference for each pair.
