# Research background and overview

## Objective
Stone monuments preserve local history, but weathering, shadows, moss and historical cursive script make their inscriptions difficult to read from photographs. This study investigates automatic monument and text-column detection, image preprocessing and DTrOCR-based recognition.

## Difference from prior work
Previous research focused primarily on cursive writing on paper. This study adds stone-specific preprocessing, synthetic inscription images and automatic column detection to investigate recognition on real photographs. The earlier OCR checkpoint was unavailable, so the image-input component was trained using pretrained language models.

## From input to output

| Stage | Input | Processing | Output |
|---|---|---|---|
| Monument cropping | Color photograph | Exclude vegetation and sky colors, select the monument candidate | Grayscale monument image |
| Column detection | Monument image | Use stroke information, character sizes and projection | Vertical columns and recognition candidates |
| Stroke extraction | Recognition candidate | Enhance dark grooves and bright strokes while reducing texture and shadow effects | Stroke-enhanced image |
| OCR | 64 × 256 strip | DTrOCR generates text autoregressively | Text sequence |
| Evaluation | Prediction and reference | Calculate CER or LCS metrics | Recognition scores |

## Findings
Stroke extraction matters for synthetic inscriptions, and Qwen2.5 achieved high character scores on synthetic data. However, missed and spurious detections remain on real photographs, so reliable full transcription has not yet been achieved. Synthetic and real-photo metrics must be interpreted separately.

## Further reading
[Model development](history.md) · [Method](method.md) · [Evaluation](evaluation.md) · [Results](../examples/reports/README.md)
