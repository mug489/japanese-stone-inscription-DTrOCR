# Research method

## 1. Monument cropping
HSV thresholds exclude green vegetation and blue sky. Candidates are ranked by area, distance from the image center and rectangular fill ratio. The selected region is cropped from the original resolution, converted to grayscale and enhanced using CLAHE. The whole image is used when detection fails. In the 60-image interim evaluation, cropping was useful in 15 cases, unnecessary in 27, failed in 13, and omitted some text in 5.

## 2. Stroke extraction
Blurring reduces fine stone texture. Black-hat and top-hat morphology enhance dark grooves and bright strokes, respectively. The shadow-aware model (training ID v8) introduced log-intensity processing to reduce shadow effects. On 400 synthetic columns, mask correlation under shadows increased from 0.373 to 0.470. Holding the earlier 64 × 256 model weights fixed, the regular-script score increased from 41% to 48%. The independent effect of removing CLAHE was not isolated.

## 3. Synthetic data
Stone textures, fonts and Kuzushiji-Kanji/K-49 glyphs are used to simulate incised, painted and raised text, weathering, photographic degradation and shadows. Training and test materials are separated by stone, font and cursive glyph source. Feature-based realism and stroke retention are used to select samples, but the synthetic-to-real domain gap remains.

[Follow one inscription from a photo to a labeled OCR input](../data/synthetic/README.md), including same-text comparisons under different carving and lighting conditions.

## 4. Column detection
Projection-based detection (detector ID v1) sums stroke pixels by horizontal position to locate columns. Multi-scale detection (detector ID v2) searches locally for vertical candidates at nine character sizes and two stroke polarities. Detector identifiers are separate from OCR training identifiers. Candidate selection uses column quality, character count, fill ratio, surrounding density and adjacent columns. Vertical text is read from right to left, top to bottom within each column. Real-photo OCR uses single-character or up-to-four-character units.

Additional real-photo evaluation relaxed the fill threshold from 0.6 to 0.3 and investigated isolated small-group removal and reading-order correction. These changes do not retrain the OCR model.

## 5. DTrOCR
A 64 × 256 strip is divided into 256 patches of 8 × 8 pixels. Trainable image and position embeddings are connected to the language-model token sequence. Training uses teacher forcing, and inference generates tokens autoregressively. The study compares Japanese GPT-2 small and Qwen2.5-0.5B. GPT-2 continued to the 800,000-column dataset (training ID v10) is distinct from the matched 16,000-step GPT-2 comparison model. See the [experiment guide](experiment-guide.md).

## 6. Evaluation
See [evaluation metrics](evaluation.md) and [experimental results](../examples/reports/README.md).
