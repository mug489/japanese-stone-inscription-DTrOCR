# Evaluation metrics

- Character error rate (CER) = (substitutions + deletions + insertions) / reference characters. The main synthetic-column score is 1 − CER, which may be negative if insertions are excessive.
- Exact match = exactly matched columns / evaluated columns.
- Real photographs use the longest common subsequence (LCS): recall = LCS length / reference characters; precision = LCS length / predicted characters. These metrics do not establish correct spatial localization or full transcription.
- CPU candidate-count tests compare estimated character counts with reference counts, not spatial annotations or OCR accuracy.
- Filtering by confidence changes recall and precision. Model confidence must not be equated with the actual probability of correctness.

Synthetic test columns are generated using held-out stone textures, fonts and cursive glyphs, then selected for realism. Real-photo references use human transcription and published transcriptions, not AI-generated readings.

The prior study's 96.4% is token accuracy including EOS and is not directly comparable with this study's character-level metrics.
