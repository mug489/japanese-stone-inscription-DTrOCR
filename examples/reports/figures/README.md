# Figures

[Reading order](reading_order.svg) — illustrative boxes for 会津若松記念石碑. The lower fragment is offset 12 pixels to the right. The [ordering rule](../../../dtrocr/detect_plus.py) groups the two 64-pixel-wide fragments before sorting them vertically. This is a worked example, separate from the measured results.

[Real-photo matches](real_matches.svg) — [Qwen2.5 results](../real_photos_qwen_detection_variants.csv) for single characters with all predictions, excluding variants with a 20-pixel cutoff. Each bar is the reference length multiplied by LCS recall, rounded to the nearest character.

[Detection example](detection_example.png) — output of the [CPU notebook](../../Preprocessing.ipynb) on photo 05346232. Blue lines show column boundaries. Red boxes show possible characters.

[Decoder comparison](decoder_comparison.svg) — selected synthetic columns, 16,000 steps. Replotted from [the recorded comparison table](../decoder_compare_table.csv). These are not scores for complete real photographs.
