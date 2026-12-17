# Generating synthetic inscriptions

We choose the text first and render it on a patch of stone from a photograph. This gives us an image paired with a known transcription.

![Stone texture](texture.png)

![Stages from rendering to model input](pipeline.png)

1. Make a character mask.
2. Render it on the stone and simulate shadows and wear.
3. Extract strokes to emphasize the lettering.
4. Rotate 90° counterclockwise and resize to 64 pixels high by 256 wide.

![Carving styles](https://raw.githubusercontent.com/mug489/japanese-stone-inscription-DTrOCR/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/synthetic/styles.png)

![Cursive examples](https://raw.githubusercontent.com/mug489/japanese-stone-inscription-DTrOCR/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/synthetic/cursive.png)

The [eight demonstration columns](https://github.com/mug489/japanese-stone-inscription-DTrOCR/tree/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/synthetic/demo) include images, labels, NPZ arrays and JSON metadata. These illustrate the method. The training set contains 800,000 columns, and the reported tests use separate samples. [Earlier description](https://github.com/mug489/japanese-stone-inscription-DTrOCR/blob/6d8599f9a28264d013eef712fc45e4cc69b71b8c/data/synthetic/README.md).

Compare [28 CPU examples](cpu_samples/README.md) across scripts, engraving styles, lighting, fonts and textures, or inspect [48 randomly selected training columns](train_samples/README.md).
