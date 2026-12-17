"""Generate teaching examples with the repository's stone renderer, without OCR."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtrocr import synth

PHOTO_DIR = ROOT / "data/real_steles/batch_output/final"

# Each row gives the text, photo ID prefix, carving style, shadow flag and seed.
# Keep the same stone and text in rows 1–4 so the carving effects are visible.
CASES = [
    ("石碑", "88500254", "incised", False, 8),
    ("石碑", "88500254", "painted", False, 8),
    ("石碑", "88500254", "relief", False, 8),
    ("石碑", "88500254", "incised", True, 8),
    ("山", "05346232", "painted", False, 5),
    ("記念碑", "DD67BE82", "relief", False, 3),
    ("庚申供養", "88500254", "incised", False, 8),
    ("会津", "7AF8DDFF", "painted", True, 9),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path, help="Japanese font file, e.g. NotoSerifCJK-Regular.ttc")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/synthetic_demo")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    synth.STRIP_H, synth.STRIP_W = 64, 256
    synth.LOG_STROKE = True
    textures = {}
    strips = []
    rows = []

    for sample_id, (text, prefix, style, shadow, seed) in enumerate(CASES, 1):
        if prefix not in textures:
            (photo,) = PHOTO_DIR.glob(prefix + "*_clahe.jpg")
            patches, patch_info = synth.build_texture_bank([str(photo)], seed=0)
            textures[prefix] = synth.group_by_source(patches, patch_info)

        # The training label comes from the chosen text, before rendering.
        items = [(ch, "font", str(args.font)) for ch in text]
        image, _, source, mask = synth.make_synthetic_column_items(
            items, textures[prefix], np.random.default_rng(seed),
            style=style, shadow=shadow, relief_v2=True, out_cell=96)

        # Only the rotated stroke map goes into the model input array.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        strokes = synth.stroke_map_rect(gray, cell=96, k=15, clean=True)
        strip = synth.to_strip(strokes)
        strips.append(strip)
        rows.append(dict(id=sample_id, label=text, source=source, style=style,
                         shadow=shadow, seed=seed))
        for name, array in [("column", gray), ("strokes", strokes), ("strip", strip),
                            ("mask", (mask * 255).astype(np.uint8))]:
            if not cv2.imwrite(str(args.out / f"{sample_id:02d}_{name}.png"), array):
                raise OSError(f"Cannot save {name} for sample {sample_id}")
    np.savez_compressed(args.out / "demo.npz", strips=np.stack(strips))
    info = dict(purpose="Illustrations only", font=args.font.name,
                labels=[r["label"] for r in rows], samples=rows)
    (args.out / "demo.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
