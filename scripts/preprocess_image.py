"""Crop a stone photograph and save a contrast-enhanced grayscale image."""

import argparse
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtrocr.rawprep import prep_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original color photograph")
    parser.add_argument("output", type=Path, help="Destination image, e.g. outputs/stone.png")
    args = parser.parse_args()

    enhanced, crop_box, _ = prep_raw(str(args.input))
    if enhanced is None:
        parser.error(f"Could not read {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), enhanced):
        parser.error(f"Could not write {args.output}")
    print(f"Saved {args.output}; crop box (working resolution): {crop_box}")


if __name__ == "__main__":
    main()
