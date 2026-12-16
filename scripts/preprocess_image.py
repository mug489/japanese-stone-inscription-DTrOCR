"""Run the published crop + CLAHE module on one image."""
import argparse
import sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rawprep import prep_raw

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image, box, _ = prep_raw(str(args.input))
    if image is None:
        parser.error("Could not read input image")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), image):
        parser.error("Could not write output image")
    print(f"Saved {args.output}; crop box (working resolution): {box}")

if __name__ == "__main__":
    main()
