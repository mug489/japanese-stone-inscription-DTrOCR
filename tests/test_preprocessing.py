import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dtrocr.rawprep import prep_raw
from dtrocr.segment import runs, stroke_map_big

class PreprocessingTests(unittest.TestCase):
    def test_crop_gray(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "input.png"
            image = np.full((240, 320, 3), 150, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(p), image))
            gray, _, _ = prep_raw(str(p))
            self.assertEqual(gray.ndim, 2)
            self.assertEqual(gray.dtype, np.uint8)

    def test_runs(self):
        self.assertEqual(runs(np.array([0,1,1,0,1], dtype=bool)), [(1,3),(4,5)])

    def test_stroke_map(self):
        gray = np.full((120, 120), 160, dtype=np.uint8)
        cv2.line(gray, (60, 20), (60, 100), 40, 3)
        result = stroke_map_big(gray, 15, polarity="dark")
        self.assertEqual(result.shape, gray.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.max()), 0)

if __name__ == "__main__":
    unittest.main()
