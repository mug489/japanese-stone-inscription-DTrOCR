"""Small CPU checks for cropping, stroke extraction and column detection."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dtrocr.rawprep import prep_raw
from dtrocr.segment import runs, segment, stroke_map_big


class PreprocessingTests(unittest.TestCase):
    def process(self, image, **options):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            return prep_raw(str(path), **options)

    def test_no_candidate_keeps_whole_photo(self):
        photo = np.full((240, 320, 3), 150, dtype=np.uint8)
        enhanced, crop_box, _ = self.process(photo)
        self.assertIsNone(crop_box)
        self.assertEqual(enhanced.shape, photo.shape[:2])
        self.assertEqual(enhanced.dtype, np.uint8)

    def test_crop_uses_original_pixels(self):
        photo = np.full((600, 800, 3), (65, 120, 65), dtype=np.uint8)
        cv2.rectangle(photo, (200, 100), (600, 500), (160, 160, 160), -1)
        enhanced, crop_box, working = self.process(photo, work_long=400)
        self.assertEqual(working.shape[:2], (300, 400))
        left, top, right, bottom = crop_box
        self.assertEqual(enhanced.shape, (2 * (bottom - top), 2 * (right - left)))

    def test_runs(self):
        mask = np.array([0, 1, 1, 0, 1], dtype=bool)
        self.assertEqual(runs(mask), [(1, 3), (4, 5)])

    def test_stroke_map(self):
        gray = np.full((120, 120), 160, dtype=np.uint8)
        cv2.line(gray, (60, 20), (60, 100), 40, 3)
        strokes = stroke_map_big(gray, 15, polarity="dark")
        self.assertEqual(strokes.shape, gray.shape)
        self.assertTrue(np.isfinite(strokes).all())
        self.assertGreater(float(strokes.max()), 0)

    def test_demo_layout(self):
        photo = np.full((500, 600, 3), (65, 120, 65), dtype=np.uint8)
        cv2.rectangle(photo, (120, 40), (480, 460), (160, 160, 160), -1)
        for x in (240, 340):
            for y in (120, 210, 300, 390):
                cv2.rectangle(photo, (x - 20, y - 20), (x + 20, y + 20), (65, 65, 65), 4)
                cv2.line(photo, (x - 15, y), (x + 15, y), (65, 65, 65), 3)

        enhanced, _, _ = self.process(photo)
        working, strokes, mask, columns, boxes, _ = segment(enhanced)
        self.assertEqual(working.shape, strokes.shape)
        self.assertEqual(working.shape, mask.shape)
        self.assertEqual((len(columns), len(boxes)), (2, 8))


if __name__ == "__main__":
    unittest.main()
