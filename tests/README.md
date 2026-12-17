# Preprocessing tests

Run both commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The first command installs the [shared dependencies](../requirements.txt), including NumPy, OpenCV and the training libraries. The second runs Python's test discovery on files matching `test*.py` in this directory.

The [five tests](test_preprocessing.py) use generated arrays and images to check that the code keeps the whole photo when no candidate is found, crops at the original resolution, finds continuous intervals, detects dark strokes and locates two columns with eight candidate characters.

Look for `Ran 5 tests` and `OK`. These CPU checks require no weights or GPU. They do not measure OCR accuracy.
