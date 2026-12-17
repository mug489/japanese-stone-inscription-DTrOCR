# CPU tests

Run these commands from the repository root.

```bash
python -m pip install -r requirements-preprocessing.txt
python -m unittest discover -s tests -v
```

The five tests generate their own inputs. They check the full-image fallback, crop coordinates at different resolutions, contiguous runs, stroke extraction and the two-column pattern in the [demo](../examples/Preprocessing.ipynb). OCR accuracy is measured separately in the [experiment reports](../examples/reports/README.md).
