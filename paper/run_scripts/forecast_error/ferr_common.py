"""ferr1: the stored-error forecast, shared by ferr_train.py and ferr_eval.py (scripts/ferr_errors.py draws the fields)"""
import hashlib
import json
from pathlib import Path

import numpy as np

from balloongym import wind as winds

E_SIGMA = 3.2  # the stored fields are drawn at this size


def stored_error_wind(path, error_dir, sigma):
    """Wind(truth, truth - (sigma / 3.2) * e) for this record; sigma None gives the default 24 h persistence"""
    truth = winds.load_record(str(path))
    if sigma is None:
        return winds.Wind(truth, winds.persistence(truth))
    error_dir = Path(error_dir)
    manifest = json.loads((error_dir / "manifest.json").read_text())
    entry = next(e for e in manifest["records"] if Path(e["record"]).name == Path(path).name)
    raw = (error_dir / entry["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], "stored error changed"
    e = np.load(error_dir / entry["file"])
    assert e.shape == truth.uv.shape
    return winds.Wind(truth, truth._replace(uv=truth.uv - np.float32(sigma / E_SIGMA) * e))
