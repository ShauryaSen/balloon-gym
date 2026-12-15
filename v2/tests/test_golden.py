"""The golden numbers (tests/golden.py) still come out: scores and training losses the refactor must not move."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests import golden

EXPECTED = json.loads((Path(__file__).parent / "golden.json").read_text())


@pytest.mark.parametrize("part", list(golden.PARTS))
def test_golden_numbers_unchanged(part):
    got = golden.PARTS[part]()
    assert set(got) == set(EXPECTED[part])
    for key, want in EXPECTED[part].items():
        np.testing.assert_allclose(got[key], want, rtol=1e-6, atol=1e-9, err_msg=f"{part}.{key}")
