"""The golden numbers (tests/golden.py) still come out: scores and training losses the refactor must not move."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests import golden

EXPECTED = json.loads((Path(__file__).parent / "golden.json").read_text())


@pytest.mark.parametrize("part", [pytest.param(p, marks=() if p == "training" else pytest.mark.fast) for p in golden.PARTS])
def test_golden_numbers_unchanged(part):
    got = golden.PARTS[part]()
    assert set(got) == set(EXPECTED[part])
    for key, want in EXPECTED[part].items():
        np.testing.assert_allclose(got[key], want, rtol=1e-6, atol=1e-9, err_msg=f"{part}.{key}")


def test_fixing_the_forecast_scale_changed_nothing_else():
    got = golden.measured_sigma()
    for key, want in EXPECTED["before_fixed_sigma"].items():
        np.testing.assert_allclose(got[key], want, rtol=1e-6, atol=1e-9, err_msg=key)
