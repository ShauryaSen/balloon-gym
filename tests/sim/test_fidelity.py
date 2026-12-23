from pathlib import Path

import jax
import pytest

from balloongym.sim import degrade, fidelity
from balloongym.sim.belief import MeasuredKernel
from tests.sim.test_degrade import rough_field


@pytest.mark.parametrize("copy, want", [("truth", ("truth", 0.0)), ("levels:3", ("levels:3", 0.0)), ("simplex@2", ("simplex", 2.0))])
def test_a_copy_splits_into_its_name_and_error_size(copy, want):
    assert fidelity.split_copy(copy) == want


def test_the_measured_kernel_is_packaged():
    assert Path(fidelity.MEASURED_KERNEL).parent.name == "data"
    assert MeasuredKernel.load(fidelity.MEASURED_KERNEL).levels_km.shape == (18,)


def test_a_uniform_offset_has_wind_error_but_no_level_difference_error():
    field = rough_field()
    shifted = degrade.offset(field, jax.random.PRNGKey(0), 3.0, by_altitude=False)
    measured = degrade.errors(field, shifted, (-90.0, 90.0))
    assert abs(measured["wind_error_ms"] - 3.0) < 1e-3 and measured["level_difference_error_ms"] < 1e-4
