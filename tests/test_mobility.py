"""Test ion mobility conversions."""

import numpy as np
import pytest

from ims_utils.mobility import get_optimal_temperature, k_zero_to_ccs, one_over_k_zero_to_ccs


def test_one_over_k_zero_matches_k_zero():
    ook0 = np.array([0.8, 1.0, 1.2])
    np.testing.assert_allclose(one_over_k_zero_to_ccs(ook0, 1, 500.0, 305.0), k_zero_to_ccs(1 / ook0, 1, 500.0, 305.0))


def test_celsius_is_converted_to_kelvin():
    assert k_zero_to_ccs(1.0, 1, 500.0, 30.0) == pytest.approx(k_zero_to_ccs(1.0, 1, 500.0, 303.15))


def test_ccs_increases_with_one_over_k_zero():
    """Larger 1/K0 (slower ions) gives a larger CCS."""
    ccs = one_over_k_zero_to_ccs(np.array([0.8, 1.0, 1.2]), 1, 500.0, 305.0)
    assert np.all(np.diff(ccs) > 0)


def test_get_optimal_temperature_recovers_temperature():
    ccs = k_zero_to_ccs(1.0, 1, 500.0, 273.15 + 30.0)
    assert get_optimal_temperature(ccs, 1.0, 1, 500.0) == pytest.approx(30.0, abs=1e-2)
