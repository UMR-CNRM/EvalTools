"""Tests for the paired-statistics core."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fmm_assess.stats_core import bias, rmse, crmse, sd, pearson, mean


def test_bias_simple():
    M = np.array([2.0, 4.0, 6.0])
    O = np.array([1.0, 3.0, 5.0])
    assert bias(M, O) == pytest.approx(1.0)


def test_rmse_simple():
    M = np.array([1.0, 2.0, 3.0])
    O = np.array([0.0, 2.0, 4.0])
    # Diffs: 1, 0, -1; mean(diff²) = 2/3
    assert rmse(M, O) == pytest.approx(math.sqrt(2 / 3))


def test_crmse_satisfies_pythagoras():
    """RMSE² = BIAS² + CRMSE²."""
    rng = np.random.default_rng(42)
    O = rng.normal(20, 5, size=200)
    M = O + rng.normal(2, 3, size=200)
    r = rmse(M, O)
    b = bias(M, O)
    c = crmse(M, O)
    assert r ** 2 == pytest.approx(b ** 2 + c ** 2, abs=1e-9)


def test_drops_nan_pairs():
    M = np.array([1.0, np.nan, 3.0])
    O = np.array([0.0, 2.0, 4.0])
    # Only (1, 0) and (3, 4) survive.
    assert bias(M, O) == pytest.approx(((1-0) + (3-4)) / 2)


def test_pearson_perfect():
    O = np.linspace(0, 10, 50)
    M = 2 * O + 3
    assert pearson(M, O) == pytest.approx(1.0)


def test_pearson_zero_variance():
    """Constant series → NaN correlation."""
    O = np.full(10, 5.0)
    M = np.linspace(0, 10, 10)
    assert math.isnan(pearson(M, O))


def test_sd_constant_is_zero():
    assert sd(np.full(10, 7.0)) == 0.0


def test_mean_with_nans():
    x = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    assert mean(x) == pytest.approx(3.0)
