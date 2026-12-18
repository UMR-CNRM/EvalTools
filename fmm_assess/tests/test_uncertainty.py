"""Tests for U(O) and RMSU."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fmm_assess.uncertainty import (
    UncertaintyParams, U_of_O, rmsu, load_uncertainty,
)


def test_aaqd_piecewise_below_LV():
    """U(O) at O = 0 should equal U_phi for AAQD."""
    p = load_uncertainty("PM10", "short", "aaqd")
    assert p.LV == 45 and p.U_phi == 4
    u0 = U_of_O(np.array([0.0]), p)
    np.testing.assert_allclose(u0, [p.U_phi])


def test_aaqd_piecewise_at_LV():
    """U(O) at O = LV should equal U_O,fix(LV) for AAQD."""
    p = load_uncertainty("PM10", "short", "aaqd")
    u_lv = U_of_O(np.array([p.LV]), p)
    expected = p.U_Ofix_LV_rel * p.LV   # 0.25 × 45 = 11.25
    np.testing.assert_allclose(u_lv, [expected])


def test_aaqd_piecewise_above_LV():
    """Above LV, U(O) = O * U_O,fix(LV) / LV (linear through origin)."""
    p = load_uncertainty("PM10", "short", "aaqd")
    O = np.array([2 * p.LV])
    u = U_of_O(O, p)
    expected = O[0] * p.U_Ofix_LV_rel
    np.testing.assert_allclose(u, [expected])


def test_aaqd_continuous_at_LV():
    """Below-LV and above-LV expressions must match at O = LV."""
    p = load_uncertainty("NO2", "short", "aaqd")
    u_just_below = U_of_O(np.array([p.LV - 1e-9]), p)[0]
    u_just_above = U_of_O(np.array([p.LV + 1e-9]), p)[0]
    np.testing.assert_allclose(u_just_below, u_just_above, atol=1e-6)


def test_cen_smooth_at_zero():
    """At O = 0, CEN U(O) = U_r · α · RV."""
    p = load_uncertainty("PM10", "short", "cen")
    u0 = U_of_O(np.array([0.0]), p)
    expected = p.Urv * p.alpha * p.RV
    np.testing.assert_allclose(u0, [expected])


def test_cen_smooth_at_RV():
    """At O = RV, CEN U(O) = U_r · RV (independent of α)."""
    p = load_uncertainty("PM10", "short", "cen")
    u_rv = U_of_O(np.array([p.RV]), p)
    expected = p.Urv * p.RV
    np.testing.assert_allclose(u_rv, [expected])


def test_nan_propagates():
    p = load_uncertainty("NO2", "short", "aaqd")
    u = U_of_O(np.array([np.nan, 10.0]), p)
    assert math.isnan(u[0])
    assert math.isfinite(u[1])


def test_rmsu_aaqd_single_value():
    """For a single-value input, RMSU collapses to U(O)."""
    p = load_uncertainty("NO2", "long", "aaqd")
    O = np.array([15.0])
    expected = U_of_O(O, p)[0]
    np.testing.assert_allclose(rmsu(O, p), expected)


def test_rmsu_cen_uses_closed_form():
    """CEN RMSU uses (O̅² + σ²); equal to U_of_O(O̅) when σ = 0."""
    p = load_uncertainty("NO2", "long", "cen")
    O = np.array([20.0])
    expected = U_of_O(O, p)[0]
    np.testing.assert_allclose(rmsu(O, p), expected, atol=1e-9)


def test_rmsu_aaqd_constant_series():
    """For a constant series, RMSU = U(O)."""
    p = load_uncertainty("NO2", "short", "aaqd")
    O = np.full(100, 50.0)
    expected = U_of_O(np.array([50.0]), p)[0]
    np.testing.assert_allclose(rmsu(O, p), expected, atol=1e-9)


def test_beta_separate_for_short_long():
    p_s = load_uncertainty("NO2", "short", "aaqd")
    p_l = load_uncertainty("NO2", "long", "aaqd")
    assert p_s.beta == pytest.approx(3.2)
    assert p_l.beta == pytest.approx(1.4)


def test_aaqd_vs_cen_independent_curves():
    """Same pollutant: AAQD piecewise and CEN smooth differ in shape."""
    p_aaqd = load_uncertainty("PM10", "short", "aaqd")
    p_cen = load_uncertainty("PM10", "short", "cen")
    # At low concentration, CEN ≈ Urv·α·RV (smooth) vs AAQD = U_phi (floor).
    # These need not coincide; just check both finite and positive.
    O = np.array([2.0])
    assert U_of_O(O, p_aaqd)[0] > 0
    assert U_of_O(O, p_cen)[0] > 0
