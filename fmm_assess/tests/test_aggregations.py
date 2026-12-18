"""Tests for aggregations module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fmm_assess.aggregations import aggregate_short, aggregate_long


def _hourly_df(values_dict, year=2021):
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz="UTC")
    return pd.DataFrame(values_dict, index=idx)


def test_no2_short_is_hourly_passthrough():
    df = _hourly_df({"S1": np.linspace(10, 30, 8760)})
    out = aggregate_short(df, "NO2")
    assert out.shape == df.shape
    np.testing.assert_allclose(out["S1"].values, df["S1"].values)


def test_pm10_short_is_daily_mean():
    # 24 hourly values per day; each day mean known.
    n_days = 365
    values = np.tile(np.arange(24, dtype=float), n_days)
    df = _hourly_df({"S1": values})
    out = aggregate_short(df, "PM10")
    # Daily mean of 0..23 is 11.5; should hold for every day.
    assert len(out) == n_days
    np.testing.assert_allclose(out["S1"].values, 11.5)


def test_pm10_short_drops_low_capture_day():
    # First day has only 17 valid hours (< 18 = 75%); should be NaN.
    n_hours = 24 * 5
    idx = pd.date_range("2021-01-01", periods=n_hours, freq="h", tz="UTC")
    values = np.ones(n_hours)
    values[:7] = np.nan
    df = pd.DataFrame({"S1": values}, index=idx)
    out = aggregate_short(df, "PM10")
    assert np.isnan(out["S1"].iloc[0])
    # Other days have 24 valid → mean = 1.
    assert out["S1"].iloc[1] == pytest.approx(1.0)


def test_long_annual_mean_for_no2():
    df = _hourly_df({"S1": np.full(8760, 20.0)})
    out = aggregate_long(df, "NO2")
    assert out["S1"] == pytest.approx(20.0)


def test_long_seasonal_for_o3():
    df = _hourly_df({"S1": np.ones(8760)})
    # Set Apr-Sep values to 100; the seasonal mean should be 100.
    apr_sep_mask = (df.index.month >= 4) & (df.index.month <= 9)
    df.loc[apr_sep_mask, "S1"] = 100.0
    out = aggregate_long(df, "O3")
    assert out["S1"] == pytest.approx(100.0)


def test_o3_8h_max_constant_input():
    """Constant hourly value → constant 8h running mean → constant 8h-max."""
    df = _hourly_df({"S1": np.full(8760, 50.0)})
    out = aggregate_short(df, "O3")
    # The first day may be NaN because the 17(d-1) window references
    # hours before the start of the year; check days deep enough in.
    middle = out["S1"].iloc[10:-10]
    valid = middle.dropna()
    assert len(valid) > 100
    np.testing.assert_allclose(valid.values, 50.0)
