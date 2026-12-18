"""
Aggregations (Tech Spec §6).

Hourly UTC-indexed input → the time resolution chosen by the user. The
``time`` argument (from the mqor 'time' column of the parameter table)
selects the aggregation rule:

  * 'hourly'             → hourly passthrough
  * 'daily'              → 24-h daily mean (≥ 18 valid hours)
  * 'max daily 8hr mean' → daily 8-h running maximum (AAQD Annex IV §6)
  * 'annual'             → annual mean
  * 'seasonal'           → Apr 1 – Sep 30 mean

When the caller omits ``time``, a sensible default is picked from the
pollutant: the normative FAIRMODE choice (NO2 hourly, O3 d8h-max,
PM10/PM2.5 daily for short; O3 seasonal, everything else annual for long).

The 8h-max for O3 follows Annex IV §6 of Directive 2024/2881:
- An 8-hour running mean is valid if ≥ 6 of its 8 hourly values are valid.
- The daily 8h-max takes the maximum over the 24 running means starting
  at hours 17(d-1) through 16(d).
- A daily 8h-max is valid if ≥ 18 of its 24 running means are valid.

All inputs and outputs are wide DataFrames indexed by DatetimeIndex
(UTC for hourly, naive date for daily), columns = station codes.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _daily_mean_capture(hourly: pd.DataFrame, min_capture: float = 0.75) -> pd.DataFrame:
    """Daily mean with a 75 % hourly-validity rule."""
    grp = hourly.groupby(hourly.index.floor("D"))
    counts = grp.count()
    means = grp.mean()
    # Mask days where fewer than min_capture × 24 hourly values are present.
    mask = counts >= int(np.ceil(min_capture * 24))
    out = means.where(mask, np.nan)
    out.index.name = "date"
    return out


def _running_8h_means(hourly: pd.DataFrame, min_capture: float = 6 / 8) -> pd.DataFrame:
    """Rolling 8-hour means, label = start hour. Min 6/8 valid hours."""
    # window=8, label at the right edge by default; we want the start hour.
    # Use min_periods=6 to require at least 6 of 8 valid values.
    roll = hourly.rolling(window=8, min_periods=int(np.ceil(min_capture * 8)))
    means = roll.mean()
    # Re-label to the start-hour of the window (shift back 7 positions).
    means = means.shift(-7)
    return means


def _daily_8h_max(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily 8-hour maximum (AAQD Annex IV §6).

    Each 'day d' aggregates the 24 running 8-h means with start-hour in
    {17(d-1) .. 16(d)}; valid if ≥ 18 of those means are valid.
    """
    rmeans = _running_8h_means(hourly)
    labels = (rmeans.index + pd.Timedelta(hours=7)).floor("D")
    labels.name = "date"
    grp = rmeans.groupby(labels)
    max_vals = grp.max()
    counts = grp.count()
    mask = counts >= 18
    out = max_vals.where(mask, np.nan)
    out.index.name = "date"
    return out


# Default 'time' resolution per pollutant when the caller doesn't specify
# one. Reflects the FAIRMODE normative aggregation in the Guidance Document.
_DEFAULT_TIME_SHORT = {
    "NO2": "hourly", "SO2": "hourly",
    "O3": "max daily 8hr mean",
    "PM10": "daily", "PM25": "daily", "CO": "daily",
    "BENZENE": None, "LEAD": None, "ARSENIC": None,
    "CADMIUM": None, "NICKEL": None, "BAP": None,
}
_DEFAULT_TIME_LONG = {
    "O3": "seasonal",
    # everything else: annual
}


def _aggregate_by_time(hourly: pd.DataFrame, time: str) -> pd.DataFrame:
    """Apply the aggregation rule named by mqor's 'time' column."""
    t = time.strip().lower()
    if t == "hourly":
        return hourly.copy()
    if t == "daily":
        return _daily_mean_capture(hourly)
    if t == "max daily 8hr mean":
        return _daily_8h_max(hourly)
    raise ValueError(
        f"Unknown short-term aggregation time={time!r}; "
        "expected one of: 'hourly', 'daily', 'max daily 8hr mean'."
    )


def aggregate_short(
    hourly: pd.DataFrame,
    pollutant: str,
    time: Optional[str] = None,
) -> pd.DataFrame:
    """Short-term aggregation.

    ``time`` selects the rule: 'hourly', 'daily' or 'max daily 8hr mean'.
    If omitted, falls back to the FAIRMODE normative choice for the given
    pollutant (NO2/SO2 → hourly, PM10/PM25/CO → daily, O3 → d8h-max).
    Long-only pollutants (benzene, heavy metals, BaP) return an all-NaN
    daily frame so the rest of the pipeline still has a well-shaped input.
    """
    poll = pollutant.upper()
    if time is None:
        time = _DEFAULT_TIME_SHORT.get(poll)
    if time is None:
        # Long-only pollutant.
        return _daily_mean_capture(hourly) * np.nan
    return _aggregate_by_time(hourly, time)


def aggregate_long(
    hourly: pd.DataFrame,
    pollutant: str,
    time: Optional[str] = None,
) -> pd.Series:
    """Long-term scalar per station.

    ``time`` selects the rule: 'annual' or 'seasonal'. If omitted, falls
    back to the FAIRMODE normative choice (O3 → seasonal, all others →
    annual).
    """
    poll = pollutant.upper()
    if time is None:
        time = _DEFAULT_TIME_LONG.get(poll, "annual")
    t = time.strip().lower()
    if t == "seasonal":
        mask = (hourly.index.month >= 4) & (hourly.index.month <= 9)
        sub = hourly.loc[mask]
        return sub.mean(axis=0, skipna=True)
    if t == "annual":
        return hourly.mean(axis=0, skipna=True)
    raise ValueError(
        f"Unknown long-term aggregation time={time!r}; "
        "expected 'annual' or 'seasonal'."
    )
