"""
Core paired-sample statistics used by all indicator computations.

All functions accept aligned 1-D arrays, drop pairs where any value is
NaN, and return scalars (or NaN if no valid pairs).

For the **temporal** standard deviation (σ_O, σ_M over a time series),
the population estimator (ddof=0) is used, matching ``mqor::vec_sd()``
with ``term="short"``. For the **spatial** standard deviation
(σ_Ō^sp, σ_M̄^sp over the station population), the sample estimator
(ddof=1) is used, matching ``mqor::vec_sd()`` with ``term="long"`` and
the Statistical-Indicators vignette (line 119, denominator √(N_s − 1)).
The ``ddof`` argument below exposes the choice; the temporal callsites
use the default 0, and the spatial branch in ``indicators.py`` calls
``np.std(..., ddof=1)`` directly.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _aligned(*arrays) -> Tuple[np.ndarray, ...]:
    """Stack arrays, drop rows with any NaN, return individual arrays."""
    if not arrays:
        return tuple()
    stacked = np.vstack([np.asarray(a, dtype=float) for a in arrays])
    mask = ~np.isnan(stacked).any(axis=0)
    return tuple(a[mask] for a in stacked)


def bias(M: np.ndarray, O: np.ndarray) -> float:
    """Mean(M) − Mean(O) over paired finite values."""
    M_, O_ = _aligned(M, O)
    if M_.size == 0:
        return float("nan")
    return float(np.mean(M_ - O_))


def rmse(M: np.ndarray, O: np.ndarray) -> float:
    """Root-mean-square error over paired finite values."""
    M_, O_ = _aligned(M, O)
    if M_.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((M_ - O_) ** 2)))


def crmse(M: np.ndarray, O: np.ndarray) -> float:
    """Centred RMSE — the direct mqor form (``vec_crmse()``, vignette line 69):

        CRMSE = sqrt( mean( [(M - M̄) - (O - Ō)]² ) )

    Mathematically equal to ``sqrt(RMSE² - BIAS²)``, but computed directly
    to avoid catastrophic cancellation when |BIAS| ≈ RMSE.
    """
    M_, O_ = _aligned(M, O)
    if M_.size == 0:
        return float("nan")
    m_diff = M_ - np.mean(M_)
    o_diff = O_ - np.mean(O_)
    return float(np.sqrt(np.mean((m_diff - o_diff) ** 2)))


def sd(x: np.ndarray, ddof: int = 0) -> float:
    """Standard deviation of finite values, default ddof=0."""
    x_arr = np.asarray(x, dtype=float)
    finite = x_arr[~np.isnan(x_arr)]
    if finite.size <= ddof:
        return float("nan")
    return float(np.std(finite, ddof=ddof))


def pearson(M: np.ndarray, O: np.ndarray) -> float:
    """Pearson correlation between aligned finite (M, O) pairs."""
    M_, O_ = _aligned(M, O)
    if M_.size < 2:
        return float("nan")
    sd_M = np.std(M_, ddof=0)
    sd_O = np.std(O_, ddof=0)
    if sd_M == 0 or sd_O == 0:
        return float("nan")
    return float(np.corrcoef(M_, O_)[0, 1])


def mean(x: np.ndarray) -> float:
    """Mean of finite values."""
    x_arr = np.asarray(x, dtype=float)
    finite = x_arr[~np.isnan(x_arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def n_valid(*arrays) -> int:
    """Count of paired non-NaN samples."""
    aligned = _aligned(*arrays)
    if not aligned:
        return 0
    return int(aligned[0].size)
