"""
Measurement-uncertainty function U(O) - Tech Spec §5.

Two functional forms for U(O), selected via ``UncertaintyParams.definition``:

* ``"aaqd"`` - Directive 2024/2881 piecewise function (Guidance Document
  §3.3, Table 1):

      U(O) = U_phi + O · (U_LV - U_phi) / LV    if O <= LV
      U(O) =          O ·  U_LV          / LV   if O >  LV
      with U_LV = U_Ofix_LV_rel · LV.

* ``"cen"``  - CEN/TC 264/WG 43 smooth function (Guidance Document
  Annex 1; ``mqor`` ``scalar_uncer()``):

      U(O) = U_rv · sqrt( (1 - alpha²) · O² + alpha² · RV² )

Both branches return the absolute measurement uncertainty in µg/m³ at
the observation concentration O. The stringency factor β is **not**
applied here; β appears in the indicator denominator via
``sqrt(1 + β²)``.

The RMSU helper aggregates U(O) over a time series the same way for
both definitions — the mqor ``vec_rmsu()`` form:

    RMSU_O = sqrt( mean( U_of_O(O_t)² ) )

For the CEN curve this expands algebraically to
``U_rv · sqrt((1-α²)·(Ō²+σ²) + α²·RV²)`` (Guidance Document Annex 1
Eq. 22). The two forms are mathematically identical, so we simply call
``U_of_O`` and take the mean of squares — no separate branch needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from math import nan
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd


Definition = Literal["aaqd", "cen"]
# The MQI aggregation 'term' is always 'short' or 'long'. The finer
# time-resolution choices ('hourly', 'daily', 'max daily 8hr mean',
# 'annual', 'seasonal') live in the CSV 'time' column and can be
# disambiguated via load_uncertainty(..., resolution=...).
Aggregation = Literal["short", "long"]
MeasurementType = Literal["fixed", "indicative"]


# FAIRMODE-normative 'time' value for each (pollutant, term). Used by
# load_uncertainty as a fallback when the user does not pass 'resolution'
# and more than one row matches. The same mapping drives the default
# aggregation in fmm_assess.aggregations (see _DEFAULT_TIME_SHORT/LONG).
_DEFAULT_TIME = {
    ("NO2",  "short"): "hourly",
    ("NO2",  "long"):  "annual",
    ("SO2",  "short"): "hourly",
    ("SO2",  "long"):  "annual",
    ("O3",   "short"): "max daily 8hr mean",
    ("O3",   "long"):  "seasonal",
    ("PM10", "short"): "daily",
    ("PM10", "long"):  "annual",
    ("PM25", "short"): "daily",
    ("PM25", "long"):  "annual",
    ("CO",   "short"): "daily",
    # benzene, lead, arsenic, cadmium, nickel, bap have only 'annual' rows
    # so no disambiguation is ever needed.
}


@dataclass(frozen=True)
class UncertaintyParams:
    """Parameters needed to compute U(O) for one pollutant + aggregation.

    Fields not relevant to the active definition are left as NaN.
    """
    pollutant: str
    aggregation: Aggregation
    definition: Definition
    measurement_type: MeasurementType = "fixed"
    beta: float = nan
    # AAQD branch
    U_Ofix_LV_rel: float = nan
    LV: float = nan
    U_phi: float = nan
    # CEN branch
    Urv: float = nan
    RV: float = nan
    alpha: float = nan


def _load_bundled_csv(definition: Definition) -> pd.DataFrame:
    fname = "uncertainty_aaqd.csv" if definition == "aaqd" else "uncertainty_cen.csv"
    res = files("fmm_assess.data").joinpath(fname)
    with res.open("r") as f:
        # Both files use the mqor params.csv structure (semicolon-separated).
        # CEN: term;pollutant;time;type;rv_unit;rv;u_rv;a;b;status
        # AAQD: term;pollutant;time;type;rv_unit;rv;u_rv;u_phi;b
        # (no 'a' column — α has no meaning in the piecewise form; no
        # 'status' column — every AAQD row is first-class, the user picks
        # the (term, pollutant, time) combination via resolution_*.)
        return pd.read_csv(f, sep=";")


def _normalise_pollutant(name: str) -> str:
    """Normalise a CSV pollutant string to the internal convention.

    mqor uses lowercase pollutant names with a dot in 'pm2.5'. Internally
    fmm_assess uses uppercase and 'PM25' (no dot). Everything else
    upper-cases cleanly: 'no2' -> 'NO2', 'bap' -> 'BAP', etc.
    """
    s = str(name).strip().lower()
    if s == "pm2.5":
        return "PM25"
    return s.upper()


def _row_to_params(row, definition: Definition) -> UncertaintyParams:
    """Convert one CSV row into an UncertaintyParams object.

    Both CSVs follow the mqor params.csv schema. Column mapping:

        CSV column        →  UncertaintyParams field
        ---------------------------------------------
        term              →  aggregation         ('short' | 'long')
        pollutant         →  pollutant           (normalised, see above)
        type              →  measurement_type    ('fixed' | 'indicative')
        rv                →  RV    (CEN) | LV         (AAQD)
        u_rv              →  Urv   (CEN) | U_Ofix_LV_rel (AAQD)
        a                 →  alpha (CEN only — does not exist in AAQD)
        u_phi             →  U_phi (AAQD only — does not exist in CEN)
        b                 →  beta
    """
    pollutant = _normalise_pollutant(row["pollutant"])
    aggregation = str(row["term"]).lower()
    mtype = str(row["type"]).lower()
    beta = float(row["b"])
    if definition == "aaqd":
        return UncertaintyParams(
            pollutant=pollutant,
            aggregation=aggregation,
            definition="aaqd",
            measurement_type=mtype,
            beta=beta,
            U_Ofix_LV_rel=float(row["u_rv"]),
            LV=float(row["rv"]),
            U_phi=float(row["u_phi"]),
        )
    return UncertaintyParams(
        pollutant=pollutant,
        aggregation=aggregation,
        definition="cen",
        measurement_type=mtype,
        beta=beta,
        Urv=float(row["u_rv"]),
        RV=float(row["rv"]),
        alpha=float(row["a"]),
    )


def load_uncertainty(
    pollutant: str,
    aggregation: Aggregation,
    definition: Definition = "aaqd",
    measurement_type: MeasurementType = "fixed",
    override_csv: Optional[Path] = None,
    resolution: Optional[str] = None,
) -> UncertaintyParams:
    """Return parameters for the requested pollutant/aggregation/type.

    The bundled CSVs follow the mqor params.csv schema (semicolon-separated).
    CEN keeps mqor's 'status' column (normative | informative); AAQD does
    not have one — every AAQD row is first-class and the user picks the
    (term, pollutant, time) combination they want.

    When several rows match the same (pollutant, term, type) — e.g. NO2
    short-term has both 'hourly' and 'daily' rows — the loader resolves
    the ambiguity:

      * by the optional ``resolution`` argument, which matches the 'time'
        column (mqor convention; see ``mqor::mqo_params_default``);
      * otherwise, for CEN only, by preferring rows with
        ``status == 'normative'``.

    If both still leave more than one row, a ValueError is raised. For
    AAQD this happens whenever a (pollutant, term, type) combination has
    multiple time rows and the user does not specify ``resolution``.
    """
    if override_csv is not None:
        df = pd.read_csv(override_csv, sep=";")
    else:
        df = _load_bundled_csv(definition)
    poll = _normalise_pollutant(pollutant)
    mask = (
        (df["pollutant"].map(_normalise_pollutant) == poll)
        & (df["term"].str.lower() == aggregation)
        & (df["type"].str.lower() == measurement_type)
    )
    sub = df.loc[mask]
    if sub.empty:
        raise KeyError(
            f"No {definition} uncertainty row for "
            f"pollutant={poll}, aggregation={aggregation}, "
            f"measurement_type={measurement_type}"
        )
    if resolution is not None:
        sub = sub.loc[sub["time"].str.lower() == resolution.lower()]
        if sub.empty:
            raise KeyError(
                f"No {definition} uncertainty row for "
                f"pollutant={poll}, aggregation={aggregation}, "
                f"measurement_type={measurement_type}, resolution={resolution}"
            )
    elif len(sub) > 1:
        # CEN: prefer the row tagged 'normative' in mqor's params.csv.
        if "status" in sub.columns:
            normative = sub.loc[sub["status"].str.lower() == "normative"]
            if not normative.empty:
                sub = normative
        # AAQD (and CEN when status doesn't disambiguate): fall back to the
        # FAIRMODE-normative 'time' for this (pollutant, term). This keeps
        # existing NO2 / O3 / PM10 / PM2.5 YAMLs working without an
        # explicit 'resolution_*' setting.
        if len(sub) > 1:
            default_time = _DEFAULT_TIME.get((poll, aggregation))
            if default_time is not None:
                cand = sub.loc[sub["time"].str.lower() == default_time.lower()]
                if not cand.empty:
                    sub = cand
    if len(sub) > 1:
        choices = ", ".join(sub["time"].astype(str))
        raise ValueError(
            f"Multiple {definition} uncertainty rows match pollutant={poll}, "
            f"aggregation={aggregation}, measurement_type={measurement_type}. "
            f"Disambiguate via the 'resolution' argument; choices: {choices}"
        )
    return _row_to_params(sub.iloc[0], definition)


def available_aggregations(
    pollutant: str,
    definition: Definition = "aaqd",
    measurement_type: MeasurementType = "fixed",
    override_csv: Optional[Path] = None,
) -> set:
    """Aggregations ('short' / 'long') that have an uncertainty row.

    Some pollutants are defined for only one aggregation — benzene and the
    heavy metals (lead, arsenic, cadmium, nickel, bap) are long-only; CO is
    short-only. Callers use this to avoid requesting a (pollutant, term) that
    does not exist, which would otherwise raise in :func:`load_uncertainty`.
    """
    if override_csv is not None:
        df = pd.read_csv(override_csv, sep=";")
    else:
        df = _load_bundled_csv(definition)
    poll = _normalise_pollutant(pollutant)
    mask = (
        (df["pollutant"].map(_normalise_pollutant) == poll)
        & (df["type"].str.lower() == measurement_type)
    )
    return {str(t).lower() for t in df.loc[mask, "term"].unique()}


def U_of_O(O, params: UncertaintyParams) -> np.ndarray:
    """Absolute measurement uncertainty U(O) at concentration O, in µg/m³.

    Dispatches on ``params.definition``. NaN inputs propagate to NaN
    outputs. Negative concentrations are clamped to 0 for the piecewise
    AAQD branch (they should not occur in valid air-quality data, but a
    noisy zero line should not crash).
    """
    O_arr = np.asarray(O, dtype=float)

    if params.definition == "aaqd":
        LV = params.LV
        U_LV = params.U_Ofix_LV_rel * LV
        U_phi = params.U_phi
        with np.errstate(invalid="ignore"):
            O_pos = np.where(O_arr < 0, 0.0, O_arr)
            below = U_phi + O_pos * (U_LV - U_phi) / LV
            above = O_pos * U_LV / LV
            out = np.where(O_pos <= LV, below, above)
        return np.where(np.isnan(O_arr), np.nan, out)

    # CEN smooth form (mqor::scalar_uncer).
    inner = (1.0 - params.alpha ** 2) * (O_arr ** 2) + (params.alpha ** 2) * (params.RV ** 2)
    inner = np.where(inner < 0, 0.0, inner)
    return params.Urv * np.sqrt(inner)


def rmsu(O, params: UncertaintyParams) -> float:
    """Root-mean-square measurement uncertainty over a time series.

    The mqor ``vec_rmsu()`` form, applied uniformly for both AAQD and
    CEN curves:

        RMSU_O = sqrt( mean( U_of_O(O_t)² ) )

    over the finite values of ``O``. For a single-value input (e.g.
    long-term annual mean), this collapses to ``U_of_O(O)``.
    """
    O_arr = np.asarray(O, dtype=float)
    finite = O_arr[~np.isnan(O_arr)]
    if finite.size == 0:
        return float("nan")
    u = U_of_O(finite, params)
    return float(np.sqrt(np.mean(u ** 2)))
