"""
Indicators (Tech Spec §7) — every quantity defined in the Guidance
Document §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3.

Master rule (mqor convention): every MQI / MPI denominator is

    D = sqrt(1 + β²) · RMSU_O

The factor sqrt(1 + β²) is *the* stringency adjustment. It is applied
identically for ``uncertainty_def: aaqd`` and ``uncertainty_def: cen``.
The only thing differing between the two is what RMSU_O evaluates to
(because U(O) is shaped differently — see ``uncertainty.py``).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from fmm_assess import stats_core
from fmm_assess.uncertainty import UncertaintyParams, U_of_O, rmsu


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerStationResult:
    """All per-station quantities for one run."""
    station: str
    station_type: str
    area_type: str
    n_valid_short: int
    n_valid_long: int

    # raw paired stats (short-term)
    mean_O: float
    mean_M: float
    sigma_O: float
    sigma_M: float
    R: float
    BIAS: float
    RMSE: float
    CRMSE: float

    # annual single-value (long-term)
    O_bar: float
    M_bar: float

    # denominators
    D_short: float
    D_long: float

    # MQI
    MQI_short: float
    MQI_long: float

    # Temporal MPIs (§7.4)
    TI_B: float
    TI_R: float
    TI_sigma: float

    # Dynamic-evaluation deltas — feed the SDE plot and the §7.7 MPIs
    dWS_obs: float
    dWS_mod: float
    dWkWe_obs: float
    dWkWe_mod: float
    dDN_obs: float
    dDN_mod: float

    # Station geographic coordinates (needed for the nearest-reference-station
    # selection in the gradient MPIs UT-UB / UB-RB; see _gradient_mpi).
    # Default-NaN so legacy code that constructs PerStationResult positionally
    # without lat/lon keeps working — but in normal pipeline use these are
    # always populated from the startup.ini Station record.
    lat: float = float("nan")
    lon: float = float("nan")

    # Measurement type ('fixed' | 'indicative') — drives the U(O) curve
    # used to normalise this station's MQI / TI indicators. Populated by
    # the pipeline from Station.measurement_type (which in turn comes
    # from the optional 13th column of startup.ini, falling back to the
    # run-level default). Defaulted-string so legacy code paths that
    # construct PerStationResult by keyword without supplying this field
    # keep working — see e.g. tests/test_gradient_mpi.py and
    # tests/test_indicators.py, which build PerStationResult directly to
    # exercise the aggregation logic without going through the pipeline.
    measurement_type: str = "fixed"


@dataclass(frozen=True)
class AggregateResult:
    """Run-level scalars + the 3×3 temporal-coherence grid."""
    n_stations: int

    MQI_short_p90: float
    MQO_short_pass: bool
    MQI_long_p90: float
    MQO_long_pass: bool

    TI_B_p90: float
    TI_B_pass: bool
    TI_R_p90: float
    TI_R_pass: bool
    TI_sigma_p90: float
    TI_sigma_pass: bool

    SI_RMSE: float
    SI_RMSE_pass: bool
    SI_B: float
    SI_B_pass: bool
    SI_R: float
    SI_R_pass: bool
    SI_sigma: float
    SI_sigma_pass: bool

    MPI_UB_RB: float
    MPI_UB_RB_pass: bool
    MPI_UT_UB: float
    MPI_UT_UB_pass: bool

    # 3 × 3 grid: rows ('seasonal','week','day'), cols ('industry','traffic','background')
    MPI_coherence: pd.DataFrame
    MPI_coherence_pass: pd.DataFrame

    # ---- Optional per-station distributions (defaulted, must come last) ----
    # Per-station distribution behind each coherence-grid cell.
    # Keys: (contrast, class) — values: list of (station_code, |Δ_s|) tuples.
    # ts_report uses this to show the station-level distribution; the cell
    # scalar in MPI_coherence is the 90th percentile of these values.
    MPI_coherence_distributions: dict = field(default_factory=dict)
    # Per-station distribution behind each gradient MPI.
    # Each list contains (station_code, MPI_s) tuples for every near-source
    # station with a finite per-station MPI. The cell scalars MPI_UT_UB and
    # MPI_UB_RB are the 90th percentile of these per-station values.
    MPI_UB_RB_distribution: list = field(default_factory=list)
    MPI_UT_UB_distribution: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stringency(beta: float) -> float:
    """sqrt(1 + β²) — the mqor stringency factor."""
    if not np.isfinite(beta):
        return float("nan")
    return float(math.sqrt(1.0 + beta * beta))


def percentile_90(values: Sequence[float]) -> float:
    """
    90th-percentile by linear interpolation (Guidance Eq. 5 / mqor::mqo_percentile).

    Following the Guidance Document and the mqor R reference (which uses
    1-based indexing):

        n = floor(0.9 · N_s)                  (1-based rank)
        d = 0.9 · N_s - n
        p90 = x[n] + d · (x[n+1] - x[n])       (1-based x[1..N_s])

    Translated to 0-based Python (``arr_sorted[0..N_s-1]``):

        i0 = n - 1
        i1 = n
        p90 = arr_sorted[i0] + d · (arr_sorted[i1] - arr_sorted[i0])

    For values "smaller is better" (MQI, TI), the result is the worst-
    fulfilment number among the best 90 % of stations. Applied on the
    finite values only.
    """
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan")
    arr_sorted = np.sort(arr)
    n_s = arr_sorted.size
    if n_s == 1:
        return float(arr_sorted[0])
    target = 0.9 * n_s
    n_rank = int(math.floor(target))   # 1-based rank, per mqor::mqo_percentile
    d_interp = target - n_rank
    # 0-based Python indices: x[n] (1-based) == arr_sorted[n-1].
    i0 = max(min(n_rank - 1, n_s - 1), 0)
    i1 = max(min(n_rank,     n_s - 1), 0)
    return float(arr_sorted[i0] + d_interp * (arr_sorted[i1] - arr_sorted[i0]))


# ---------------------------------------------------------------------------
# Per-station: MQI, TI, dynamic-evaluation deltas
# ---------------------------------------------------------------------------


def _local_index(idx_utc: pd.DatetimeIndex, gmt_lag: int) -> pd.DatetimeIndex:
    """Convert a UTC index to local time by adding the station's gmt_lag."""
    return idx_utc.tz_convert(None) + pd.Timedelta(hours=gmt_lag) \
        if idx_utc.tz is not None else idx_utc + pd.Timedelta(hours=gmt_lag)


def _delta_winter_summer(values: pd.Series, gmt_lag: int) -> float:
    """mean(DJF) - mean(JJA) in local time."""
    if values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    djf = values.values[np.isin(local.month, [12, 1, 2])]
    jja = values.values[np.isin(local.month, [6, 7, 8])]
    djf = djf[~np.isnan(djf)]
    jja = jja[~np.isnan(jja)]
    if djf.size == 0 or jja.size == 0:
        return float("nan")
    return float(np.mean(djf) - np.mean(jja))


def _delta_week_weekend(values: pd.Series, gmt_lag: int) -> float:
    """mean(Mon-Fri) - mean(Sat-Sun) in local time."""
    if values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    week = values.values[local.dayofweek < 5]
    weekend = values.values[local.dayofweek >= 5]
    week = week[~np.isnan(week)]
    weekend = weekend[~np.isnan(weekend)]
    if week.size == 0 or weekend.size == 0:
        return float("nan")
    return float(np.mean(week) - np.mean(weekend))


def _delta_day_night(values: pd.Series, gmt_lag: int, is_hourly: bool) -> float:
    """mean(10:00–18:00) - mean(22:00–06:00) in local time. Hourly-only."""
    if not is_hourly or values.empty:
        return float("nan")
    local = _local_index(values.index, gmt_lag)
    h = local.hour
    day_mask = (h >= 10) & (h < 18)
    night_mask = (h >= 22) | (h < 6)
    day = values.values[day_mask]
    night = values.values[night_mask]
    day = day[~np.isnan(day)]
    night = night[~np.isnan(night)]
    if day.size == 0 or night.size == 0:
        return float("nan")
    return float(np.mean(day) - np.mean(night))


def _resolve_params(
    params: "UncertaintyParams | Dict[str, UncertaintyParams]",
    measurement_type: str,
    arg_name: str,
) -> "UncertaintyParams":
    """Look up the UncertaintyParams for a station's measurement_type.

    Supports two call conventions:

      * **Legacy** (mqor-style single-type runs): ``params`` is a single
        :class:`UncertaintyParams` object — used directly regardless of
        ``measurement_type``. This preserves the original
        ``compute_per_station`` signature for callers that don't care
        about mixed networks (and for backward-compat tests that
        construct one UncertaintyParams and pass it in).
      * **Mixed-network**: ``params`` is a ``dict`` keyed by
        ``measurement_type`` (``'fixed' | 'indicative'``). The dict is
        usually populated lazily by the pipeline, holding only the
        types that actually appear in the network — see
        ``pipeline._load_uncertainty_for_types``. A KeyError here is a
        pipeline bug (the dict should be built from the same station
        list).
    """
    if isinstance(params, dict):
        try:
            return params[measurement_type]
        except KeyError as e:
            raise KeyError(
                f"compute_per_station: {arg_name} dict has no entry for "
                f"measurement_type={measurement_type!r}. Got keys: "
                f"{sorted(params.keys())}"
            ) from e
    return params


def _resolve_params_opt(params, measurement_type: str, arg_name: str):
    """Like :func:`_resolve_params` but returns ``None`` when the whole
    aggregation was not loaded.

    The pollutant may be defined for only one aggregation (e.g. benzene and
    the heavy metals are long-only; CO is short-only). The pipeline then
    passes ``None`` or an empty dict for the unavailable side; here that
    becomes ``None`` and the caller leaves the corresponding denominator —
    and every indicator built on it — NaN. A *non-empty* dict that merely
    lacks the station's measurement_type is still a pipeline bug and raises.
    """
    if params is None:
        return None
    if isinstance(params, dict) and not params:
        return None
    return _resolve_params(params, measurement_type, arg_name)


def compute_per_station(
    obs_short_hourly: pd.DataFrame,   # the *hourly* obs, used for the Δ
    mod_short_hourly: pd.DataFrame,   # the *hourly* mod, used for the Δ
    obs_short: pd.DataFrame,          # short-term aggregated obs (could be hourly itself)
    mod_short: pd.DataFrame,          # short-term aggregated mod
    obs_long: pd.Series,              # annual means
    mod_long: pd.Series,
    stations,                          # dict[code -> Station]
    params_short,                      # UncertaintyParams OR dict[type → UncertaintyParams]
    params_long,                       # UncertaintyParams OR dict[type → UncertaintyParams]
    is_short_hourly: bool,
) -> List[PerStationResult]:
    """Compute every per-station quantity. Returns one row per station.

    ``params_short`` / ``params_long`` accept two forms (see
    :func:`_resolve_params` for the dispatch rule):

      * a single :class:`UncertaintyParams` — applied to every station
        (legacy / single-measurement-type runs);
      * a ``dict[str, UncertaintyParams]`` keyed by measurement type
        (``'fixed' | 'indicative'``) — each station's
        ``Station.measurement_type`` selects its own row, so a network
        with mixed fixed and indicative stations gets each station's
        MQI / TI normalised by the correct ``U(O)`` curve.

    The dispatch is per-station per-aggregation and is independent
    across the two calls (``params_short`` and ``params_long``), so a
    network can also mix definitions (e.g. all-fixed short-term + a
    handful of indicative annual readings) without special-casing here.
    """
    rows: List[PerStationResult] = []
    common = sorted(
        set(obs_short.columns) & set(mod_short.columns)
        & set(obs_long.index) & set(mod_long.index)
        & set(stations.keys())
    )
    for code in common:
        st = stations[code]

        # --- Resolve per-station uncertainty params -----------------------
        # st.measurement_type drives which row of the params CSV applies to
        # this station. The pipeline guarantees st.measurement_type is set
        # (apply_run_default_type fills blanks with the run default), so by
        # the time we get here it's either 'fixed' or 'indicative'.
        # When the caller passed a single UncertaintyParams (legacy single-
        # type runs), the dispatch is a no-op — see _resolve_params.
        st_mtype = st.measurement_type or "fixed"
        # params_short / params_long may be None or empty when the pollutant
        # is defined for only one aggregation (benzene/metals = long-only,
        # CO = short-only). The missing side resolves to None and leaves its
        # denominator NaN, so every indicator built on it is NaN.
        p_short = _resolve_params_opt(params_short, st_mtype, "params_short")
        p_long  = _resolve_params_opt(params_long,  st_mtype, "params_long")

        # Short-term paired arrays.
        O_s = obs_short[code].to_numpy(dtype=float)
        M_s = mod_short[code].to_numpy(dtype=float)
        finite_short = (~np.isnan(O_s)) & (~np.isnan(M_s))
        n_short = int(finite_short.sum())

        # Long-term single values.
        O_y = float(obs_long[code]) if code in obs_long.index else float("nan")
        M_y = float(mod_long[code]) if code in mod_long.index else float("nan")
        n_long = 1 if (np.isfinite(O_y) and np.isfinite(M_y)) else 0

        # Paired stats on short-term series.
        mean_O = stats_core.mean(O_s[finite_short]) if n_short else float("nan")
        mean_M = stats_core.mean(M_s[finite_short]) if n_short else float("nan")
        sigma_O = stats_core.sd(O_s[finite_short]) if n_short else float("nan")
        sigma_M = stats_core.sd(M_s[finite_short]) if n_short else float("nan")
        R = stats_core.pearson(M_s, O_s)
        b = stats_core.bias(M_s, O_s)
        r = stats_core.rmse(M_s, O_s)
        cr = stats_core.crmse(M_s, O_s)

        # Denominators (mqor: sqrt(1+β²) · RMSU_O).
        if n_short > 0 and p_short is not None:
            rmsu_short = rmsu(O_s[finite_short], p_short)
            D_short = _stringency(p_short.beta) * rmsu_short
        else:
            D_short = float("nan")

        if n_long > 0 and p_long is not None:
            rmsu_long = rmsu(np.array([O_y]), p_long)
            D_long = _stringency(p_long.beta) * rmsu_long
        else:
            D_long = float("nan")

        # MQI (Eqs. 1, 3).
        MQI_short = r / D_short if (D_short and np.isfinite(D_short) and D_short > 0) else float("nan")
        MQI_long = abs(M_y - O_y) / D_long if (D_long and np.isfinite(D_long) and D_long > 0) else float("nan")

        # Temporal MPIs (§7.4, mqor form).
        TI_B = (b / D_short) if (np.isfinite(b) and D_short and np.isfinite(D_short) and D_short > 0) else float("nan")
        if (np.isfinite(sigma_O) and np.isfinite(sigma_M) and np.isfinite(R)
                and D_short and np.isfinite(D_short) and D_short > 0):
            TI_R = math.sqrt(max(2.0 * sigma_O * sigma_M * (1.0 - R), 0.0)) / D_short
        else:
            TI_R = float("nan")
        TI_sigma = ((sigma_M - sigma_O) / D_short) if (np.isfinite(sigma_M) and np.isfinite(sigma_O)
                                                       and D_short and np.isfinite(D_short) and D_short > 0) else float("nan")

        # Dynamic-evaluation deltas, computed on the *hourly* series so the
        # Day/Night contrast is meaningful for NO2 (hourly short-term).
        if code in obs_short_hourly.columns and code in mod_short_hourly.columns:
            o_h = obs_short_hourly[code]
            m_h = mod_short_hourly[code]
            dWS_obs = _delta_winter_summer(o_h, st.gmt_lag)
            dWS_mod = _delta_winter_summer(m_h, st.gmt_lag)
            dWkWe_obs = _delta_week_weekend(o_h, st.gmt_lag)
            dWkWe_mod = _delta_week_weekend(m_h, st.gmt_lag)
            dDN_obs = _delta_day_night(o_h, st.gmt_lag, is_short_hourly)
            dDN_mod = _delta_day_night(m_h, st.gmt_lag, is_short_hourly)
        else:
            dWS_obs = dWS_mod = dWkWe_obs = dWkWe_mod = dDN_obs = dDN_mod = float("nan")

        rows.append(PerStationResult(
            station=code,
            station_type=st.station_type,
            area_type=st.area_type,
            n_valid_short=n_short,
            n_valid_long=n_long,
            mean_O=mean_O, mean_M=mean_M,
            sigma_O=sigma_O, sigma_M=sigma_M,
            R=R, BIAS=b, RMSE=r, CRMSE=cr,
            O_bar=O_y, M_bar=M_y,
            D_short=D_short, D_long=D_long,
            MQI_short=MQI_short, MQI_long=MQI_long,
            TI_B=TI_B, TI_R=TI_R, TI_sigma=TI_sigma,
            dWS_obs=dWS_obs, dWS_mod=dWS_mod,
            dWkWe_obs=dWkWe_obs, dWkWe_mod=dWkWe_mod,
            dDN_obs=dDN_obs, dDN_mod=dDN_mod,
            lat=float(st.lat), lon=float(st.lon),
            measurement_type=st_mtype,
        ))

    return rows


# ---------------------------------------------------------------------------
# Aggregations: SI, MPI gradients, temporal coherence
# ---------------------------------------------------------------------------


def _spatial_indicators(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
) -> Dict[str, float]:
    """Compute SI_RMSE, SI_B, SI_R, SI_σ (§7.5).

    First reduce each station to its annual mean (already in O_bar / M_bar),
    then apply paired statistics across the station population.

    Mixed-network policy (matching MQOR):
        MQOR computes SI exclusively per measurement type (see
        ``mqor::calc_longterm_type_stats``), using each type's own
        ``params_long``. There is no pooled SI in MQOR.

        Accordingly, when ``per_station`` contains more than one
        distinct ``measurement_type``, this function returns NaN for
        all four indicators. The caller (``aggregate_indicators``)
        will still build per-type aggregates separately by passing
        single-type subsets, and those per-type SIs are correct.

        Consumers (radar, ts_report, summary CSVs) treat a NaN pooled
        SI as a signal to look at ``agg_by_type`` instead.
    """
    # No long-term uncertainty (short-only pollutant, e.g. CO): SI is undefined.
    if params_long is None:
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}
    # Mixed-network short-circuit.
    mtypes = {(s.measurement_type or "fixed") for s in per_station}
    if len(mtypes) > 1:
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}

    O = np.array([s.O_bar for s in per_station], dtype=float)
    M = np.array([s.M_bar for s in per_station], dtype=float)
    finite = ~(np.isnan(O) | np.isnan(M))
    O = O[finite]
    M = M[finite]
    if O.size < 2:
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}

    rmse_sp = float(np.sqrt(np.mean((M - O) ** 2)))
    bias_sp = float(np.mean(M) - np.mean(O))
    # Spatial σ uses 1/(N_s − 1): the mqor::vec_sd `term="long"` form,
    # matching the Statistical-Indicators vignette (line 119) which writes
    # σ_{Ō}^{sp} with denominator √(N_s − 1).
    sigma_O_sp = float(np.std(O, ddof=1))
    sigma_M_sp = float(np.std(M, ddof=1))
    if sigma_O_sp > 0 and sigma_M_sp > 0:
        R_sp = float(np.corrcoef(M, O)[0, 1])
    else:
        R_sp = float("nan")

    # Denominator: sqrt(1+β²) · RMSU_Ō,sp
    rmsu_sp = rmsu(O, params_long)
    D_sp = _stringency(params_long.beta) * rmsu_sp
    if not (np.isfinite(D_sp) and D_sp > 0):
        return {"SI_RMSE": float("nan"), "SI_B": float("nan"),
                "SI_R": float("nan"), "SI_sigma": float("nan")}

    SI_RMSE = rmse_sp / D_sp
    SI_B = bias_sp / D_sp
    if np.isfinite(R_sp):
        SI_R = math.sqrt(max(2.0 * sigma_O_sp * sigma_M_sp * (1.0 - R_sp), 0.0)) / D_sp
    else:
        SI_R = float("nan")
    SI_sigma = (sigma_M_sp - sigma_O_sp) / D_sp

    return {"SI_RMSE": SI_RMSE, "SI_B": SI_B, "SI_R": SI_R, "SI_sigma": SI_sigma}


def _gradient_mpi(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    class_near_filter,
    class_ref_filter,
    name: str,
) -> tuple[float, list[tuple[str, float]]]:
    """MPI for a spatial gradient between two station classes (IDL DTLight).

    Follows the IDL DeltaToolLight convention (``DTLprog.pro`` lines
    498–531) — and its Python port by M. Marioni / D. De Marchi
    (``indicators/DTL/core/dtl.py``: ``evaluate_dyn_deviation`` plus
    ``_calc_and_store``):

    1. For each station ``s`` in the "near-source" class (e.g. UT or
       UB), pair it with the **geographically nearest** station of the
       reference class (e.g. UB or RB) using equirectangular great-
       circle distance.

    2. Compute a **signed** per-station normalised gradient with
       **separate** denominators for the source and target terms:

           g_s = (M_s − O_s) / D_s    −    (M_s' − O_s') / D_s'

       where ``D = √(1+β²) · U(Ō)`` is each station's own master-
       formula denominator (= ``s.D_long``), so the two stations use
       different denominators in general.

    3. The cell scalar is the 90th-percentile of the **absolute
       values** of the per-station signed gradients across near-source
       stations — matching Mirko's ``calc_perc`` (``utils.py`` line
       218: ``arr1 = np.abs(finite_arr)`` before the percentile).

    This is different from MQOR's "single-D pulled out + ``|·|`` per
    station" form. We retain that MQOR/§3.7.3-style convention for
    every other indicator (TI, SI, MQI); only the two spatial
    gradients and the temporal-coherence cells now follow the IDL
    convention by user request.

    Returns:
        (p90, per_station_pairs) — p90 is the cell scalar, and
        per_station_pairs is a list of ``(station_code, g_s)``
        tuples with the **signed** per-station value (one per
        near-source station with a finite g_s, in the same order
        as the near-source subset). ts_report consumes the signed
        list to show the station-level gradient distribution.
    """
    near = [s for s in per_station if class_near_filter(s)]
    ref  = [s for s in per_station if class_ref_filter(s)]
    if len(near) < 2 or len(ref) < 1:
        logger.warning("MPI %s: insufficient stations (near=%d, ref=%d); returning NaN",
                       name, len(near), len(ref))
        return float("nan"), []

    # Restrict the reference set to stations with finite annual means AND
    # finite coordinates (needed for the nearest-neighbour search below).
    ref_usable = [
        r for r in ref
        if np.isfinite(r.O_bar) and np.isfinite(r.M_bar)
        and np.isfinite(r.lat) and np.isfinite(r.lon)
    ]
    if len(ref_usable) < 1:
        logger.warning("MPI %s: no reference-class station has finite "
                       "(O_bar, M_bar, lat, lon); returning NaN", name)
        return float("nan"), []

    ref_lat = np.array([r.lat for r in ref_usable], dtype=float)
    ref_lon = np.array([r.lon for r in ref_usable], dtype=float)
    ref_O   = np.array([r.O_bar  for r in ref_usable], dtype=float)
    ref_M   = np.array([r.M_bar  for r in ref_usable], dtype=float)
    ref_D   = np.array([r.D_long for r in ref_usable], dtype=float)

    # Per-station signed normalised gradient vs the geographically nearest
    # reference-class station — SPLIT denominators per IDL DTLight
    # (DTLprog.pro lines 506–508):
    #
    #     dynDEs[8,s] = mean(M_s) / (β·U(Ō_s))       ; pre-stored
    #     dynDEs[9,s] = mean(O_s) / (β·U(Ō_s))       ; pre-stored
    #     difut = dynDEs[8,s_near] - dynDEs[9,s_near]
    #     difub = dynDEs[8,s_ref ] - dynDEs[9,s_ref ]
    #     hlpj  = difut - difub                       ; signed
    #
    # Algebraically:
    #     g_s = (M_s − O_s)/D_s − (M_s' − O_s')/D_s'
    #
    # Each station term uses its OWN D (its own √(1+β²)·U(Ō)) — not a
    # single D_s pulled out, as our earlier MQOR-aligned form did. This
    # matches the Python port by M. Marioni / D. De Marchi
    # (indicators/DTL/core/dtl.py ``_calc_and_store`` lines 504–516,
    # storing ``mod_corrected_mean = mean_mod/resHelp_long`` and
    # ``obs_corrected_mean = mean_obs/resHelp_long`` per station, then
    # ``final = src_diff - tgt_diff`` per the IDL).
    per_station_pairs: list[tuple[str, float]] = []
    for s in near:
        if not (np.isfinite(s.O_bar) and np.isfinite(s.M_bar)
                and np.isfinite(s.D_long) and s.D_long > 0
                and np.isfinite(s.lat) and np.isfinite(s.lon)):
            continue
        dlat = s.lat - ref_lat
        dlon = s.lon - ref_lon
        lat2 = (s.lat + ref_lat) * 0.5
        # Equirectangular squared-distance proxy, in degrees² weighted by
        # cos(mean latitude). Monotonic in true great-circle distance for
        # short ranges → safe to use directly for nearest-neighbour ranking
        # (DTLprog.pro line 502: distA2 = dlat² + (dlon·cos(lat2·π/180))²).
        cos_lat2 = np.cos(np.deg2rad(lat2))
        d2 = dlat * dlat + (dlon * cos_lat2) ** 2
        j_near = int(np.argmin(d2))
        D_ref = float(ref_D[j_near])
        if not (np.isfinite(D_ref) and D_ref > 0):
            continue
        # Split denominators — match IDL literal.
        src_term = (float(s.M_bar)        - float(s.O_bar))        / float(s.D_long)
        tgt_term = (float(ref_M[j_near])  - float(ref_O[j_near]))  / D_ref
        g_s = src_term - tgt_term            # signed
        per_station_pairs.append((s.station, g_s))

    if len(per_station_pairs) < 2:
        logger.warning("MPI %s: fewer than 2 finite near-source values, NaN", name)
        return float("nan"), per_station_pairs

    # p90 is taken over the ABSOLUTE values of the signed per-station
    # gradients, mirroring Mirko's ``calc_perc`` (utils.py line 218:
    # ``arr1 = np.abs(finite_arr)`` before the percentile). The stored
    # per-station distribution remains signed so ts_report can show the
    # actual gradient directions.
    p90 = percentile_90([abs(d) for _code, d in per_station_pairs])
    return float(p90), per_station_pairs


def _coherence_mpi_for_cell(
    per_station_subset: List[PerStationResult],
    contrast: Literal["seasonal", "week", "day"],
    params_long: UncertaintyParams,
    cell_name: str,
) -> tuple[float, np.ndarray]:
    """One cell of the §3.7.3 3×3 grid (one contrast × one station-type class).

    Indicator definition follows the IDL DeltaToolLight reference
    (``DTLprog.pro`` lines 391–401 + 578, 585, 591) — and its Python
    port by M. Marioni / D. De Marchi (``indicators/DTL/core/dtl.py``:
    ``evaluate_season_stats``):

        Δ_s = ( (M_high_s − O_high_s) − (M_low_s − O_low_s) )
              / ( √(1 + β²_long) · U(Ō_s) )

    The per-station value is **signed**: no absolute value is taken
    when forming Δ_s. The cell scalar is the 90th-percentile of the
    **absolute values** of the per-station Δ_s across stations of the
    class — matching Mirko's ``calc_perc`` (``utils.py`` line 218:
    ``arr1 = np.abs(finite_arr)`` before the percentile).

    The denominator ``D = √(1 + β²_long) · U(Ō_s)`` is identical to
    the master-formula denominator used by MQI and the TI/SI
    indicators, and matches DTL's ``betaY·critY`` (DTL stores
    ``betaY = √(1 + β²_CEN)`` directly in ``GoalsCriteria.pro``).

    Returns:
        (p90_abs, per_station_values) — p90_abs is the cell scalar
        (90th percentile of the |Δ_s| values across stations); the
        per_station_values vector carries the **signed** Δ_s in the
        same order as ``per_station_subset``. ts_report consumes the
        signed list to show the station-level distribution.
    """
    if len(per_station_subset) < 2:
        logger.warning("MPI coherence cell %s: fewer than 2 stations, NaN", cell_name)
        return float("nan"), np.array([], dtype=float)

    if contrast == "seasonal":
        obs_vals = np.array([s.dWS_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dWS_mod for s in per_station_subset], dtype=float)
    elif contrast == "week":
        obs_vals = np.array([s.dWkWe_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dWkWe_mod for s in per_station_subset], dtype=float)
    elif contrast == "day":
        obs_vals = np.array([s.dDN_obs for s in per_station_subset], dtype=float)
        mod_vals = np.array([s.dDN_mod for s in per_station_subset], dtype=float)
    else:
        raise ValueError(contrast)

    # Per-station denominator D_s = √(1 + β²) · U(Ō_s) — same master formula
    # as MQI / TI / SI (Guidance Document §3.7.3 Table 5).
    # ``s.D_long`` was computed in compute_per_station() as exactly this
    # quantity (line 279: D_long = _stringency(β_long) * rmsu_long, with
    # rmsu collapsing to U(Ō_s) for the single annual-mean input), so we
    # reuse it directly.
    D_per_station = np.array([s.D_long for s in per_station_subset], dtype=float)

    # Per-station normalised gradient Δm − Δo) / D_s.
    # SIGNED — matches IDL DTLight (DTLprog.pro lines 578, 585, 591):
    # ``hlp = dynDEs[hi,ss] - dynDEs[lo,ss]`` without abs(); then
    # ``calcPerc(hlp, 90.)`` is taken on the signed array.
    finite = (~np.isnan(obs_vals) & ~np.isnan(mod_vals)
              & ~np.isnan(D_per_station) & (D_per_station > 0))
    per_station_norm = np.full(len(per_station_subset), np.nan, dtype=float)
    if finite.any():
        per_station_norm[finite] = (
            (mod_vals[finite] - obs_vals[finite]) / D_per_station[finite]
        )

    finite_norm = per_station_norm[~np.isnan(per_station_norm)]
    if finite_norm.size < 2:
        logger.warning(
            "MPI coherence cell %s: fewer than 2 paired finite values, NaN",
            cell_name,
        )
        return float("nan"), per_station_norm

    p90 = percentile_90([abs(v) for v in finite_norm.tolist()])
    return float(p90), per_station_norm


def _coherence_grid(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    is_short_hourly: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build the 3×3 grid of §7.7 MPIs, pass-fail flags, and the per-station
    distribution behind every cell.

    Returns:
        values: DataFrame[contrast, class] → cell p90 (DTL convention)
        passes: DataFrame[contrast, class] → True/False/<NA>
        distributions: dict[(contrast, class) → list of (station_code, |Δ_s|)]
            Used by ts_report to show the station-level distribution behind
            each cell.
    """
    contrasts = ["seasonal", "week", "day"]
    classes = ["industry", "traffic", "background"]
    class_to_st = {"industry": "industrial", "traffic": "traffic", "background": "background"}

    values = pd.DataFrame(index=contrasts, columns=classes, dtype=float)
    passes = pd.DataFrame(index=contrasts, columns=classes, dtype=object)
    distributions: dict = {}

    for cls_lbl in classes:
        st_value = class_to_st[cls_lbl]
        subset = [s for s in per_station if s.station_type == st_value]
        for contrast in contrasts:
            cell_name = f"{contrast}-{cls_lbl}"
            if contrast == "day" and not is_short_hourly:
                # NaN by definition for non-hourly aggregations.
                values.loc[contrast, cls_lbl] = float("nan")
                passes.loc[contrast, cls_lbl] = pd.NA
                distributions[(contrast, cls_lbl)] = []
                continue
            v, per_station_vec = _coherence_mpi_for_cell(
                subset, contrast, params_long, cell_name
            )
            values.loc[contrast, cls_lbl] = v
            passes.loc[contrast, cls_lbl] = (v <= 1.0) if np.isfinite(v) else pd.NA
            distributions[(contrast, cls_lbl)] = [
                (s.station, float(d))
                for s, d in zip(subset, per_station_vec)
                if np.isfinite(d)
            ]

    return values, passes, distributions


def aggregate(
    per_station: List[PerStationResult],
    params_long: UncertaintyParams,
    is_short_hourly: bool,
) -> AggregateResult:
    """Build the run-level AggregateResult."""
    n = len(per_station)

    # MQI 90-th percentiles + pass flags.
    mqi_s_p90 = percentile_90([s.MQI_short for s in per_station])
    mqi_l_p90 = percentile_90([s.MQI_long for s in per_station])

    # TI 90-th percentiles use absolute values for the MPC check.
    ti_b_p90 = percentile_90([abs(s.TI_B) for s in per_station])
    ti_r_p90 = percentile_90([s.TI_R for s in per_station])  # already ≥ 0 by construction
    ti_s_p90 = percentile_90([abs(s.TI_sigma) for s in per_station])

    # Spatial MPIs.
    si = _spatial_indicators(per_station, params_long)

    # Gradient MPIs (§7.6).
    def _is_ub(s):
        return s.station_type == "background" and s.area_type == "urban"

    def _is_rb(s):
        return s.station_type == "background" and s.area_type == "rural"

    def _is_ut(s):
        return s.station_type == "traffic" and s.area_type == "urban"

    mpi_ub_rb, mpi_ub_rb_dist = _gradient_mpi(
        per_station, params_long, _is_ub, _is_rb, "UB-RB"
    )
    mpi_ut_ub, mpi_ut_ub_dist = _gradient_mpi(
        per_station, params_long, _is_ut, _is_ub, "UT-UB"
    )

    # Temporal-coherence grid (§7.7).
    coh_vals, coh_pass, coh_dists = _coherence_grid(
        per_station, params_long, is_short_hourly
    )

    def _ok(x, abs_check=False):
        if not np.isfinite(x):
            return False
        return (abs(x) <= 1.0) if abs_check else (x <= 1.0)

    return AggregateResult(
        n_stations=n,
        MQI_short_p90=mqi_s_p90, MQO_short_pass=_ok(mqi_s_p90),
        MQI_long_p90=mqi_l_p90, MQO_long_pass=_ok(mqi_l_p90),
        TI_B_p90=ti_b_p90, TI_B_pass=_ok(ti_b_p90),
        TI_R_p90=ti_r_p90, TI_R_pass=_ok(ti_r_p90),
        TI_sigma_p90=ti_s_p90, TI_sigma_pass=_ok(ti_s_p90),
        SI_RMSE=si["SI_RMSE"], SI_RMSE_pass=_ok(si["SI_RMSE"]),
        SI_B=si["SI_B"], SI_B_pass=_ok(si["SI_B"], abs_check=True),
        SI_R=si["SI_R"], SI_R_pass=_ok(si["SI_R"]),
        SI_sigma=si["SI_sigma"], SI_sigma_pass=_ok(si["SI_sigma"], abs_check=True),
        MPI_UB_RB=mpi_ub_rb, MPI_UB_RB_pass=_ok(mpi_ub_rb),
        MPI_UB_RB_distribution=mpi_ub_rb_dist,
        MPI_UT_UB=mpi_ut_ub, MPI_UT_UB_pass=_ok(mpi_ut_ub),
        MPI_UT_UB_distribution=mpi_ut_ub_dist,
        MPI_coherence=coh_vals, MPI_coherence_pass=coh_pass,
        MPI_coherence_distributions=coh_dists,
    )
