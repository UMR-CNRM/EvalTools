"""
End-to-end orchestration (Tech Spec §8).

Single public entry point: ``run_assessment(config_path)``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from fmm_assess import (
    aggregations, filters, indicators, io_model, io_obs, io_startup, uncertainty,
)
from fmm_assess.config import RunConfig, load_run_yaml
from fmm_assess.indicators import (
    AggregateResult, PerStationResult,
    aggregate as aggregate_indicators,
    compute_per_station,
)
from fmm_assess.plots.radar           import plot_radar
from fmm_assess.plots.target          import plot_target
from fmm_assess.plots.ts_report       import plot_ts_report
from fmm_assess.plots.scatter         import plot_scatter
from fmm_assess.plots.taylor          import plot_taylor
from fmm_assess.plots.scatter_dyneval import plot_scatter_dyneval
from fmm_assess.plots.bars            import plot_bars
from fmm_assess.plots.timeseries      import plot_timeseries

# Plotly counterparts live in the SAME module as the matplotlib functions
# above (one file per figure, two functions: `plot_<name>` and
# `plot_<name>_plotly`). plotly is a hard dependency of the package.
from fmm_assess.plots.radar           import plot_radar_plotly
from fmm_assess.plots.target          import plot_target_plotly
from fmm_assess.plots.ts_report       import plot_ts_report_plotly
from fmm_assess.plots.scatter         import plot_scatter_plotly
from fmm_assess.plots.taylor          import plot_taylor_plotly
from fmm_assess.plots.scatter_dyneval import plot_scatter_dyneval_plotly
from fmm_assess.plots.bars            import plot_bars_plotly
from fmm_assess.plots.timeseries      import plot_timeseries_plotly


logger = logging.getLogger(__name__)


@dataclass
class Results:
    config: RunConfig
    per_station: List[PerStationResult]
    aggregate: AggregateResult
    params_short: uncertainty.UncertaintyParams
    params_long: uncertainty.UncertaintyParams
    # --- Per-type extensions (default-empty so legacy callers building
    # a Results object directly stay working) ---
    # The run-level ``aggregate`` is the pooled view (all stations,
    # regardless of measurement type, contributing to the same p90s).
    # ``aggregate_by_type`` is the partitioned view (one AggregateResult
    # per measurement type present in the kept-station population).
    # ``params_short`` / ``params_long`` hold the run-default-type
    # params for back-compat with callers that index a single value;
    # ``params_short_by_type`` / ``params_long_by_type`` are the dicts
    # that compute_per_station actually consumed.
    aggregate_by_type: dict = field(default_factory=dict)
    params_short_by_type: dict = field(default_factory=dict)
    params_long_by_type: dict = field(default_factory=dict)


# Sub-directory names for figure backends inside the run's outputs.dir.
# Mirrors the FORECAST tool conversion convention. CSVs and run.log
# stay at the top level of outputs.dir; only figures are routed below.
_MPLOTL_SUBDIR = "mplotl"   # matplotlib figures
_PLTLY_SUBDIR  = "pltly"    # plotly figures


def _save_fig(fig, out_dir: Path, base: str, formats, dpi: int):
    """Save a matplotlib figure under ``<out_dir>/mplotl/<base>.<fmt>``.

    Creates the subdirectory on demand. Pass the run's top-level
    outputs directory (``cfg.outputs.dir``) as ``out_dir`` — the
    ``mplotl/`` segment is appended internally so every call site
    can stay backend-agnostic.
    """
    mplotl_dir = out_dir / _MPLOTL_SUBDIR
    mplotl_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(mplotl_dir / f"{base}.{fmt}", dpi=dpi, bbox_inches="tight")


def _save_fig_plotly(fig, out_dir: Path, base: str, formats, dpi: int):
    """Save a plotly figure under ``<out_dir>/pltly/<base>.html`` (always)
    and ``<out_dir>/pltly/<base>.<fmt>`` for each requested static format
    (if the optional ``kaleido`` dependency is installed).

    HTML is the primary plotly output — self-contained, interactive,
    opens in any browser. PNG/PDF/SVG export needs ``kaleido``; if it's
    not installed we silently skip static export so the pipeline still
    produces the HTML.
    """
    pltly_dir = out_dir / _PLTLY_SUBDIR
    pltly_dir.mkdir(parents=True, exist_ok=True)
    # Always write a self-contained HTML.
    try:
        fig.write_html(str(pltly_dir / f"{base}.html"),
                       include_plotlyjs="cdn",
                       full_html=True)
    except Exception as e:
        logger.warning("Failed to write plotly HTML %s: %s", base, e)
        return
    # Optional static export via kaleido.
    for fmt in formats:
        try:
            fig.write_image(str(pltly_dir / f"{base}.{fmt}"),
                            width=fig.layout.width, height=fig.layout.height,
                            scale=max(1, int(dpi / 96)))
        except Exception as e:
            # kaleido not installed (or fmt unsupported) — HTML is fine on its own.
            logger.debug("Skipping plotly static %s export: %s", fmt, e)
            break  # don't keep trying other formats if kaleido is missing


def _write_per_station_csv(per_station, path: Path, agg=None):
    """Write the per-station CSV.

    Extra columns ``coh_seasonal``, ``coh_week``, ``coh_day``,
    ``MPI_UT_UB``, ``MPI_UB_RB`` are populated from ``agg`` when
    provided. The coherence values are the per-station contribution
    behind the ``MPI_coherence`` cell that applies to that station
    (looked up by the station's ``station_type``: industrial ↔
    industry, traffic ↔ traffic, background ↔ background). The
    gradient values are signed and only defined for the near-source
    class of each gradient — UT for UT-UB, UB for UB-RB; NaN for
    every other station. When ``agg`` is ``None`` these columns
    are written as NaN to keep the schema stable across callers.
    """
    # Build lookups: station_code → coherence value per contrast,
    # and station_code → signed gradient. The per-station vectors
    # behind the 3×3 coherence grid only carry a value for the
    # station's own class, so we collapse the 3 cells the station
    # belongs to into 3 scalar lookups (one per contrast).
    coh_lookup = {"seasonal": {}, "week": {}, "day": {}}
    ut_ub_lookup: dict = {}
    ub_rb_lookup: dict = {}
    if agg is not None:
        # Coherence: dict[(contrast, cls_lbl)] → [(code, |Δ_s|), ...]
        # Each station's code appears in EXACTLY ONE cls_lbl group
        # per contrast (because cls_lbl is derived from its own
        # station_type). So we can flatten across cls_lbl safely.
        for (contrast, _cls), pairs in agg.MPI_coherence_distributions.items():
            tbl = coh_lookup.get(contrast)
            if tbl is None:
                continue
            for code, val in pairs:
                tbl[code] = val
        for code, val in agg.MPI_UT_UB_distribution:
            ut_ub_lookup[code] = val
        for code, val in agg.MPI_UB_RB_distribution:
            ub_rb_lookup[code] = val

    rows = []
    for s in per_station:
        rows.append({
            "station": s.station,
            "station_type": s.station_type,
            "area_type": s.area_type,
            # Per-station measurement type ('fixed' | 'indicative'). Placed
            # immediately after area_type so downstream FAIRMODE consumers
            # see all station-attribute columns clustered before the numeric
            # indicator block (n_valid_* onward). Old all-fixed runs end up
            # with a column full of 'fixed' — which is what they should
            # have been emitting all along under the explicit MQOR
            # convention.
            "measurement_type": s.measurement_type,
            "n_valid_short": s.n_valid_short,
            "n_valid_long": s.n_valid_long,
            "mean_O": s.mean_O, "mean_M": s.mean_M,
            "sigma_O": s.sigma_O, "sigma_M": s.sigma_M,
            "R": s.R,
            "BIAS": s.BIAS, "RMSE": s.RMSE, "CRMSE": s.CRMSE,
            "O_bar": s.O_bar, "M_bar": s.M_bar,
            "D_short": s.D_short, "D_long": s.D_long,
            "MQI_short": s.MQI_short, "MQI_long": s.MQI_long,
            "TI_B": s.TI_B, "TI_R": s.TI_R, "TI_sigma": s.TI_sigma,
            "dWS_obs": s.dWS_obs, "dWS_mod": s.dWS_mod,
            "dWkWe_obs": s.dWkWe_obs, "dWkWe_mod": s.dWkWe_mod,
            "dDN_obs": s.dDN_obs, "dDN_mod": s.dDN_mod,
            # Coherence (final §7.7 normalised values, absolute):
            # one value per contrast that applies to this station.
            # NaN where the station's class has no value in that
            # contrast (e.g. day-night for non-hourly aggregations).
            "coh_seasonal": coh_lookup["seasonal"].get(s.station, float("nan")),
            "coh_week":     coh_lookup["week"].get(s.station,     float("nan")),
            "coh_day":      coh_lookup["day"].get(s.station,      float("nan")),
            # Signed gradient values; NaN for stations that aren't
            # in the near-source class of the relevant gradient.
            "MPI_UT_UB": ut_ub_lookup.get(s.station, float("nan")),
            "MPI_UB_RB": ub_rb_lookup.get(s.station, float("nan")),
        })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")


def _pass_or_blank(value, passed):
    """Pass/fail verdict only when the indicator value is finite.

    A NaN indicator cannot be computed (e.g. a short-only pollutant has no
    long-term MQI/SI, a long-only pollutant has no short-term MQI/TI), so it
    has no PASS/FAIL verdict — return ``None`` and let the CSV writer leave
    the cell empty rather than reporting a spurious FAIL.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return passed if np.isfinite(v) else None


def _write_summary_csv(agg: AggregateResult, run_id: str, path: Path):
    pd.DataFrame([{
        "run_id": run_id, "n_stations": agg.n_stations,
        "MQI_short_p90": agg.MQI_short_p90, "MQO_short_pass": _pass_or_blank(agg.MQI_short_p90, agg.MQO_short_pass),
        "MQI_long_p90":  agg.MQI_long_p90,  "MQO_long_pass":  _pass_or_blank(agg.MQI_long_p90,  agg.MQO_long_pass),
        "TI_B_p90":      agg.TI_B_p90,      "TI_B_pass":      _pass_or_blank(agg.TI_B_p90,      agg.TI_B_pass),
        "TI_R_p90":      agg.TI_R_p90,      "TI_R_pass":      _pass_or_blank(agg.TI_R_p90,      agg.TI_R_pass),
        "TI_sigma_p90":  agg.TI_sigma_p90,  "TI_sigma_pass":  _pass_or_blank(agg.TI_sigma_p90,  agg.TI_sigma_pass),
        "SI_RMSE":       agg.SI_RMSE,       "SI_RMSE_pass":   _pass_or_blank(agg.SI_RMSE,       agg.SI_RMSE_pass),
        "SI_B":          agg.SI_B,          "SI_B_pass":      _pass_or_blank(agg.SI_B,          agg.SI_B_pass),
        "SI_R":          agg.SI_R,          "SI_R_pass":      _pass_or_blank(agg.SI_R,          agg.SI_R_pass),
        "SI_sigma":      agg.SI_sigma,      "SI_sigma_pass":  _pass_or_blank(agg.SI_sigma,      agg.SI_sigma_pass),
        "MPI_UB_RB":     agg.MPI_UB_RB,     "MPI_UB_RB_pass": _pass_or_blank(agg.MPI_UB_RB,     agg.MPI_UB_RB_pass),
        "MPI_UT_UB":     agg.MPI_UT_UB,     "MPI_UT_UB_pass": _pass_or_blank(agg.MPI_UT_UB,     agg.MPI_UT_UB_pass),
    }]).to_csv(path, index=False, float_format="%.6g")


def _write_summary_by_type_csv(
    agg_by_type: "dict[str, AggregateResult]",
    run_id: str,
    path: Path,
):
    """Network-level scalars partitioned by measurement type.

    Mirrors mqor's ``by_type`` slot in ``summarise_mqo_stats``. One row
    per measurement type that appears in the kept-station population —
    types absent from the run are not emitted, so a single-type run
    produces a one-row file equivalent to the main summary.

    Same column schema as ``_write_summary_csv`` plus a leading
    ``measurement_type`` column so the file is self-describing when
    sorted, merged, or pivoted downstream.
    """
    rows = []
    # Stable order: fixed first, then indicative, then anything else
    # alphabetically (defensive — only fixed/indicative are valid today).
    type_order = sorted(
        agg_by_type.keys(),
        key=lambda t: (0 if t == "fixed" else 1 if t == "indicative" else 2, t),
    )
    for mtype in type_order:
        agg = agg_by_type[mtype]
        rows.append({
            "run_id": run_id,
            "measurement_type": mtype,
            "n_stations": agg.n_stations,
            "MQI_short_p90": agg.MQI_short_p90, "MQO_short_pass": _pass_or_blank(agg.MQI_short_p90, agg.MQO_short_pass),
            "MQI_long_p90":  agg.MQI_long_p90,  "MQO_long_pass":  _pass_or_blank(agg.MQI_long_p90,  agg.MQO_long_pass),
            "TI_B_p90":      agg.TI_B_p90,      "TI_B_pass":      _pass_or_blank(agg.TI_B_p90,      agg.TI_B_pass),
            "TI_R_p90":      agg.TI_R_p90,      "TI_R_pass":      _pass_or_blank(agg.TI_R_p90,      agg.TI_R_pass),
            "TI_sigma_p90":  agg.TI_sigma_p90,  "TI_sigma_pass":  _pass_or_blank(agg.TI_sigma_p90,  agg.TI_sigma_pass),
            "SI_RMSE":       agg.SI_RMSE,       "SI_RMSE_pass":   _pass_or_blank(agg.SI_RMSE,       agg.SI_RMSE_pass),
            "SI_B":          agg.SI_B,          "SI_B_pass":      _pass_or_blank(agg.SI_B,          agg.SI_B_pass),
            "SI_R":          agg.SI_R,          "SI_R_pass":      _pass_or_blank(agg.SI_R,          agg.SI_R_pass),
            "SI_sigma":      agg.SI_sigma,      "SI_sigma_pass":  _pass_or_blank(agg.SI_sigma,      agg.SI_sigma_pass),
            "MPI_UB_RB":     agg.MPI_UB_RB,     "MPI_UB_RB_pass": _pass_or_blank(agg.MPI_UB_RB,     agg.MPI_UB_RB_pass),
            "MPI_UT_UB":     agg.MPI_UT_UB,     "MPI_UT_UB_pass": _pass_or_blank(agg.MPI_UT_UB,     agg.MPI_UT_UB_pass),
        })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")


def _write_coherence_csv(agg: AggregateResult, path: Path):
    # Long format: contrast, class, value, pass.
    rows = []
    for contrast in agg.MPI_coherence.index:
        for cls in agg.MPI_coherence.columns:
            v = agg.MPI_coherence.loc[contrast, cls]
            v = float(v) if pd.notna(v) else float("nan")
            p = agg.MPI_coherence_pass.loc[contrast, cls]
            p = bool(p) if pd.notna(p) else None
            rows.append({
                "contrast": contrast, "class": cls,
                "MPI": v, "pass": p,
            })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")


def run_assessment(config_path: str | Path) -> Results:
    """Top-level entry point."""
    cfg = load_run_yaml(config_path)
    out_dir = Path(cfg.outputs.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-run file log.
    log_path = out_dir / "run.log"
    pkg_logger = logging.getLogger("fmm_assess")
    pkg_logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    pkg_logger.addHandler(fh)

    logger.info("Starting run %s, pollutant=%s, year=%d, uncertainty=%s",
                cfg.run_id, cfg.pollutant, cfg.year, cfg.uncertainty_def)

    # --- IO --------------------------------------------------------------
    startup = io_startup.load_startup(cfg.inputs.startup_ini)
    if startup.year != cfg.year:
        logger.warning("startup.ini year (%d) differs from run.yaml year (%d); "
                       "using run.yaml year.", startup.year, cfg.year)
    stations = io_startup.filter_stations(
        startup, cfg.pollutant,
        list(cfg.include_station_types), list(cfg.include_area_types),
    )
    logger.info("Eligible stations after filter: %d", len(stations))

    obs_hourly = io_obs.load_dir(cfg.inputs.obs_dir, stations,
                                 cfg.pollutant, cfg.year)
    mod_hourly = io_model.load_model(cfg.inputs.model_file, stations,
                                     cfg.pollutant, cfg.year)
    logger.info("Loaded hourly: obs %s, mod %s",
                obs_hourly.shape, mod_hourly.shape)

    # --- Aggregations ----------------------------------------------------
    # The user-chosen 'time' (mqor column) drives the aggregation. When
    # unset, aggregate_* falls back to the FAIRMODE normative choice for
    # the pollutant (e.g. NO2 short → hourly, PM10 short → daily).
    obs_short = aggregations.aggregate_short(obs_hourly, cfg.pollutant, time=cfg.resolution_short)
    mod_short = aggregations.aggregate_short(mod_hourly, cfg.pollutant, time=cfg.resolution_short)
    obs_long = aggregations.aggregate_long(obs_hourly, cfg.pollutant, time=cfg.resolution_long)
    mod_long = aggregations.aggregate_long(mod_hourly, cfg.pollutant, time=cfg.resolution_long)

    # The Day/Night MPI (§3.7.3) needs hourly inputs, so it is only
    # meaningful when the short-term resolution is hourly. Compute that
    # from the chosen 'time' (with the normative fallback if unset).
    _effective_short_time = (
        cfg.resolution_short
        if cfg.resolution_short is not None
        else aggregations._DEFAULT_TIME_SHORT.get(cfg.pollutant.upper())
    )
    is_short_hourly = (
        _effective_short_time is not None
        and _effective_short_time.strip().lower() == "hourly"
    )

    # 75% rule per station, computed on short-term aggregation (the more
    # stringent in number-of-paired-values).
    kept_codes = filters.stations_meeting_capture(
        obs_short, mod_short, cfg.min_data_capture
    )
    logger.info("Stations passing %.0f%% rule: %d / %d",
                100 * cfg.min_data_capture, len(kept_codes), len(stations))
    if len(kept_codes) < cfg.min_stations:
        logger.warning(
            "Only %d stations after filtering — Guidance Document §5.2 "
            "recommends min %d. Reported 90th-percentile may be unreliable.",
            len(kept_codes), cfg.min_stations,
        )

    # Restrict.
    stations_kept = {c: stations[c] for c in kept_codes if c in stations}
    # Fill in cfg.measurement_type for any station that left the
    # MeasurementType column blank in startup.ini. After this call every
    # surviving Station.measurement_type is either 'fixed' or
    # 'indicative' — compute_per_station can dispatch unconditionally.
    stations_kept = io_startup.apply_run_default_type(
        stations_kept, cfg.measurement_type,
    )
    obs_short = obs_short.reindex(columns=kept_codes)
    mod_short = mod_short.reindex(columns=kept_codes)
    obs_long = obs_long.reindex(index=kept_codes)
    mod_long = mod_long.reindex(index=kept_codes)
    obs_hourly_kept = obs_hourly.reindex(columns=kept_codes)
    mod_hourly_kept = mod_hourly.reindex(columns=kept_codes)

    # --- Uncertainty params ----------------------------------------------
    # Build per-type dicts ({'fixed': ..., 'indicative': ...}). Only the
    # types actually present in the kept-station population are loaded —
    # so all-fixed networks still hit the params CSV exactly twice (once
    # short, once long), matching the legacy single-type behaviour.
    types_present = sorted({st.measurement_type for st in stations_kept.values()})
    if not types_present:
        # Edge case: no stations survived. Fall back to the run default
        # so the rest of the pipeline (which will produce empty p90s)
        # at least has well-formed UncertaintyParams to thread through.
        types_present = [cfg.measurement_type]

    # Some pollutants are defined for only one aggregation: benzene and the
    # heavy metals (lead, arsenic, cadmium, nickel, bap) are long-only; CO is
    # short-only. Requesting a missing (pollutant, term) would raise, so we
    # compute only the aggregations that the config requests AND the
    # uncertainty table provides.
    avail_by_type = {
        mtype: uncertainty.available_aggregations(
            cfg.pollutant, cfg.uncertainty_def, mtype, cfg.inputs.uncertainty)
        for mtype in types_present
    }
    avail = set().union(*avail_by_type.values()) if avail_by_type else set()
    requested = set(cfg.aggregations)
    compute_aggs = requested & avail
    if requested - avail:
        logger.warning(
            "Pollutant %s (%s): no uncertainty for aggregation(s) %s — the "
            "corresponding statistics and figures will be skipped.",
            cfg.pollutant, cfg.uncertainty_def, sorted(requested - avail),
        )
    if not compute_aggs:
        logger.warning(
            "Pollutant %s: none of the requested aggregations %s are "
            "available (have %s); output will be empty.",
            cfg.pollutant, sorted(requested), sorted(avail),
        )

    params_short_by_type: dict = {}
    params_long_by_type: dict = {}
    for mtype in types_present:
        if "short" in compute_aggs and "short" in avail_by_type[mtype]:
            params_short_by_type[mtype] = uncertainty.load_uncertainty(
                pollutant=cfg.pollutant, aggregation="short",
                definition=cfg.uncertainty_def,
                measurement_type=mtype,
                override_csv=cfg.inputs.uncertainty,
                resolution=cfg.resolution_short,
            )
        if "long" in compute_aggs and "long" in avail_by_type[mtype]:
            params_long_by_type[mtype] = uncertainty.load_uncertainty(
                pollutant=cfg.pollutant, aggregation="long",
                definition=cfg.uncertainty_def,
                measurement_type=mtype,
                override_csv=cfg.inputs.uncertainty,
                resolution=cfg.resolution_long,
            )
        logger.info(
            "Uncertainty: %s, type=%s, β_short=%s, β_long=%s",
            cfg.uncertainty_def, mtype,
            f"{params_short_by_type[mtype].beta:.3f}" if mtype in params_short_by_type else "n/a",
            f"{params_long_by_type[mtype].beta:.3f}" if mtype in params_long_by_type else "n/a",
        )

    # Which aggregations actually got loaded — gates downstream figures.
    has_short = bool(params_short_by_type)
    has_long = bool(params_long_by_type)

    # Legacy single-value handles, pinned to cfg.measurement_type. These
    # feed the pooled run-level aggregate(), the plots, and the legacy
    # Results.params_short / Results.params_long fields. They may be None
    # for a single-aggregation pollutant (the missing side). When the run
    # default itself is not represented in the network we fall back to the
    # first-present type so the plot title still shows real numbers.
    _default_type = (
        cfg.measurement_type if cfg.measurement_type in types_present
        else types_present[0]
    )
    params_short = params_short_by_type.get(_default_type)
    params_long = params_long_by_type.get(_default_type)

    # --- Per-station indicators ------------------------------------------
    per_station = compute_per_station(
        obs_short_hourly=obs_hourly_kept,
        mod_short_hourly=mod_hourly_kept,
        obs_short=obs_short, mod_short=mod_short,
        obs_long=obs_long, mod_long=mod_long,
        stations=stations_kept,
        # Dict dispatch: each station picks its own row via
        # Station.measurement_type. For all-fixed networks this dict has
        # exactly one entry, so compute_per_station behaves identically
        # to the legacy single-params path.
        params_short=params_short_by_type,
        params_long=params_long_by_type,
        is_short_hourly=is_short_hourly,
    )
    logger.info("Computed per-station indicators for %d stations", len(per_station))

    # --- Aggregate -------------------------------------------------------
    # Pooled view: every station contributes to the same p90s, regardless
    # of measurement_type. This is the legacy network-level summary and
    # the one the plots key off — preserving bit-identity with the
    # all-fixed baseline.
    agg = aggregate_indicators(per_station, params_long, is_short_hourly)
    logger.info(
        "MQI_short_p90=%.3f (%s), MQI_long_p90=%.3f (%s)",
        agg.MQI_short_p90, "PASS" if agg.MQO_short_pass else "FAIL",
        agg.MQI_long_p90, "PASS" if agg.MQO_long_pass else "FAIL",
    )

    # Partitioned view: one AggregateResult per measurement type present
    # in the network. The per-station MQI / TI values on each
    # PerStationResult are already normalised by that station's own U(O)
    # (compute_per_station did the dispatch), so we can just filter and
    # re-aggregate. The SI denominator inside aggregate() uses the
    # passed-in params_long — we route each type's own params_long here
    # so the per-type SI numbers are computed consistently with that
    # type's uncertainty curve.
    agg_by_type: dict = {}
    for mtype in types_present:
        subset = [s for s in per_station if s.measurement_type == mtype]
        if not subset:
            continue
        agg_by_type[mtype] = aggregate_indicators(
            subset, params_long_by_type.get(mtype), is_short_hourly,
        )
        logger.info(
            "By-type [%s]: n=%d, MQI_short_p90=%.3f, MQI_long_p90=%.3f",
            mtype, agg_by_type[mtype].n_stations,
            agg_by_type[mtype].MQI_short_p90,
            agg_by_type[mtype].MQI_long_p90,
        )

    # --- CSV outputs -----------------------------------------------------
    _write_per_station_csv(per_station,
                           out_dir / f"per_station_{cfg.run_id}.csv",
                           agg=agg)
    _write_summary_csv(agg, cfg.run_id,
                       out_dir / f"summary_{cfg.run_id}.csv")
    # Per-type summary: always written (even when only one type is
    # present), so downstream scripts can rely on the file existing.
    # For an all-fixed run this file has one row equivalent to the
    # main summary.
    _write_summary_by_type_csv(agg_by_type, cfg.run_id,
                               out_dir / f"summary_by_type_{cfg.run_id}.csv")
    _write_coherence_csv(agg, out_dir / f"summary_temporal_coherence_{cfg.run_id}.csv")

    # --- Figures ---------------------------------------------------------
    # Gate each figure on the aggregation(s) it needs, so a single-
    # aggregation pollutant produces only what can be computed:
    #   radar, ts_report                            -> need short AND long
    #   target, taylor, scatter_dyneval, timeseries -> need short
    #   scatter, bars                               -> need long
    formats = cfg.outputs.formats
    dpi = cfg.outputs.dpi
    skipped_figs: list = []

    if has_short and has_long:
        fig = plot_radar(per_station, agg, cfg.pollutant, cfg.year,
                         cfg.uncertainty_def, params_short, params_long,
                         params_short_by_type=params_short_by_type,
                         params_long_by_type=params_long_by_type,
                         agg_by_type=agg_by_type)
        _save_fig(fig, out_dir, "radar", formats, dpi)
        fig_plotly = plot_radar_plotly(per_station, agg, cfg.pollutant, cfg.year,
                                       cfg.uncertainty_def, params_short, params_long,
                                       params_short_by_type=params_short_by_type,
                                       params_long_by_type=params_long_by_type,
                                       agg_by_type=agg_by_type)
        _save_fig_plotly(fig_plotly, out_dir, "radar", formats, dpi)

        fig = plot_ts_report(per_station, agg, cfg.pollutant, cfg.year,
                             cfg.uncertainty_def,
                             agg_by_type=agg_by_type)
        _save_fig(fig, out_dir, "ts_report", formats, dpi)
        fig_plotly = plot_ts_report_plotly(per_station, agg, cfg.pollutant,
                                           cfg.year, cfg.uncertainty_def,
                                           agg_by_type=agg_by_type)
        _save_fig_plotly(fig_plotly, out_dir, "ts_report", formats, dpi)
    else:
        skipped_figs += ["radar", "ts_report"]

    if has_short:
        fig = plot_target(per_station, agg, cfg.pollutant, cfg.year,
                          cfg.uncertainty_def, params_short,
                          params_short_by_type=params_short_by_type)
        _save_fig(fig, out_dir, "target", formats, dpi)
        fig_plotly = plot_target_plotly(per_station, agg, cfg.pollutant, cfg.year,
                                        cfg.uncertainty_def, params_short,
                                        params_short_by_type=params_short_by_type)
        _save_fig_plotly(fig_plotly, out_dir, "target", formats, dpi)

        fig = plot_taylor(per_station, agg, cfg.pollutant, cfg.year)
        _save_fig(fig, out_dir, "taylor", formats, dpi)
        fig_plotly = plot_taylor_plotly(per_station, agg, cfg.pollutant, cfg.year)
        _save_fig_plotly(fig_plotly, out_dir, "taylor", formats, dpi)

        fig = plot_scatter_dyneval(per_station, cfg.pollutant, cfg.year,
                                   is_short_hourly)
        _save_fig(fig, out_dir, "scatter_dyneval", formats, dpi)
        fig_plotly = plot_scatter_dyneval_plotly(per_station, cfg.pollutant,
                                                 cfg.year, is_short_hourly)
        _save_fig_plotly(fig_plotly, out_dir, "scatter_dyneval", formats, dpi)
    else:
        skipped_figs += ["target", "taylor", "scatter_dyneval"]

    if has_long:
        fig = plot_scatter(per_station, agg, params_long, cfg.pollutant,
                           cfg.year, cfg.uncertainty_def,
                           params_long_by_type=params_long_by_type,
                           agg_by_type=agg_by_type)
        _save_fig(fig, out_dir, "scatter", formats, dpi)
        fig_plotly = plot_scatter_plotly(per_station, agg, params_long, cfg.pollutant,
                                         cfg.year, cfg.uncertainty_def,
                                         params_long_by_type=params_long_by_type,
                                         agg_by_type=agg_by_type)
        _save_fig_plotly(fig_plotly, out_dir, "scatter", formats, dpi)

        fig = plot_bars(per_station, cfg.pollutant, cfg.year)
        _save_fig(fig, out_dir, "bars", formats, dpi)
        fig_plotly = plot_bars_plotly(per_station, cfg.pollutant, cfg.year)
        _save_fig_plotly(fig_plotly, out_dir, "bars", formats, dpi)
    else:
        skipped_figs += ["scatter", "bars"]

    # Time series (short, hourly): one per requested station code.
    if has_short:
        for code in cfg.timeseries.stations:
            if code not in obs_hourly.columns or code not in mod_hourly.columns:
                logger.warning("Timeseries: station '%s' not in dataset, skipped", code)
                continue
            fig = plot_timeseries(
                code, obs_hourly[code], mod_hourly[code],
                cfg.pollutant, cfg.year, cfg.timeseries.show_obs,
            )
            _save_fig(fig, out_dir, f"timeseries_{code}", formats, dpi)
            fig_plotly = plot_timeseries_plotly(
                code, obs_hourly[code], mod_hourly[code],
                cfg.pollutant, cfg.year, cfg.timeseries.show_obs,
            )
            _save_fig_plotly(fig_plotly, out_dir, f"timeseries_{code}",
                             formats, dpi)
    else:
        skipped_figs.append("timeseries")

    if skipped_figs:
        logger.warning(
            "Figures skipped for %s (available aggregations: %s): %s",
            cfg.pollutant, sorted(compute_aggs), sorted(set(skipped_figs)),
        )

    # Close all figures so Spyder's Plots pane doesn't accumulate.
    import matplotlib.pyplot as plt
    plt.close("all")

    pkg_logger.removeHandler(fh)
    fh.close()

    return Results(
        config=cfg,
        per_station=per_station,
        aggregate=agg,
        params_short=params_short,
        params_long=params_long,
        aggregate_by_type=agg_by_type,
        params_short_by_type=params_short_by_type,
        params_long_by_type=params_long_by_type,
    )
