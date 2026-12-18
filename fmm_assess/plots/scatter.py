"""
Scatter plot (Tech Spec §9.4; Guidance Document §3.6.1, Fig. 2).

Layout matches the mqor R reference (``plot_mqi_scatter()`` long-term
variant). One dot per station:

  x = annual observed mean (Ō)
  y = annual modelled mean (M̄)

A black 1:1 line through the origin marks perfect agreement. A light-
blue acceptance corridor — bounded by curved blue edges — shows the
MQO-fulfilment zone:

  O − sqrt(1+β²)·U(O)  ≤  M  ≤  O + sqrt(1+β²)·U(O)

Stations inside the corridor satisfy MQI_long ≤ 1. The right-hand
legend column lists MQI_long, the long-term uncertainty parameters
(α, β, RV, U_Or(RV) for CEN; β, LV, U_φ, U_Of(LV)/LV for AAQD),
and the four spatial indicators SI_RMSE, SI_B, SI_R, SI_SD.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np


# Plotly is imported lazily at module level so that the matplotlib function
# above remains usable in environments where plotly is not installed. The
# `plot_<name>_plotly` function below raises a clear error in that case.
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None

from fmm_assess.indicators import AggregateResult, PerStationResult, _stringency
from fmm_assess.uncertainty import UncertaintyParams, U_of_O


# Style constants — kept consistent with target.py.
_MQOR_BLUE        = "#4f80c8"
_MQOR_GOLD        = "#f0a830"   # indicative-corridor / dot colour (MQOR convention)
_MQOR_BAND_FILL   = "#dde6f5"   # very light blue corridor fill — 'fixed'
_MQOR_BAND_EDGE   = "#4f80c8"   # blue edges — 'fixed'
_MQOR_BAND_FILL_IND = "#fbe7c2" # very light gold corridor fill — 'indicative'
_MQOR_BAND_EDGE_IND = "#f0a830" # gold edges — 'indicative'
_PASS, _FAIL      = "#188a3c", "#c62828"

# Per-station-type colouring is off by default — mqor reference uses one colour.
_COLOUR_BY_TYPE = False

_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}

# MQOR measurement-type palette (mirrors target.py).
_MTYPE_COLOURS = {
    "fixed":      _MQOR_BLUE,
    "indicative": _MQOR_GOLD,
}


def _is_mixed(params_by_type) -> bool:
    """Same convention as target._is_mixed: both 'fixed' and 'indicative'
    present in the per-type dict triggers the MQOR mixed-network layout
    (twin corridors, colour-coded dots, twin parameter values in side
    panel). Anything else falls back to the single-type layout.
    """
    if not params_by_type:
        return False
    keys = set(params_by_type.keys())
    return "fixed" in keys and "indicative" in keys


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage."""
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def plot_scatter(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_long_by_type=None,
    agg_by_type=None,
):
    """Render the long-term observed-vs-modelled scatter diagram.

    Parameters
    ----------
    per_station : list of PerStationResult
        Annual obs and model means live on ``O_bar`` / ``M_bar``.
    agg : AggregateResult
        Used for MQI_long p90, pass flag, and the four SI_* indicators
        rendered in the right-hand panel.
    params_long : UncertaintyParams
        The long-term row that drives the acceptance band U(O) curve.
        In a mixed-network run this is the *primary* row (the run-default
        measurement type); the other row(s) come via
        ``params_long_by_type``.
    params_long_by_type : dict[str, UncertaintyParams], optional
        Per-measurement-type long-term params. When both 'fixed' and
        'indicative' keys are present, the plot switches to the MQOR
        mixed-network layout: TWO acceptance corridors are drawn (blue
        for fixed, gold for indicative — both centred on the 1:1 line,
        the indicative one is wider because of its looser DQO); dots
        are coloured by station ``measurement_type``; the side panel
        shows twin parameter values (``β_long = 1.3, 0.87`` etc.) and
        twin SI values via ``agg_by_type``. For runs with only one
        type, pass ``None`` and the layout is identical to the
        previous release.
    agg_by_type : dict[str, AggregateResult], optional
        Per-measurement-type aggregates (from
        ``pipeline.Results.aggregate_by_type``). Drives the twin
        SI_RMSE/SI_B/SI_R/SI_SD values in the side panel when mixed.
        Ignored in single-type mode.
    """
    # Defensive guard: the previous signature accepted a float (β only).
    if not isinstance(params_long, UncertaintyParams):
        raise TypeError(
            "plot_scatter now expects the full UncertaintyParams object as "
            f"its 3rd argument (got {type(params_long).__name__}). "
            "Update the call site to pass params_long instead of "
            "params_long.beta."
        )
    mixed = _is_mixed(params_long_by_type)

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    # Slightly raised bottom margin and slightly lower top in mixed runs
    # so the top-of-axes colour key has room without clipping.
    fig.subplots_adjust(left=0.08, right=0.70,
                        top=0.88 if mixed else 0.94,
                        bottom=0.10)

    obs_means = np.array([s.O_bar for s in per_station], dtype=float)
    mod_means = np.array([s.M_bar for s in per_station], dtype=float)
    finite = ~(np.isnan(obs_means) | np.isnan(mod_means))
    if finite.sum() == 0:
        ax.text(0.5, 0.5, "No paired data", transform=ax.transAxes,
                ha="center", va="center")
        return fig

    # ---- Plot range: start at 0, fit to data with ~10 % margin ----------
    omax = float(np.nanmax(obs_means[finite]))
    mmax = float(np.nanmax(mod_means[finite]))
    plot_max = max(omax, mmax) * 1.15
    if plot_max <= 0 or not np.isfinite(plot_max):
        plot_max = 1.0

    # Background style.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ---- Acceptance corridor(s) ----------------------------------------
    # Single-type runs: ONE corridor, blue (or whatever the type implies,
    # but the bundled palette uses blue for both types of single-type run
    # to keep the figure visually identical to the previous release).
    # Mixed runs: TWO corridors, the indicative one drawn FIRST so the
    # fixed corridor lies on top — the indicative band is wider and would
    # otherwise hide the fixed band's edges.
    o_grid = np.linspace(0, plot_max, 300)

    def _draw_corridor(p, fill, edge, zorder_fill, zorder_edge):
        u = U_of_O(o_grid, p)
        half = _stringency(p.beta) * u
        lower = o_grid - half
        upper = o_grid + half
        ax.fill_between(o_grid, lower, upper,
                        color=fill, alpha=0.55, zorder=zorder_fill,
                        edgecolor="none")
        ax.plot(o_grid, lower, color=edge, linewidth=1.3, zorder=zorder_edge)
        ax.plot(o_grid, upper, color=edge, linewidth=1.3, zorder=zorder_edge)

    if mixed:
        # Wider (indicative) band first so the narrower (fixed) band's
        # edges remain visible on top.
        _draw_corridor(params_long_by_type["indicative"],
                       _MQOR_BAND_FILL_IND, _MQOR_BAND_EDGE_IND, 1, 2)
        _draw_corridor(params_long_by_type["fixed"],
                       _MQOR_BAND_FILL,     _MQOR_BAND_EDGE,     1, 2)
    else:
        _draw_corridor(params_long, _MQOR_BAND_FILL, _MQOR_BAND_EDGE, 1, 2)

    # ---- 1:1 line through origin ---------------------------------------
    ax.plot([0, plot_max], [0, plot_max],
            color="black", linewidth=1.1, zorder=3)

    # ---- Per-station dots ----------------------------------------------
    plotted_mtypes: dict = {}     # measurement_type -> handle (legend)
    plotted_handles: dict = {}    # station_type -> handle (legacy path)
    for s in per_station:
        if not (np.isfinite(s.O_bar) and np.isfinite(s.M_bar)):
            continue
        if mixed:
            mtype = s.measurement_type or "fixed"
            colour = _MTYPE_COLOURS.get(mtype, _MQOR_BLUE)
            label = None  # handled by top legend
        elif _COLOUR_BY_TYPE:
            colour = _TYPE_COLOURS.get(s.station_type, _MQOR_BLUE)
            label = s.station_type
        else:
            colour = _MQOR_BLUE
            label = None
        h = ax.plot(s.O_bar, s.M_bar, marker="o", linestyle="", markersize=8,
                    markeredgecolor=colour, markerfacecolor=colour,
                    alpha=0.85, zorder=4,
                    label=(label if (label and label not in plotted_handles) else None))[0]
        if label and label not in plotted_handles:
            plotted_handles[label] = h
        if mixed:
            plotted_mtypes.setdefault(s.measurement_type or "fixed", h)

    # ---- Axes ----------------------------------------------------------
    ax.set_xlim(0, plot_max)
    ax.set_ylim(0, plot_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("observed concentrations", fontsize=13)
    ax.set_ylabel("modelled concentrations", fontsize=13)
    ax.set_title(f"Scatter — {pollutant} {year}", fontsize=13,
                 fontweight="bold", pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---- Top legend for mixed-network runs -----------------------------
    # MQOR convention: small coloured-square (or dot) key above the
    # axes. We use a coloured square + label to match the reference.
    if mixed and plotted_mtypes:
        from matplotlib.patches import Patch
        order = [m for m in ("fixed", "indicative") if m in plotted_mtypes]
        handles = [Patch(facecolor=_MTYPE_COLOURS[m],
                         edgecolor=_MTYPE_COLOURS[m], alpha=0.55)
                   for m in order]
        fig.legend(handles, order,
                   loc="upper left", bbox_to_anchor=(0.08, 0.97),
                   ncol=len(order), frameon=False, fontsize=10,
                   handletextpad=0.4, columnspacing=1.5)
    elif _COLOUR_BY_TYPE and plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower right", fontsize=9, frameon=False)

    # ---- Right-hand legend column --------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def,
                     params_long, params_long_by_type, agg_by_type)

    return fig


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_long: UncertaintyParams,
    params_long_by_type=None,
    agg_by_type=None,
):
    """Right-hand legend column (mirrors target.py's panel for long-term).

    In a mixed-network run (both 'fixed' and 'indicative' rows present
    in ``params_long_by_type``), parameter rows AND the four SI
    indicators show twin values in the canonical (fixed, indicative)
    order — matching the MQOR reference layout. Single-type runs show
    one value per row, identical to the previous release.
    """
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")
    y = 0.92
    line = 0.034

    mixed = _is_mixed(params_long_by_type)
    if mixed:
        primary_pairs = [
            ("fixed", params_long_by_type["fixed"]),
            ("indicative", params_long_by_type["indicative"]),
        ]
    else:
        primary_pairs = [(params_long.measurement_type or "fixed",
                          params_long)]

    def _vals_param(extract, dp=2, suffix=""):
        return ", ".join(_fmt(extract(p), dp) + suffix
                         for _m, p in primary_pairs)

    # SI values are pulled from agg_by_type (one AggregateResult per
    # measurement type) when mixed, falling back to the pooled `agg`
    # otherwise. The MQOR reference shows "SI_RMSE = 0.4, 0.69" for
    # fixed/indicative, so we mirror that.
    def _vals_si(extract, dp=2):
        if mixed and agg_by_type:
            order = [m for m, _ in primary_pairs]
            vals = []
            for mtype in order:
                if mtype in agg_by_type:
                    vals.append(_fmt(extract(agg_by_type[mtype]), dp))
                else:
                    vals.append("—")
            return ", ".join(vals)
        return _fmt(extract(agg), dp)

    # ---- MQI block (long only, coloured green/red by pass/fail) --------
    long_kw = {**text_kw, "color": _PASS if agg.MQO_long_pass else _FAIL}
    flag    = "Pass" if agg.MQO_long_pass else "Fail"
    fig.text(x, y, fr"MQI$_{{\rm long,90th}}$ = {_fmt(agg.MQI_long_p90)} ({flag})",
             **long_kw); y -= line
    fig.text(x, y, f"Year = {year}",          **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}", **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block (long) ---------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()
    if udef == "cen":
        # α is shared across measurement types (bundled CSV).
        fig.text(x, y, fr"α$_{{\rm long}}$ = {_fmt(params_long.alpha, 2)}",  **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_vals_param(lambda p: p.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm long}}$ = {_vals_param(_reference_value, 0)}",  **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm long}}$) = {_vals_param(_u_of_rv_pct, 0, '%')}", **text_kw); y -= line
    else:
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_vals_param(lambda p: p.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm long}}$ = {_fmt(_reference_value(params_long), 0)}", **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_vals_param(lambda p: p.U_phi, 2)}",             **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_vals_param(_u_of_rv_pct, 0, '%')}", **text_kw); y -= line
    y -= line * 0.4

    # ---- Complementary indicators block (long: spatial SI_*) -----------
    # When mixed, SI_* show twin values (fixed, indicative) sourced from
    # agg_by_type. Otherwise the pooled `agg` values appear.
    fig.text(x, y, "Complementary", **head_kw); y -= line
    fig.text(x, y, "Indicators",    **head_kw); y -= line * 1.05
    fig.text(x, y, fr"SI$_{{\rm RMSE}}$ = {_vals_si(lambda a: a.SI_RMSE)}",   **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm B}}$ = {_vals_si(lambda a: a.SI_B)}",         **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm R}}$ = {_vals_si(lambda a: a.SI_R)}",         **text_kw); y -= line
    fig.text(x, y, fr"SI$_{{\rm SD}}$ = {_vals_si(lambda a: a.SI_sigma)}",    **text_kw); y -= line * 1.4

    # ---- Footer --------------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


def _fmt(v, decimals: int = 2) -> str:
    """Pretty-format a numeric scalar; 'NaN' if not finite.

    Coerces via ``float()`` first so an accidentally non-numeric value
    fails with a clear TypeError rather than the cryptic
    ``unsupported format string passed to <class>.__format__``.
    """
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"

# ===========================================================================
# Plotly counterpart of the matplotlib functions above.
# ===========================================================================

# Style constants (formerly fmm_assess.plots.plotly._style).
_PL_MQOR_BLUE      = "#4f80c8"
_PL_MQOR_GOLD      = "#f0a830"
_PL_MQOR_BAND_FILL = "rgba(221, 230, 245, 0.55)"
_PL_MQOR_BAND_EDGE = "#4f80c8"
_PL_MQOR_BAND_FILL_IND = "rgba(251, 231, 194, 0.55)"
_PL_MQOR_BAND_EDGE_IND = "#f0a830"
_PL_DISC_FILL      = "rgba(236, 236, 236, 0.85)"
_PL_DISC_EDGE      = "black"
_PL_PASS_GREEN     = "#188a3c"
_PL_FAIL_RED       = "#c62828"
_PL_DOT_RED        = "#e74c3c"
_PL_TYPE_COLOURS   = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}
_PL_MTYPE_COLOURS  = {
    "fixed":      _PL_MQOR_BLUE,
    "indicative": _PL_MQOR_GOLD,
}
_PL_LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Arial, Helvetica, sans-serif", size=15),
    margin=dict(l=60, r=240, t=70, b=60),
    showlegend=False,
)


def _pl_fmt(v, dp: int = 2) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if dp == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{dp}f}"


def plot_scatter_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    params_long: UncertaintyParams,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_long_by_type=None,
    agg_by_type=None,
):
    """Long-term scatter: annual observed vs modelled means, with corridor.

    See ``plot_scatter`` for the ``params_long_by_type`` /
    ``agg_by_type`` semantics — when both 'fixed' and 'indicative' are
    present, the plot adds the second (gold) acceptance corridor, splits
    dots into one trace per measurement type, and the side panel emits
    twin parameter + twin SI values.
    """
    if go is None:
        raise RuntimeError("plotly is not installed")
    mixed = _is_mixed(params_long_by_type)
    fig = go.Figure()

    obs = np.array([s.O_bar for s in per_station], dtype=float)
    mod = np.array([s.M_bar for s in per_station], dtype=float)
    codes = [s.station for s in per_station]
    mtypes = [(s.measurement_type or "fixed") for s in per_station]
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() == 0:
        fig.add_annotation(text="No paired data", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        fig.update_layout(width=1000, height=720, **_PL_LAYOUT_DEFAULTS)
        return fig

    plot_max = max(float(np.nanmax(obs[finite])),
                   float(np.nanmax(mod[finite]))) * 1.15
    if plot_max <= 0 or not np.isfinite(plot_max):
        plot_max = 1.0

    # ---- Acceptance corridor(s) ----------------------------------------
    o_grid = np.linspace(0, plot_max, 200)

    def _add_corridor(p, fill, edge):
        u = U_of_O(o_grid, p)
        half = _stringency(p.beta) * u
        upper = o_grid + half
        lower = np.clip(o_grid - half, 0, None)
        fig.add_trace(go.Scatter(
            x=np.concatenate([o_grid, o_grid[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself", fillcolor=fill,
            line=dict(color=edge, width=1.3),
            hoverinfo="skip", showlegend=False,
        ))

    if mixed:
        # Indicative (wider) first, then fixed (narrower) on top — same
        # z-order trick as the matplotlib version.
        _add_corridor(params_long_by_type["indicative"],
                      _PL_MQOR_BAND_FILL_IND, _PL_MQOR_BAND_EDGE_IND)
        _add_corridor(params_long_by_type["fixed"],
                      _PL_MQOR_BAND_FILL, _PL_MQOR_BAND_EDGE)
    else:
        _add_corridor(params_long, _PL_MQOR_BAND_FILL, _PL_MQOR_BAND_EDGE)

    # 1:1 line.
    fig.add_trace(go.Scatter(
        x=[0, plot_max], y=[0, plot_max],
        mode="lines", line=dict(color="black", width=1.1),
        hoverinfo="skip", showlegend=False,
    ))

    # ---- Station dots (one trace per measurement type when mixed) ------
    groups: dict = {}
    for i, ok in enumerate(finite):
        if not ok:
            continue
        m = mtypes[i] if mixed else "_pooled"
        g = groups.setdefault(m, {"x": [], "y": [], "codes": []})
        g["x"].append(float(obs[i]))
        g["y"].append(float(mod[i]))
        g["codes"].append(codes[i])

    order = (
        [m for m in ("fixed", "indicative") if m in groups]
        if mixed else list(groups.keys())
    )
    for mtype in order:
        g = groups[mtype]
        colour = (_PL_MTYPE_COLOURS.get(mtype, _PL_MQOR_BLUE)
                  if mixed else _PL_MQOR_BLUE)
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["y"], mode="markers",
            name=mtype if mixed else None,
            marker=dict(color=colour, size=9),
            customdata=g["codes"],
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                "O̅ = %{x:.2f} µg/m³<br>"
                "M̄ = %{y:.2f} µg/m³<extra></extra>"
            ),
            showlegend=bool(mixed),
        ))

    fig.update_xaxes(range=[0, plot_max], title="observed concentrations",
                     showgrid=True, gridcolor="#eee",
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[0, plot_max], title="modelled concentrations",
                     showgrid=True, gridcolor="#eee")

    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                       params_long, params_long_by_type, agg_by_type)

    layout_kw = dict(_PL_LAYOUT_DEFAULTS)
    if mixed:
        layout_kw["showlegend"] = True
        layout_kw["legend"] = dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="left", x=0.0,
        )
    fig.update_layout(
        title=f"Scatter — {pollutant} {year}",
        width=1000, height=720,
        **layout_kw,
    )
    return fig


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_long,
                       params_long_by_type=None, agg_by_type=None):
    """Right-hand side panel for the plotly scatter — twin-value-aware."""
    mixed = _is_mixed(params_long_by_type)
    if mixed:
        primary_pairs = [
            ("fixed", params_long_by_type["fixed"]),
            ("indicative", params_long_by_type["indicative"]),
        ]
    else:
        primary_pairs = [(params_long.measurement_type or "fixed",
                          params_long)]

    def _vals_param(extract, dp=2, suffix=""):
        return ", ".join(_pl_fmt(extract(p), dp) + suffix
                         for _m, p in primary_pairs)

    def _vals_si(extract, dp=2):
        if mixed and agg_by_type:
            order = [m for m, _ in primary_pairs]
            vals = []
            for mtype in order:
                if mtype in agg_by_type:
                    vals.append(_pl_fmt(extract(agg_by_type[mtype]), dp))
                else:
                    vals.append("—")
            return ", ".join(vals)
        return _pl_fmt(extract(agg), dp)

    long_pass = bool(agg.MQO_long_pass)
    long_colour = _PL_PASS_GREEN if long_pass else _PL_FAIL_RED

    lines = [
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>long,90th</sub> = {_pl_fmt(agg.MQI_long_p90)} "
        f"({'Pass' if long_pass else 'Fail'})</span>",
        f"Year = {year}",
        f"Pollutant = {pollutant}",
        "",
        "<b>Uncertainty Parameters</b>",
    ]
    udef = uncertainty_def.lower()
    if udef == "cen":
        lines += [
            f"α<sub>long</sub> = {_pl_fmt(params_long.alpha)}",
            f"β<sub>long</sub> = {_vals_param(lambda p: p.beta)}",
            f"RV<sub>long</sub> = {_vals_param(lambda p: p.RV, 0)}",
            f"U<sub>Or</sub>(RV<sub>long</sub>) = {_vals_param(lambda p: p.Urv * 100, 0, '%')}",
        ]
    else:
        lines += [
            f"β<sub>long</sub> = {_vals_param(lambda p: p.beta)}",
            f"LV<sub>long</sub> = {_pl_fmt(params_long.LV, 0)}",
            f"U<sub>φ</sub> = {_vals_param(lambda p: p.U_phi)}",
            f"U<sub>Of</sub>(LV)/LV = {_vals_param(lambda p: p.U_Ofix_LV_rel * 100, 0, '%')}",
        ]
    lines += [
        "",
        "<b>Complementary Indicators</b>",
        f"SI<sub>RMSE</sub> = {_vals_si(lambda a: a.SI_RMSE)}",
        f"SI<sub>B</sub> = {_vals_si(lambda a: a.SI_B)}",
        f"SI<sub>R</sub> = {_vals_si(lambda a: a.SI_R)}",
        f"SI<sub>SD</sub> = {_vals_si(lambda a: a.SI_sigma)}",
        "",
        "<b>Uncertainty definition</b>",
        uncertainty_def.upper(),
    ]

    y_top, dy = 0.96, 0.045
    for i, text in enumerate(lines):
        if not text:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left", font=dict(size=14),
        )
