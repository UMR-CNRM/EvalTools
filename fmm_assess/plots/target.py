"""
Target plot (Tech Spec §9.2; Guidance Document §3.6.2, Fig. 3).

Layout matches the mqor R reference (``plot_mqi_scatter()`` short-term
variant). One dot per station inside a fixed [-2, 2] × [-2, 2] square:

  y = BIAS / D_short                (signed; TI_B)
  x = ±CRMSE / D_short, sign per Eq. 9:
        TI_R ≥ TI_SD →  negative x  ("R-dominates", left)
        TI_SD ≥ TI_R →  positive x  ("σ-dominates", right)

The grey unit disc marks the MQO-fulfilment zone (|TI| ≤ 1).
Quadrant labels at the four cardinal endpoints, right-hand legend
column with MQI numbers, uncertainty parameters, and aggregate
complementary indicators.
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

from fmm_assess.indicators import AggregateResult, PerStationResult
from fmm_assess.uncertainty import UncertaintyParams


# Match the FAIRMODE house-style: a single sky blue, no per-type colouring.
# (Per-station type is more diagnostic in fmm_assess runs than in the mqor
# demo, but the reference layout this plot mirrors uses a single colour.
# Switch to per-station-TYPE colouring by setting _COLOUR_BY_TYPE = True
# below — distinct from per-MEASUREMENT-type colouring, which is
# auto-enabled for mixed-network runs and follows the MQOR convention
# below.)
_COLOUR_BY_TYPE = False

_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}

# MQOR measurement-type palette: blue for fixed, gold for indicative.
# These are read at runtime; reproducing the MQOR figures verbatim is the
# whole point of these constants, so do not retune without checking the
# reference plots in the FAIRMODE Guidance Document supplementary material.
_MQOR_BLUE        = "#4f80c8"   # 'fixed' colour
_MQOR_GOLD        = "#f0a830"   # 'indicative' colour (matches MQOR)
_MTYPE_COLOURS = {
    "fixed":      _MQOR_BLUE,
    "indicative": _MQOR_GOLD,
}


def _is_mixed(params_by_type) -> bool:
    """Whether the run has both 'fixed' and 'indicative' stations present.

    The plot functions accept the per-type params dict that
    pipeline.run_assessment builds (``Results.params_short_by_type`` /
    ``Results.params_long_by_type``). When the dict contains both
    'fixed' and 'indicative' the plot switches to the MQOR mixed-network
    layout (colour-coded dots, twin acceptance corridors on the scatter,
    twin parameter labels on both side panels). When the dict is None,
    empty, or has only one key, the legacy single-type layout is used.
    """
    if not params_by_type:
        return False
    keys = set(params_by_type.keys())
    return "fixed" in keys and "indicative" in keys


def _signed_x(s: PerStationResult) -> float:
    """Return TI_CRMSE with the mqor sign convention.

    Sign is positive when σ-dominates the correlation contribution
    (i.e. |σ_M − σ_O| ≥ √(2·σ_O·σ_M·(1−R))), negative otherwise.
    """
    crmse_n = s.CRMSE / s.D_short
    if (np.isfinite(s.sigma_O) and np.isfinite(s.sigma_M)
            and np.isfinite(s.R) and s.sigma_O > 0 and s.sigma_M > 0
            and s.R < 1.0):
        ratio_num = abs(s.sigma_M - s.sigma_O)
        ratio_den = np.sqrt(2.0 * s.sigma_O * s.sigma_M * (1.0 - s.R))
        if ratio_den > 0:
            return crmse_n if (ratio_num / ratio_den) >= 1.0 else -crmse_n
    return crmse_n


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage.

    For CEN this is the ``Urv`` column (already a fraction).
    For AAQD this is ``U_Ofix_LV_rel`` (the relative uncertainty at LV).
    """
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD — the numerical reference concentration."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def plot_target(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_short_by_type=None,
):
    """Render the target diagram.

    Parameters
    ----------
    per_station : list of PerStationResult
        One entry per station with all paired-stats fields populated.
    agg : AggregateResult
        Run-level p90s and pass flags.
    pollutant, year, uncertainty_def : str / int / str
        Run metadata; rendered in the side panel.
    params_short : UncertaintyParams
        The full short-term uncertainty parameter row. The side panel
        renders α, β, RV, U_Or(RV) (CEN) or β, LV, U_φ, U_Of(LV)/LV
        (AAQD). In a mixed-network run this is the *primary* params
        row (the run-default measurement type); ``params_short_by_type``
        carries the other row(s).
    params_short_by_type : dict[str, UncertaintyParams], optional
        Per-measurement-type short-term params. When both 'fixed' and
        'indicative' keys are present, the plot switches to the MQOR
        mixed-network layout: dots are coloured by station
        measurement_type, a colour-key legend appears at the top, and
        the side panel shows both rows of parameters
        (``β_short = 2.2, 1.1`` etc., fixed first then indicative). For
        runs with only one type present (including all the legacy
        single-type pipelines), pass ``None`` or a single-key dict — the
        layout is identical to the previous release.
    """
    # Defensive guard: if a caller is still on the old signature (which
    # passed ``params_short.beta`` — a float — instead of the full object),
    # raise a clear error rather than fall through to a cryptic
    # AttributeError or TypeError deep inside the side-panel code.
    if not isinstance(params_short, UncertaintyParams):
        raise TypeError(
            "plot_target now expects the full UncertaintyParams object as "
            f"its 6th argument (got {type(params_short).__name__}). "
            "Update the call site to pass params_short instead of "
            "params_short.beta."
        )
    mixed = _is_mixed(params_short_by_type)
    # Wider canvas to make room for the right-hand legend column.
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    # Mixed-network runs get a slightly higher top margin so the
    # top-of-axes colour key has somewhere to live without clipping
    # against the figure border.
    fig.subplots_adjust(left=0.07, right=0.70,
                        top=0.88 if mixed else 0.94,
                        bottom=0.10)

    # ---- Plot region: fixed [-2, 2] square, equal aspect ---------------
    LIM = 2.0
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal", adjustable="box")

    # Subtle white-on-light-grey grid behind the disc.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ---- Unit disc (MQO-fulfilment zone) -------------------------------
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill(np.cos(theta), np.sin(theta),
            color="#ececec", edgecolor="black", linewidth=1.2, zorder=1)

    # ---- Axes (thick black cross at x=0, y=0) --------------------------
    ax.axhline(0, color="black", linewidth=1.1, zorder=2)
    ax.axvline(0, color="black", linewidth=1.1, zorder=2)

    # ---- Quadrant labels at the four cardinal endpoints ---------------
    # Top:    TI_B ≥ 0   Bottom: TI_B ≤ 0
    # Left:   TI_R ≥ TI_SD   Right: TI_SD ≥ TI_R
    label_kwargs = dict(fontsize=10, color="black", zorder=5)
    ax.text(0.05, LIM - 0.10, r"TI$_{\rm B} \geq 0$",
            ha="left",  va="top",    **label_kwargs)
    ax.text(0.05, -LIM + 0.10, r"TI$_{\rm B} \leq 0$",
            ha="left",  va="bottom", **label_kwargs)
    ax.text(-LIM + 0.05, 0.10, r"TI$_{\rm R} \geq$ TI$_{\rm SD}$",
            ha="left",  va="bottom", **label_kwargs)
    ax.text(LIM - 0.05, 0.10, r"TI$_{\rm SD} \geq$ TI$_{\rm R}$",
            ha="right", va="bottom", **label_kwargs)

    # ---- Per-station dots ----------------------------------------------
    # In a mixed run, the colour key is measurement_type (matching MQOR).
    # In a single-type run, the previous behaviour applies: optional
    # colour-by-station-type if _COLOUR_BY_TYPE is on, else a single blue.
    plotted_mtypes: dict = {}     # measurement_type -> handle (for legend)
    plotted_handles: dict = {}    # station_type -> handle (legacy path)
    for s in per_station:
        if not np.isfinite(s.D_short) or s.D_short <= 0:
            continue
        bias_n = s.BIAS / s.D_short
        x = _signed_x(s)
        if not (np.isfinite(bias_n) and np.isfinite(x)):
            continue
        # Clip dots to the [-2, 2] square so they remain visible;
        # off-scale stations are rare but happen with very bad runs.
        x_p = float(np.clip(x, -LIM, LIM))
        y_p = float(np.clip(bias_n, -LIM, LIM))

        if mixed:
            mtype = s.measurement_type or "fixed"
            colour = _MTYPE_COLOURS.get(mtype, _MQOR_BLUE)
            label = None  # legend handled at top, not inside axes
        elif _COLOUR_BY_TYPE:
            colour = _TYPE_COLOURS.get(s.station_type, _MQOR_BLUE)
            label = s.station_type
        else:
            colour = _MQOR_BLUE
            label = None

        h = ax.plot(x_p, y_p, marker="o", linestyle="", markersize=7,
                    markeredgecolor=colour, markerfacecolor=colour,
                    alpha=0.85, zorder=4,
                    label=(label if (label and label not in plotted_handles) else None))[0]
        if label and label not in plotted_handles:
            plotted_handles[label] = h
        if mixed:
            plotted_mtypes.setdefault(s.measurement_type or "fixed", h)

    # ---- Axis labels (no top title; metadata lives in the side panel) --
    ax.set_xlabel(r"TI$_{\rm CRMSE}$", fontsize=12)
    ax.set_ylabel(r"TI$_{\rm BIAS}$",  fontsize=12)
    ax.set_title(f"Target — {pollutant} {year}", fontsize=13,
                 fontweight="bold", pad=12)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---- Top legend for mixed-network runs -----------------------------
    # Match the MQOR layout: small coloured-dot key sitting above the
    # axes, left-aligned. In single-type runs this block is silent so
    # the figure remains bit-identical to the previous release.
    if mixed and plotted_mtypes:
        from matplotlib.lines import Line2D
        # Stable ordering: fixed first, indicative second (MQOR convention).
        order = [m for m in ("fixed", "indicative") if m in plotted_mtypes]
        handles = [Line2D([0], [0], marker="o", linestyle="",
                          markersize=8,
                          markerfacecolor=_MTYPE_COLOURS[m],
                          markeredgecolor=_MTYPE_COLOURS[m]) for m in order]
        fig.legend(handles, order,
                   loc="upper left", bbox_to_anchor=(0.07, 0.97),
                   ncol=len(order), frameon=False, fontsize=10,
                   handletextpad=0.4, columnspacing=1.5)
    elif _COLOUR_BY_TYPE and plotted_handles:
        ax.legend(handles=list(plotted_handles.values()),
                  labels=list(plotted_handles.keys()),
                  loc="lower left", fontsize=9, frameon=False)

    # ---- Right-hand legend column --------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def,
                     params_short, params_short_by_type)

    return fig


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_short_by_type=None,
):
    """Render the right-hand legend column matching the mqor layout.

    In a mixed run (both 'fixed' and 'indicative' rows present) the
    parameter block shows TWIN VALUES, comma-separated, with ``fixed``
    first and ``indicative`` second — e.g. ``β_short = 2.2, 1.1``. This
    mirrors MQOR's by_type display. In a single-type run only the one
    available row is shown, identical to the previous release.
    """
    # All text is placed in figure coordinates so it survives any axes resize.
    # The plot area occupies left=0.07..right=0.70; the panel sits in 0.72..0.99.
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")

    mixed = _is_mixed(params_short_by_type)
    # When mixed, we render twin values in the canonical order
    # (fixed, indicative). Otherwise we collapse to just the primary
    # params_short row.
    if mixed:
        primary_pairs = [
            ("fixed", params_short_by_type["fixed"]),
            ("indicative", params_short_by_type["indicative"]),
        ]
    else:
        primary_pairs = [(params_short.measurement_type or "fixed",
                          params_short)]

    y = 0.92
    line = 0.034

    # ---- MQI block --------------------------------------------------
    # Colour MQI lines green if MQO is met (MQI <= 1) and red otherwise —
    # the pass flag is computed once in indicators.aggregate() and lives
    # on AggregateResult.
    _PASS, _FAIL = "#188a3c", "#c62828"
    def _mqi_kw(value, passed):
        # Neutral colour (no green/red) when the MQI is undefined (NaN).
        if _fmt(value) == "NaN":
            return text_kw
        return {**text_kw, "color": _PASS if passed else _FAIL}
    fig.text(x, y, _mqi_line("short", agg.MQI_short_p90, agg.MQO_short_pass),
             **_mqi_kw(agg.MQI_short_p90, agg.MQO_short_pass)); y -= line
    fig.text(x, y, _mqi_line("long",  agg.MQI_long_p90,  agg.MQO_long_pass),
             **_mqi_kw(agg.MQI_long_p90,  agg.MQO_long_pass));  y -= line
    fig.text(x, y, f"Year = {year}",          **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}", **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block -------------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()

    # Per-type helper: returns the comma-joined value string in MQOR
    # canonical (fixed, indicative) order — or a single value when the
    # run is single-type. Encapsulates the "1.3, 0.87" formatting the
    # MQOR reference uses verbatim.
    def _vals(extract, decimals=2, suffix=""):
        parts = [_fmt(extract(p), decimals) + suffix for _m, p in primary_pairs]
        return ", ".join(parts)

    if udef == "cen":
        # α, β, RV, U_Or(RV)
        # α is the same across measurement types in the bundled CSV
        # (CEN parameterisation), so it's shown once even in mixed runs.
        # The other three rows show twin values when mixed.
        fig.text(x, y, fr"α$_{{\rm short}}$ = {_fmt(params_short.alpha, 2)}",  **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_vals(lambda p: p.beta, 2)}",   **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm short}}$ = {_vals(_reference_value, 0)}",  **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm short}}$) = {_vals(_u_of_rv_pct, 0, '%')}", **text_kw); y -= line
    else:
        # AAQD: β, LV, U_φ, U_Of(LV)/LV
        # LV is the same across measurement types in the bundled AAQD
        # CSV (it's the legal limit value, not a DQO setting), so it
        # appears once. β, U_φ and U_Of(LV)/LV vary and are shown as
        # twin values.
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_vals(lambda p: p.beta, 2)}",     **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm short}}$ = {_fmt(_reference_value(params_short), 0)}", **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_vals(lambda p: p.U_phi, 2)}",                **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_vals(_u_of_rv_pct, 0, '%')}", **text_kw); y -= line
    y -= line * 0.4

    # ---- Complementary indicators block ----------------------------
    fig.text(x, y, "Complementary",   **head_kw); y -= line
    fig.text(x, y, "Indicators",      **head_kw); y -= line * 1.05
    fig.text(x, y, fr"TI$_{{\rm B}}$ = {_fmt(agg.TI_B_p90)}",     **text_kw); y -= line
    fig.text(x, y, fr"TI$_{{\rm R}}$ = {_fmt(agg.TI_R_p90)}",     **text_kw); y -= line
    fig.text(x, y, fr"TI$_{{\rm SD}}$ = {_fmt(agg.TI_sigma_p90)}", **text_kw); y -= line * 1.4

    # ---- Footer ----------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


def _mqi_line(label: str, value: float, passed: bool) -> str:
    txt = _fmt(value)
    base = fr"MQI$_{{\rm {label},90th}}$ = {txt}"
    # No Pass/Fail verdict when the MQI is undefined — e.g. a short-only
    # pollutant (CO) has no long-term MQI, a long-only pollutant (benzene,
    # metals) has no short-term MQI.
    if txt == "NaN":
        return base
    flag = "Pass" if passed else "Fail"
    return fr"{base} ({flag})"


def _fmt(v, decimals: int = 2) -> str:
    """Pretty-format a numeric scalar; return 'NaN' if not finite.

    Coerces via ``float()`` first, which means:
      * a real float / int → formatted to the requested decimals;
      * NaN / inf → the literal string 'NaN';
      * anything non-numeric → a clear ``TypeError`` from ``float()``
        (rather than the cryptic "unsupported format string passed
        to <class>.__format__" that bare ``f"{x:g}"`` would raise).
    """
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        # Drop the trailing '.0' for clean integer-looking values like 'LV = 45'.
        return f"{fv:g}" if fv != int(fv) else f"{int(fv)}"
    return f"{fv:.{decimals}f}"

# ===========================================================================
# Plotly counterpart of the matplotlib functions above.
# ===========================================================================

# Style constants (formerly fmm_assess.plots.plotly._style).
_PL_MQOR_BLUE      = "#4f80c8"
_PL_MQOR_GOLD      = "#f0a830"   # matches the matplotlib _MQOR_GOLD
_PL_MQOR_BAND_FILL = "rgba(221, 230, 245, 0.55)"
_PL_MQOR_BAND_EDGE = "#4f80c8"
_PL_MQOR_BAND_FILL_IND = "rgba(240, 168, 48, 0.20)"   # indicative corridor (scatter)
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
_PL_MTYPE_COLOURS = {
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


def plot_target_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_short_by_type=None,
):
    """Short-term Target diagram: TI_CRMSE on x, TI_BIAS on y, |MQI|=1 disc.

    See ``plot_target`` for the ``params_short_by_type`` semantics — in
    short, when a mixed-network run passes the per-type dict the plot
    splits dots into one trace per measurement type (colour-coded), and
    the side panel emits twin parameter values.
    """
    if go is None:
        raise RuntimeError("plotly is not installed")
    mixed = _is_mixed(params_short_by_type)
    fig = go.Figure()

    # Unit MQO-fulfilment disc.
    theta = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode="lines", line=dict(color=_PL_DISC_EDGE, width=1.5),
        fill="toself", fillcolor=_PL_DISC_FILL,
        hoverinfo="skip", showlegend=False,
    ))

    # Per-station target points: TI_CRMSE_x (signed) on x, TI_B on y.
    # Group by measurement_type so we can emit one trace per type
    # (gives plotly its own legend entry per type when mixed, and a
    # native click-to-toggle behaviour at no extra cost).
    # Use the same `_signed_x` helper as the matplotlib version above,
    # so the sign convention (|σ_M − σ_O| vs √(2·σ_O·σ_M·(1−R))) is
    # identical and the two backends produce points at identical positions.
    groups: dict = {}   # mtype -> dict of arrays
    for s in per_station:
        if not (np.isfinite(s.MQI_short) and np.isfinite(s.TI_B)
                and np.isfinite(s.D_short) and s.D_short > 0):
            continue
        mtype = (s.measurement_type or "fixed") if mixed else "_pooled"
        g = groups.setdefault(mtype, {"x": [], "y": [], "codes": [], "mqis": []})
        g["x"].append(_signed_x(s))
        g["y"].append(float(s.TI_B))
        g["codes"].append(s.station)
        g["mqis"].append(float(s.MQI_short))

    # Stable ordering: fixed first, indicative second; pooled trace
    # falls through to the single-type branch and uses MQOR blue.
    if mixed:
        order = [m for m in ("fixed", "indicative") if m in groups]
    else:
        order = list(groups.keys())

    for mtype in order:
        g = groups[mtype]
        colour = (_PL_MTYPE_COLOURS.get(mtype, _PL_MQOR_BLUE)
                  if mixed else _PL_MQOR_BLUE)
        legend_name = mtype if mixed else None
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["y"], mode="markers",
            name=legend_name,
            marker=dict(color=colour, size=9,
                        line=dict(color=colour, width=0)),
            customdata=np.array([g["codes"], g["mqis"]], dtype=object).T,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "TI_CRMSE: %{x:.3f}<br>"
                "TI_B: %{y:.3f}<br>"
                "MQI_short: %{customdata[1]:.3f}<extra></extra>"
            ),
            showlegend=bool(mixed),
        ))

    # Quadrant labels — placed on the axes near the outer frame, matching
    # the matplotlib reference. Top/bottom labels sit centred on the y-axis
    # near y=±1.85. The two side labels ("TI_R ≥ TI_SD" and "TI_SD ≥ TI_R")
    # are nudged slightly upwards (y=+0.15) so they read as being inside
    # the upper half-plane — as in the PNG — and pulled in from x=±1.80
    # (rather than ±1.85) so there's a small breathing-space margin from
    # the outer frame.
    for x, y, txt, align in [
        ( 0.00,  1.85, "TI<sub>B</sub> ≥ 0",                  "center"),
        ( 0.00, -1.85, "TI<sub>B</sub> ≤ 0",                  "center"),
        ( 1.80,  0.15, "TI<sub>SD</sub> ≥ TI<sub>R</sub>",    "right"),
        (-1.80,  0.15, "TI<sub>R</sub> ≥ TI<sub>SD</sub>",    "left"),
    ]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False,
                           font=dict(size=14), xanchor=align)

    # Axes — match the matplotlib reference: ticks at integer steps, black
    # rectangular frame around the plot area, axis-cross lines at x=0/y=0,
    # no inner gridlines.
    fig.update_xaxes(range=[-2, 2], zeroline=True, zerolinecolor="black",
                     zerolinewidth=1.0,
                     showgrid=False,
                     tick0=-2, dtick=1,
                     showline=True, linecolor="black", linewidth=1.0,
                     mirror=True,
                     title="TI<sub>CRMSE</sub>", title_standoff=10,
                     scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-2, 2], zeroline=True, zerolinecolor="black",
                     zerolinewidth=1.0,
                     showgrid=False,
                     tick0=-2, dtick=1,
                     showline=True, linecolor="black", linewidth=1.0,
                     mirror=True,
                     title="TI<sub>BIAS</sub>", title_standoff=10)

    # Right-hand side-panel content as figure annotations.
    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                       params_short, params_short_by_type)

    # When the plot is mixed we want the per-type legend visible at the
    # top-left; in single-type mode we keep the original "no legend"
    # behaviour so the figure remains bit-identical to the previous
    # release.
    layout_kw = dict(_PL_LAYOUT_DEFAULTS)
    if mixed:
        layout_kw["showlegend"] = True
        layout_kw["legend"] = dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="left", x=0.0,
        )
    fig.update_layout(
        title=dict(text=f"Target — {pollutant} {year}",
                   x=0.5, xref="paper", xanchor="center",
                   font=dict(size=18, color="#1f1f1f")),
        width=1000, height=720,
        **layout_kw,
    )
    return fig


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def, params_short,
                       params_short_by_type=None):
    """Right-hand legend annotations, mirroring the matplotlib side panel.

    Honours the same mixed-network display convention as the matplotlib
    counterpart: parameter rows show twin values
    (``β<sub>short</sub> = 2.2, 1.1``) when both 'fixed' and
    'indicative' rows are present in ``params_short_by_type``.
    """
    mixed = _is_mixed(params_short_by_type)
    if mixed:
        primary_pairs = [
            ("fixed", params_short_by_type["fixed"]),
            ("indicative", params_short_by_type["indicative"]),
        ]
    else:
        primary_pairs = [(params_short.measurement_type or "fixed",
                          params_short)]

    def _vals(extract, dp=2, suffix=""):
        return ", ".join(_pl_fmt(extract(p), dp) + suffix
                         for _m, p in primary_pairs)

    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)

    def _mqi_pl(term_label: str, value, passed: bool) -> tuple:
        txt = _pl_fmt(value)
        # No Pass/Fail verdict and neutral colour when the MQI is undefined
        # (short-only pollutant has no long MQI, and vice-versa).
        if txt == "NaN":
            return (f"MQI<sub>{term_label}, 90th</sub> = {txt}", "#000")
        colour = _PL_PASS_GREEN if passed else _PL_FAIL_RED
        return (f"<span style='color:{colour}'>"
                f"MQI<sub>{term_label}, 90th</sub> = {txt} "
                f"({'Pass' if passed else 'Fail'})</span>", "#000")

    lines: list[tuple[str, str]] = [
        _mqi_pl("short", agg.MQI_short_p90, short_pass),
        _mqi_pl("long",  agg.MQI_long_p90,  long_pass),
        (f"Year = {year}", "#000"),
        (f"Pollutant = {pollutant}", "#000"),
        ("", "#000"),
        ("<b>Uncertainty Parameters</b>", "#000"),
    ]
    udef = uncertainty_def.lower()
    if udef == "cen":
        # α stays single (shared across types in the bundled CSV).
        lines += [
            (f"α<sub>short</sub> = {_pl_fmt(params_short.alpha)}", "#000"),
            (f"β<sub>short</sub> = {_vals(lambda p: p.beta)}",  "#000"),
            (f"RV<sub>short</sub> = {_vals(lambda p: p.RV, 0)}",             "#000"),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_vals(lambda p: p.Urv * 100, 0, '%')}", "#000"),
        ]
    else:
        # AAQD: β, U_φ, U_Of(LV)/LV vary; LV is the same legal limit.
        lines += [
            (f"β<sub>short</sub> = {_vals(lambda p: p.beta)}",  "#000"),
            (f"LV<sub>short</sub> = {_pl_fmt(params_short.LV, 0)}",             "#000"),
            (f"U<sub>φ</sub> = {_vals(lambda p: p.U_phi)}",     "#000"),
            (f"U<sub>Of</sub>(LV)/LV = {_vals(lambda p: p.U_Ofix_LV_rel * 100, 0, '%')}",        "#000"),
        ]
    lines += [
        ("", "#000"),
        ("<b>Complementary Indicators</b>", "#000"),
        (f"TI<sub>B</sub> = {_pl_fmt(agg.TI_B_p90)}",     "#000"),
        (f"TI<sub>R</sub> = {_pl_fmt(agg.TI_R_p90)}",     "#000"),
        (f"TI<sub>SD</sub> = {_pl_fmt(agg.TI_sigma_p90)}", "#000"),
        ("", "#000"),
        ("<b>Uncertainty definition</b>", "#000"),
        (uncertainty_def.upper(), "#000"),
    ]

    # Paint as right-anchored annotations stacked vertically.
    y_top = 0.96
    dy = 0.045
    for i, (text, _c) in enumerate(lines):
        if not text:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left", font=dict(size=14),
        )
