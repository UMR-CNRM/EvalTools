"""
Scatter Dynamic-Evaluation (Tech Spec §9.6; DTL Manual §SDE PLOT).

Per-station scatter of model Δ vs. observed Δ for three temporal contrasts:

  - Winter − Summer
  - WeekDays − WeekEnd
  - Day − Night (only when the short-term aggregation is hourly)

Each panel shows one dot per station, a dashed 1:1 line through the
origin, and the Pearson R across stations annotated in the corner.
The right-hand legend column holds the cross-station R values, run
metadata, and the station-type legend — matching the side-panel
layout of target.py / scatter.py / radar.py.

In a *mixed-network* run (both 'fixed' and 'indicative' stations
present in ``per_station``), the panels are split into two rows:

  - top row:    indicative stations (triangle markers)
  - bottom row: fixed stations      (circle markers)

Each row is rendered independently with its own per-row Pearson R
annotation (and equal-aspect 1:1 line). The side panel reports R
three ways per contrast — ``fix`` / ``ind`` / ``all`` — and shows
a small shape-key legend distinguishing the two marker styles.

In a single-type run the layout falls back to one row, preserving
the legacy output. Pure-fixed runs remain bit-identical.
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

from fmm_assess.indicators import PerStationResult


_TYPE_COLOURS = {
    "background": "#1f77b4",
    "traffic":    "#d62728",
    "industrial": "#ff7f0e",
}

# Marker style per measurement type. Circle is the legacy default for
# fixed runs; triangle distinguishes indicative stations in mixed mode
# and is also used in pure-indicative runs for consistency.
_MTYPE_MARKERS = {
    "fixed":      "o",
    "indicative": "^",
}
# Plotly equivalents.
_PL_MTYPE_MARKERS = {
    "fixed":      "circle",
    "indicative": "triangle-up",
}


def _is_mixed(per_station) -> bool:
    """True iff both 'fixed' and 'indicative' stations are present."""
    mtypes = {(s.measurement_type or "fixed") for s in per_station}
    return "fixed" in mtypes and "indicative" in mtypes


def _scatter_panel(ax, label: str, obs_vals, mod_vals, types,
                   marker: str = "o",
                   axis_bounds=None) -> float:
    """Draw one Δ_obs vs Δ_mod panel; return Pearson R (NaN if undefined).

    ``axis_bounds`` may be passed as ``(lo, hi)`` to force a shared axis
    range across panels (used in mixed mode so the top and bottom row
    for the same contrast share a 1:1 reference). If ``None`` the
    bounds are computed from the data in this panel.
    """
    obs = np.asarray(obs_vals, dtype=float)
    mod = np.asarray(mod_vals, dtype=float)
    finite = ~(np.isnan(obs) | np.isnan(mod))
    if finite.sum() < 1:
        ax.text(0.5, 0.5, f"no data\n({label})", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#888888")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=10)
        return float("nan")
    obs_f = obs[finite]
    mod_f = mod[finite]
    types_f = [t for t, ok in zip(types, finite) if ok]

    # Symmetric square plot region with a small pad.
    if axis_bounds is None:
        lo = float(min(obs_f.min(), mod_f.min()))
        hi = float(max(obs_f.max(), mod_f.max()))
        pad = 0.10 * max(abs(lo), abs(hi), 1.0)
        lo -= pad
        hi += pad
    else:
        lo, hi = axis_bounds

    # Background style consistent with target/scatter/radar.
    ax.set_facecolor("white")
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Origin cross + 1:1 line.
    ax.axhline(0, color="black", linewidth=0.6, zorder=1)
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8,
            linestyle="--", zorder=2)

    # Per-station dots, colour-coded by station type, shape from `marker`.
    for o, m, t in zip(obs_f, mod_f, types_f):
        colour = _TYPE_COLOURS.get(t, "#4f80c8")
        ax.plot(o, m, marker=marker, linestyle="", markersize=6,
                markeredgecolor="black", markerfacecolor=colour,
                markeredgewidth=0.6, alpha=0.9, zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(label, fontsize=10)
    ax.tick_params(axis="both", labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if finite.sum() >= 2 and obs_f.std() > 0 and mod_f.std() > 0:
        R = float(np.corrcoef(mod_f, obs_f)[0, 1])
        ax.text(0.03, 0.97, f"R = {R:.3f}", transform=ax.transAxes,
                fontsize=8, va="top", family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                          boxstyle="round,pad=0.2"))
        return R
    return float("nan")


def _shared_bounds(*value_lists) -> tuple[float, float]:
    """Symmetric square bounds covering every finite value in the args."""
    all_vals: list[float] = []
    for vs in value_lists:
        for v in vs:
            if v is not None and np.isfinite(v):
                all_vals.append(float(v))
    if not all_vals:
        return -1.0, 1.0
    lo = min(all_vals)
    hi = max(all_vals)
    pad = 0.10 * max(abs(lo), abs(hi), 1.0)
    return lo - pad, hi + pad


def plot_scatter_dyneval(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Render the dynamic-evaluation scatter panels.

    If both 'fixed' and 'indicative' stations are present the panels are
    arranged in two rows (top = indicative, bottom = fixed) with shape-
    coded markers. Otherwise the legacy 1-row layout is used.
    """
    types = [s.station_type for s in per_station]
    mtypes = [(s.measurement_type or "fixed") for s in per_station]
    mixed = _is_mixed(per_station)

    # Pick the panel set based on aggregation. When the short-term
    # aggregation is daily, Day–Night isn't meaningful — drop the third
    # panel entirely rather than render an empty axis.
    panels: list[tuple[str, list[float], list[float]]] = [
        ("Winter − Summer",
         [s.dWS_obs for s in per_station],
         [s.dWS_mod for s in per_station]),
        ("WeekDays − WeekEnd",
         [s.dWkWe_obs for s in per_station],
         [s.dWkWe_mod for s in per_station]),
    ]
    if is_short_hourly:
        panels.append((
            "Day − Night",
            [s.dDN_obs for s in per_station],
            [s.dDN_mod for s in per_station],
        ))
    n_panels = len(panels)

    if mixed:
        return _plot_mixed(panels, types, mtypes, pollutant, year,
                           per_station, is_short_hourly, n_panels)
    return _plot_single(panels, types, mtypes, pollutant, year,
                        per_station, is_short_hourly, n_panels)


def _plot_single(panels, types, mtypes, pollutant, year, per_station,
                 is_short_hourly, n_panels):
    """Single-row layout (legacy / single-type runs)."""
    # In a pure-indicative run we want triangles for consistency with the
    # mixed-mode convention; pure-fixed (and the default) stays circle so
    # legacy output is bit-identical.
    only_mtype = set(mtypes).pop() if len(set(mtypes)) == 1 else "fixed"
    marker = _MTYPE_MARKERS.get(only_mtype, "o")

    fig_w = 4.4 * n_panels + 3.2
    fig_h = 5.0
    fig = plt.figure(figsize=(fig_w, fig_h))

    panel_frac = (fig_w - 3.2) / fig_w
    gs = fig.add_gridspec(
        1, n_panels + 1,
        width_ratios=[panel_frac / n_panels] * n_panels + [3.2 / fig_w],
        left=0.06, right=0.99, top=0.88, bottom=0.13,
        wspace=0.30,
    )

    R_values: dict[str, float] = {}
    for i, (label, obs_vals, mod_vals) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        R = _scatter_panel(ax, label, obs_vals, mod_vals, types,
                           marker=marker)
        R_values[label] = R
        ax.set_xlabel("Δ obs", fontsize=10)
        if i == 0:
            ax.set_ylabel("Δ model", fontsize=10)

    side = fig.add_subplot(gs[0, -1])
    side.axis("off")
    _draw_side_panel(side, R_values, pollutant, year, per_station,
                     is_short_hourly)

    fig.suptitle(f"Scatter Dynamic Evaluation — {pollutant} {year}",
                 fontsize=12, y=0.97)
    return fig


def _plot_mixed(panels, types, mtypes, pollutant, year, per_station,
                is_short_hourly, n_panels):
    """Two-row layout for mixed fixed+indicative runs.

    Top row = indicative (triangle), bottom row = fixed (circle).
    """
    # Slightly taller canvas to accommodate the second row, plus a hair
    # more width to keep equal-aspect panels readable.
    fig_w = 4.4 * n_panels + 3.4
    fig_h = 8.4
    fig = plt.figure(figsize=(fig_w, fig_h))

    panel_frac = (fig_w - 3.4) / fig_w
    gs = fig.add_gridspec(
        2, n_panels + 1,
        width_ratios=[panel_frac / n_panels] * n_panels + [3.4 / fig_w],
        height_ratios=[1.0, 1.0],
        left=0.06, right=0.99, top=0.92, bottom=0.07,
        wspace=0.30, hspace=0.30,
    )

    # Boolean masks once.
    mask_ind = np.array([m == "indicative" for m in mtypes])
    mask_fix = np.array([m == "fixed"      for m in mtypes])

    # Per-contrast R values: {label: {"fixed": R, "indicative": R, "all": R}}
    R_values: dict[str, dict[str, float]] = {}

    for i, (label, obs_vals, mod_vals) in enumerate(panels):
        obs_arr = np.asarray(obs_vals, dtype=float)
        mod_arr = np.asarray(mod_vals, dtype=float)
        # Shared bounds so the top and bottom panel for the same contrast
        # share the 1:1 reference line.
        lo_hi = _shared_bounds(obs_arr, mod_arr)

        # Top row: indicative.
        ax_top = fig.add_subplot(gs[0, i])
        obs_ind = obs_arr[mask_ind].tolist()
        mod_ind = mod_arr[mask_ind].tolist()
        types_ind = [t for t, ok in zip(types, mask_ind) if ok]
        R_ind = _scatter_panel(ax_top, label, obs_ind, mod_ind, types_ind,
                               marker=_MTYPE_MARKERS["indicative"],
                               axis_bounds=lo_hi)
        if i == 0:
            ax_top.set_ylabel("Δ model\n(indicative)", fontsize=10)

        # Bottom row: fixed.
        ax_bot = fig.add_subplot(gs[1, i])
        obs_fix = obs_arr[mask_fix].tolist()
        mod_fix = mod_arr[mask_fix].tolist()
        types_fix = [t for t, ok in zip(types, mask_fix) if ok]
        R_fix = _scatter_panel(ax_bot, label, obs_fix, mod_fix, types_fix,
                               marker=_MTYPE_MARKERS["fixed"],
                               axis_bounds=lo_hi)
        ax_bot.set_xlabel("Δ obs", fontsize=10)
        if i == 0:
            ax_bot.set_ylabel("Δ model\n(fixed)", fontsize=10)

        # Pooled R across all stations for the side-panel summary.
        finite_all = ~(np.isnan(obs_arr) | np.isnan(mod_arr))
        if finite_all.sum() >= 2:
            o_all = obs_arr[finite_all]
            m_all = mod_arr[finite_all]
            if o_all.std() > 0 and m_all.std() > 0:
                R_all = float(np.corrcoef(m_all, o_all)[0, 1])
            else:
                R_all = float("nan")
        else:
            R_all = float("nan")

        R_values[label] = {"fixed": R_fix, "indicative": R_ind, "all": R_all}

    # Side panel spans both rows.
    side = fig.add_subplot(gs[:, -1])
    side.axis("off")
    _draw_side_panel_mixed(side, R_values, pollutant, year, per_station,
                           is_short_hourly)

    fig.suptitle(f"Scatter Dynamic Evaluation — {pollutant} {year}",
                 fontsize=12, y=0.975)
    return fig


def _draw_side_panel(ax, R_values, pollutant, year, per_station,
                     is_short_hourly):
    """Side column for single-row (legacy) layout."""
    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left",
                   fontweight="bold")
    text_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left")
    mono_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left",
                   family="monospace")

    y = 0.98
    line = 0.045

    ax.text(0.0, y, "Pearson R", **head_kw);  y -= line
    ax.text(0.0, y, "across stations:", **head_kw); y -= line * 1.1
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_values:
            val = R_values[label]
            txt = f"{val:.3f}" if np.isfinite(val) else "  NaN"
            ax.text(0.0, y, f"  {label[:12]:<13}{txt}", **mono_kw)
            y -= line
    if not is_short_hourly:
        ax.text(0.0, y, "  Day–Night     n/a", **mono_kw); y -= line
    y -= line * 0.4

    ax.text(0.0, y, "Run", **head_kw); y -= line * 1.1
    ax.text(0.0, y, f"Pollutant = {pollutant}", **text_kw); y -= line
    ax.text(0.0, y, f"Year = {year}",            **text_kw); y -= line
    ax.text(0.0, y, f"N stations = {len(per_station)}", **text_kw); y -= line * 1.4

    # Station-type legend (only types actually present).
    classes = []
    for cls in _TYPE_COLOURS.keys():
        if any(s.station_type == cls for s in per_station):
            classes.append(cls)
    if classes:
        ax.text(0.0, y, "Station types", **head_kw); y -= line * 1.1
        for cls in classes:
            colour = _TYPE_COLOURS[cls]
            ax.plot([0.04], [y - line * 0.32], marker="o", linestyle="",
                    markersize=8, markeredgecolor="black",
                    markerfacecolor=colour, markeredgewidth=0.6,
                    transform=ax.transAxes, clip_on=False)
            ax.text(0.13, y, cls, **text_kw)
            y -= line


def _draw_side_panel_mixed(ax, R_values, pollutant, year, per_station,
                           is_short_hourly):
    """Side column for two-row mixed-network layout.

    Reports R three ways per contrast (fixed / indicative / all) and
    adds a marker-shape legend distinguishing the two measurement
    types in addition to the station-type colour legend.
    """
    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left",
                   fontweight="bold")
    text_kw = dict(transform=ax.transAxes, fontsize=9, va="top", ha="left")
    mono_kw = dict(transform=ax.transAxes, fontsize=8.5, va="top", ha="left",
                   family="monospace")

    y = 0.985
    # The mixed layout is taller (fig_h=8.4 vs 5.0) so y-coordinates in
    # axes space map to roughly half the on-paper line spacing — halve
    # the step to keep visual line height consistent.
    line = 0.024

    ax.text(0.0, y, "Pearson R", **head_kw); y -= line
    ax.text(0.0, y, "across stations:", **head_kw); y -= line * 1.1
    # Compact triple-R block per contrast.
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_values:
            ax.text(0.0, y, f"  {label}", **mono_kw); y -= line
            for key, tag in (("fixed", "fix"),
                             ("indicative", "ind"),
                             ("all", "all")):
                v = R_values[label][key]
                txt = f"{v:.3f}" if np.isfinite(v) else "  NaN"
                ax.text(0.0, y, f"    {tag:<4}{txt}", **mono_kw); y -= line
            y -= line * 0.2
    if not is_short_hourly:
        ax.text(0.0, y, "  Day–Night n/a", **mono_kw); y -= line
    y -= line * 0.4

    ax.text(0.0, y, "Run", **head_kw); y -= line * 1.1
    ax.text(0.0, y, f"Pollutant = {pollutant}", **text_kw); y -= line
    ax.text(0.0, y, f"Year = {year}",            **text_kw); y -= line
    n_fix = sum(1 for s in per_station
                if (s.measurement_type or "fixed") == "fixed")
    n_ind = sum(1 for s in per_station
                if (s.measurement_type or "fixed") == "indicative")
    ax.text(0.0, y, f"N stations = {len(per_station)}", **text_kw); y -= line
    ax.text(0.0, y, f"  fixed      = {n_fix}", **text_kw); y -= line
    ax.text(0.0, y, f"  indicative = {n_ind}", **text_kw); y -= line * 1.4

    # Shape legend (measurement type).
    ax.text(0.0, y, "Measurement type", **head_kw); y -= line * 1.1
    for mtype, mk in (("indicative", _MTYPE_MARKERS["indicative"]),
                      ("fixed",      _MTYPE_MARKERS["fixed"])):
        ax.plot([0.04], [y - line * 0.32], marker=mk, linestyle="",
                markersize=8, markeredgecolor="black",
                markerfacecolor="#bbbbbb", markeredgewidth=0.6,
                transform=ax.transAxes, clip_on=False)
        ax.text(0.13, y, mtype, **text_kw)
        y -= line
    y -= line * 0.4

    # Station-type colour legend (only types actually present).
    classes = []
    for cls in _TYPE_COLOURS.keys():
        if any(s.station_type == cls for s in per_station):
            classes.append(cls)
    if classes:
        ax.text(0.0, y, "Station types", **head_kw); y -= line * 1.1
        for cls in classes:
            colour = _TYPE_COLOURS[cls]
            ax.plot([0.04], [y - line * 0.32], marker="o", linestyle="",
                    markersize=8, markeredgecolor="black",
                    markerfacecolor=colour, markeredgewidth=0.6,
                    transform=ax.transAxes, clip_on=False)
            ax.text(0.13, y, cls, **text_kw)
            y -= line


# ===========================================================================
# Plotly counterpart of the matplotlib functions above.
# ===========================================================================

# Style constants (formerly fmm_assess.plots.plotly._style).
_PL_MQOR_BLUE      = "#4f80c8"
_PL_MQOR_BAND_FILL = "rgba(221, 230, 245, 0.55)"
_PL_MQOR_BAND_EDGE = "#4f80c8"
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
_PL_LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Arial, Helvetica, sans-serif", size=12),
    margin=dict(l=60, r=240, t=70, b=60),
    showlegend=False,
)


def _pl_panel_data(per_station, attr_obs, attr_mod, mtype_filter=None):
    obs_all = np.array([getattr(s, attr_obs) for s in per_station], dtype=float)
    mod_all = np.array([getattr(s, attr_mod) for s in per_station], dtype=float)
    types_all = [s.station_type for s in per_station]
    codes_all = [s.station for s in per_station]
    mtypes_all = [(s.measurement_type or "fixed") for s in per_station]
    if mtype_filter is not None:
        mask = np.array([m == mtype_filter for m in mtypes_all])
        obs_all = obs_all[mask]
        mod_all = mod_all[mask]
        types_all = [t for t, ok in zip(types_all, mask) if ok]
        codes_all = [c for c, ok in zip(codes_all, mask) if ok]
    finite = ~(np.isnan(obs_all) | np.isnan(mod_all))
    return (obs_all[finite], mod_all[finite],
            np.array(types_all)[finite], np.array(codes_all)[finite])


def _pl_pearson(o, m):
    if o.size >= 2 and np.std(o) > 0 and np.std(m) > 0:
        return float(np.corrcoef(m, o)[0, 1])
    return float("nan")


def plot_scatter_dyneval_plotly(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
    is_short_hourly: bool,
):
    """Up to three panels (W-S, Wk-We, D-N) with one dot per station.

    Mixed runs get a 2-row grid (top=indicative, bottom=fixed) with
    type-shaped markers; otherwise a single row, as before.
    """
    if go is None:
        raise RuntimeError("plotly is not installed")
    mixed = _is_mixed(per_station)
    if mixed:
        return _plot_plotly_mixed(per_station, pollutant, year, is_short_hourly)
    return _plot_plotly_single(per_station, pollutant, year, is_short_hourly)


def _plot_plotly_single(per_station, pollutant, year, is_short_hourly):
    """Single-row plotly layout (legacy / single-type)."""
    panels = [
        ("Winter − Summer",     "dWS_obs",   "dWS_mod"),
        ("WeekDays − WeekEnd",  "dWkWe_obs", "dWkWe_mod"),
    ]
    if is_short_hourly:
        panels.append(("Day − Night", "dDN_obs", "dDN_mod"))
    n = len(panels)

    # Pure-indicative → triangle; otherwise circle (legacy default).
    mtypes = {(s.measurement_type or "fixed") for s in per_station}
    only_mtype = mtypes.pop() if len(mtypes) == 1 else "fixed"
    pl_marker = _PL_MTYPE_MARKERS.get(only_mtype, "circle")

    fig = make_subplots(rows=1, cols=n,
                        subplot_titles=[p[0] for p in panels],
                        horizontal_spacing=0.10)

    R_by_label: dict[str, float] = {}

    for col, (label, attr_o, attr_m) in enumerate(panels, start=1):
        o, m, types, codes = _pl_panel_data(per_station, attr_o, attr_m)
        if o.size == 0:
            panel_centre = 0.06 + (col - 0.5) * (0.78 / n)
            fig.add_annotation(text=f"no data ({label})",
                               xref="paper", yref="paper",
                               x=panel_centre, y=0.5,
                               showarrow=False, xanchor="center",
                               font=dict(color="#888888", size=10))
            continue
        lo = min(float(o.min()), float(m.min()))
        hi = max(float(o.max()), float(m.max()))
        pad = 0.10 * max(abs(lo), abs(hi), 1.0)
        lo -= pad; hi += pad

        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines",
            line=dict(color="grey", width=0.8, dash="dash"),
            hoverinfo="skip", showlegend=False,
        ), row=1, col=col)
        fig.add_shape(type="line", x0=lo, x1=hi, y0=0, y1=0,
                      line=dict(color="black", width=0.6),
                      row=1, col=col)
        fig.add_shape(type="line", x0=0, x1=0, y0=lo, y1=hi,
                      line=dict(color="black", width=0.6),
                      row=1, col=col)
        for t, colour in _PL_TYPE_COLOURS.items():
            mask = types == t
            if not mask.any():
                continue
            fig.add_trace(go.Scatter(
                x=o[mask], y=m[mask], mode="markers",
                marker=dict(color=colour, size=8, symbol=pl_marker,
                            line=dict(color="black", width=0.6)),
                name=t, showlegend=(col == 1),
                legendgroup=t,
                customdata=codes[mask],
                hovertemplate=(
                    f"<b>%{{customdata}}</b><br>"
                    f"{label}<br>"
                    "Δ obs: %{x:.3f}<br>Δ model: %{y:.3f}<extra></extra>"
                ),
            ), row=1, col=col)

        R = _pl_pearson(o, m)
        R_by_label[label] = R
        if np.isfinite(R):
            panel_left = 0.06 + (col - 1) * (0.78 / n)
            fig.add_annotation(
                text=f"<b>R = {R:.3f}</b>",
                xref="paper", yref="paper",
                x=panel_left + 0.01, y=0.93,
                showarrow=False,
                xanchor="left", yanchor="top",
                font=dict(family="monospace", size=10),
                bgcolor="white", bordercolor="rgba(0,0,0,0)",
            )
        fig.update_xaxes(range=[lo, hi], title="Δ obs",
                         row=1, col=col, scaleanchor=f"y{col}", scaleratio=1,
                         showgrid=True, gridcolor="#eee")
        fig.update_yaxes(range=[lo, hi], title="Δ model" if col == 1 else "",
                         row=1, col=col, showgrid=True, gridcolor="#eee")

    fig.update_layout(
        title=f"Scatter Dynamic Evaluation — {pollutant} {year}",
        width=380 * n + 260, height=560,
        margin=dict(l=80, r=260, t=80, b=70),
        template="plotly_white",
        legend=dict(x=1.02, y=0.10, xanchor="left", yanchor="bottom"),
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )

    lines = ["<b>Pearson R</b>", "<b>across stations:</b>"]
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_by_label:
            v = R_by_label[label]
            txt = f"{v:.3f}" if np.isfinite(v) else "  NaN"
            short = label[:13]
            lines.append(f"<span style='font-family:monospace'>"
                         f"{short:<14}{txt}</span>")
    if not is_short_hourly:
        lines.append("<span style='font-family:monospace'>"
                     "Day–Night     n/a</span>")
    lines += ["", "<b>Run</b>", f"Pollutant = {pollutant}",
              f"Year = {year}", f"N stations = {len(per_station)}"]

    y_top, dy = 0.96, 0.045
    for i, txt in enumerate(lines):
        if not txt:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=txt, showarrow=False, align="left",
            font=dict(size=11),
        )

    return fig


def _plot_plotly_mixed(per_station, pollutant, year, is_short_hourly):
    """Two-row plotly layout: top=indicative, bottom=fixed."""
    panels = [
        ("Winter − Summer",     "dWS_obs",   "dWS_mod"),
        ("WeekDays − WeekEnd",  "dWkWe_obs", "dWkWe_mod"),
    ]
    if is_short_hourly:
        panels.append(("Day − Night", "dDN_obs", "dDN_mod"))
    n = len(panels)

    # Row titles only on the first column; per-row labels added below.
    fig = make_subplots(
        rows=2, cols=n,
        subplot_titles=[p[0] for p in panels] + [""] * n,
        horizontal_spacing=0.10, vertical_spacing=0.14,
    )

    R_by_label: dict[str, dict[str, float]] = {}

    for col, (label, attr_o, attr_m) in enumerate(panels, start=1):
        # Compute shared bounds across all stations for this contrast.
        o_all, m_all, _, _ = _pl_panel_data(per_station, attr_o, attr_m)
        if o_all.size == 0:
            lo, hi = -1.0, 1.0
        else:
            lo = min(float(o_all.min()), float(m_all.min()))
            hi = max(float(o_all.max()), float(m_all.max()))
            pad = 0.10 * max(abs(lo), abs(hi), 1.0)
            lo -= pad; hi += pad

        R_by_label[label] = {}
        # Pooled R across all stations.
        R_by_label[label]["all"] = _pl_pearson(o_all, m_all)

        # Render top (indicative) then bottom (fixed).
        for row, mtype in ((1, "indicative"), (2, "fixed")):
            o, m, types, codes = _pl_panel_data(
                per_station, attr_o, attr_m, mtype_filter=mtype)
            symbol = _PL_MTYPE_MARKERS[mtype]
            if o.size == 0:
                # Note: panel-position annotation is harder to anchor in
                # a 2-row layout; we just skip the "no data" overlay and
                # leave the empty equal-aspect frame visible.
                R_by_label[label][mtype] = float("nan")
                fig.update_xaxes(range=[lo, hi], row=row, col=col,
                                 scaleanchor=f"y{(row - 1) * n + col}",
                                 scaleratio=1,
                                 showgrid=True, gridcolor="#eee",
                                 title="Δ obs" if row == 2 else "")
                fig.update_yaxes(range=[lo, hi], row=row, col=col,
                                 showgrid=True, gridcolor="#eee",
                                 title=(f"Δ model ({mtype})"
                                        if col == 1 else ""))
                continue

            # 1:1 line and origin cross.
            fig.add_trace(go.Scatter(
                x=[lo, hi], y=[lo, hi], mode="lines",
                line=dict(color="grey", width=0.8, dash="dash"),
                hoverinfo="skip", showlegend=False,
            ), row=row, col=col)
            fig.add_shape(type="line", x0=lo, x1=hi, y0=0, y1=0,
                          line=dict(color="black", width=0.6),
                          row=row, col=col)
            fig.add_shape(type="line", x0=0, x1=0, y0=lo, y1=hi,
                          line=dict(color="black", width=0.6),
                          row=row, col=col)
            for t, colour in _PL_TYPE_COLOURS.items():
                mask = types == t
                if not mask.any():
                    continue
                # Legend shows colours once (on the bottom-row first col),
                # so the colour legend doesn't duplicate.
                show_in_legend = (col == 1 and row == 2)
                fig.add_trace(go.Scatter(
                    x=o[mask], y=m[mask], mode="markers",
                    marker=dict(color=colour, size=8, symbol=symbol,
                                line=dict(color="black", width=0.6)),
                    name=t, showlegend=show_in_legend, legendgroup=t,
                    customdata=codes[mask],
                    hovertemplate=(
                        f"<b>%{{customdata}}</b> ({mtype})<br>"
                        f"{label}<br>"
                        "Δ obs: %{x:.3f}<br>Δ model: %{y:.3f}<extra></extra>"
                    ),
                ), row=row, col=col)

            R_row = _pl_pearson(o, m)
            R_by_label[label][mtype] = R_row

            fig.update_xaxes(range=[lo, hi],
                             title="Δ obs" if row == 2 else "",
                             row=row, col=col,
                             scaleanchor=f"y{(row - 1) * n + col}",
                             scaleratio=1,
                             showgrid=True, gridcolor="#eee")
            fig.update_yaxes(range=[lo, hi],
                             title=(f"Δ model ({mtype})"
                                    if col == 1 else ""),
                             row=row, col=col,
                             showgrid=True, gridcolor="#eee")

            # Per-row R annotation in the panel's top-left corner.
            # Paper-fraction position: subplot domain is non-trivial in
            # plotly's 2D grid — use approximate paper coords matching the
            # layout. Top row centred at ~0.78, bottom row centred at
            # ~0.30 (after vertical_spacing=0.14).
            if np.isfinite(R_row):
                panel_left = 0.06 + (col - 1) * (0.74 / n)
                y_anchor = 0.945 if row == 1 else 0.465
                fig.add_annotation(
                    text=f"<b>R = {R_row:.3f}</b>",
                    xref="paper", yref="paper",
                    x=panel_left + 0.01, y=y_anchor,
                    showarrow=False,
                    xanchor="left", yanchor="top",
                    font=dict(family="monospace", size=10),
                    bgcolor="white", bordercolor="rgba(0,0,0,0)",
                )

    fig.update_layout(
        title=f"Scatter Dynamic Evaluation — {pollutant} {year}",
        width=380 * n + 280, height=900,
        margin=dict(l=80, r=280, t=80, b=70),
        template="plotly_white",
        legend=dict(x=1.02, y=0.10, xanchor="left", yanchor="bottom"),
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )

    # Side panel: per-contrast R values (fix/ind/all) + run metadata.
    lines = ["<b>Pearson R</b>", "<b>across stations:</b>"]
    for label in ("Winter − Summer", "WeekDays − WeekEnd", "Day − Night"):
        if label in R_by_label:
            lines.append(f"<span style='font-family:monospace'>"
                         f"<b>{label}</b></span>")
            for key, tag in (("fixed", "fix"),
                             ("indicative", "ind"),
                             ("all", "all")):
                v = R_by_label[label][key]
                txt = f"{v:.3f}" if np.isfinite(v) else "  NaN"
                lines.append(f"<span style='font-family:monospace'>"
                             f"  {tag:<4}{txt}</span>")
            lines.append("")
    if not is_short_hourly:
        lines.append("<span style='font-family:monospace'>"
                     "Day–Night n/a</span>")
        lines.append("")
    n_fix = sum(1 for s in per_station
                if (s.measurement_type or "fixed") == "fixed")
    n_ind = sum(1 for s in per_station
                if (s.measurement_type or "fixed") == "indicative")
    lines += [
        "<b>Run</b>",
        f"Pollutant = {pollutant}",
        f"Year = {year}",
        f"N stations = {len(per_station)}",
        f"  fixed      = {n_fix}",
        f"  indicative = {n_ind}",
        "",
        "<b>Measurement type</b>",
        "▲ indicative",
        "● fixed",
    ]

    y_top, dy = 0.98, 0.028
    for i, txt in enumerate(lines):
        if not txt:
            continue
        fig.add_annotation(
            x=1.02, y=y_top - i * dy,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=txt, showarrow=False, align="left",
            font=dict(size=11),
        )

    return fig
