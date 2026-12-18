"""
Bar plot (Tech Spec §9.7; DTL Manual §BAR PLOT).

Vertical bars: observation means. Coloured dots overlaid: model means.
Grouped by (station-type × area-type) class — DTL order:
UT, UI, UB, RT, RI, RB, ST, SI, SB.

  U = urban, R = rural, S = suburban
  T = traffic, I = industrial, B = background

Weighted means printed on the right.

Mixed-network mode
------------------
When ``per_station`` contains both 'fixed' and 'indicative' stations,
the plot splits into two stacked subplots. The model is one model;
what differs between the rows is the **station population** the
model is being compared against:

  - top row    = fixed stations    (model marker = circle ``●``)
  - bottom row = indicative stations (model marker = triangle ``▲``)

Both rows share the same y-axis range for direct comparison, the same
9 station-class x-axis, and the same right-margin block (now with
twin ⟨Obs⟩/⟨Mod⟩ values, one per station-population subset). Per-row
n counts appear above each bar. Empty (no-station) classes show a
"no data" annotation rather than collapsing the column.

In single-type runs the layout is unchanged — output is bit-identical
to the previous release for pure-fixed networks.

This module provides both backends in the same file:

* :func:`plot_bars`           — matplotlib (PNG output)
* :func:`plot_bars_plotly`    — plotly     (HTML output)
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np

# Plotly is imported lazily at module level so that the matplotlib function
# above remains usable in environments where plotly is not installed. The
# `plot_bars_plotly` function below raises a clear error in that case.
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None

from fmm_assess.indicators import PerStationResult


_AREA = {"urban": "U", "rural": "R", "suburban": "S"}
_TYPE = {"traffic": "T", "industrial": "I", "background": "B"}
# DTL ordering.
_CLASSES = ["UT", "UI", "UB", "RT", "RI", "RB", "ST", "SI", "SB"]

# Marker shape per measurement type — same convention as scatter_dyneval
# and other mixed-network plots. Circle is the legacy default for the
# single-type / pure-fixed path; triangle distinguishes indicative.
_MTYPE_MARKERS_MPL = {
    "fixed":      "o",
    "indicative": "^",
}
_MTYPE_MARKERS_PL = {
    "fixed":      "circle",
    "indicative": "triangle-up",
}


def _classify(s: PerStationResult) -> str:
    a = _AREA.get(s.area_type, "?")
    t = _TYPE.get(s.station_type, "?")
    return f"{a}{t}"


def _is_mixed(per_station) -> bool:
    """True iff ``per_station`` carries both fixed and indicative stations."""
    mtypes = {(s.measurement_type or "fixed") for s in per_station}
    return "fixed" in mtypes and "indicative" in mtypes


def _class_means(per_station):
    """Compute per-class obs/mod means and n-station counts.

    Returns ``(obs_means, mod_means, n_stats)`` — three lists with one
    entry per class in ``_CLASSES`` order. Empty classes get NaN /
    NaN / 0.
    """
    obs_means: list[float] = []
    mod_means: list[float] = []
    n_stats: list[int] = []
    for cls in _CLASSES:
        members = [s for s in per_station if _classify(s) == cls
                   and np.isfinite(s.O_bar) and np.isfinite(s.M_bar)]
        if not members:
            obs_means.append(float("nan"))
            mod_means.append(float("nan"))
            n_stats.append(0)
        else:
            obs_means.append(float(np.mean([m.O_bar for m in members])))
            mod_means.append(float(np.mean([m.M_bar for m in members])))
            n_stats.append(len(members))
    return obs_means, mod_means, n_stats


def plot_bars(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
):
    """Render the class-means bar plot.

    Returns a figure with a single bar row for single-type networks
    (legacy bit-identical output), or two stacked rows for mixed
    networks (top = fixed, bottom = indicative).
    """
    if _is_mixed(per_station):
        return _plot_bars_mixed(per_station, pollutant, year)
    return _plot_bars_single(per_station, pollutant, year)


def _plot_bars_single(per_station, pollutant, year):
    """Single-row layout (legacy / single-type runs)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    obs_means, mod_means, n_stats = _class_means(per_station)

    x = np.arange(len(_CLASSES))
    ax.bar(x, obs_means, width=0.7, color="#bbbbbb", edgecolor="black",
           linewidth=0.5, label="Obs")
    ax.plot(x, mod_means, marker="o", linestyle="", markersize=9,
            markeredgecolor="black", markerfacecolor="#d62728", label="Model")

    # N-stations annotations under each bar.
    ymax = max(
        [v for v in obs_means + mod_means if np.isfinite(v)] + [1.0]
    ) * 1.15
    ax.set_ylim(0, ymax)
    for xi, n in zip(x, n_stats):
        if n > 0:
            ax.text(xi, -ymax * 0.04, f"n={n}", ha="center", va="top", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(_CLASSES, fontsize=9)
    ax.set_xlabel("Station class (Area × Type)")
    ax.set_ylabel(f"⟨{pollutant}⟩ (µg/m³)")
    ax.set_title(f"Class means — {pollutant} {year}")
    ax.grid(axis="y", linestyle=":", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    # Aggregate means on the right.
    finite_obs = [v for v in obs_means if np.isfinite(v)]
    finite_mod = [v for v in mod_means if np.isfinite(v)]
    if finite_obs:
        ax.text(1.01, 0.85, f"⟨Obs⟩ = {np.mean(finite_obs):.2f}",
                transform=ax.transAxes, fontsize=9, family="monospace")
    if finite_mod:
        ax.text(1.01, 0.78, f"⟨Mod⟩ = {np.mean(finite_mod):.2f}",
                transform=ax.transAxes, fontsize=9, family="monospace",
                color="#b00020")
    fig.tight_layout()
    return fig


def _plot_bars_mixed(per_station, pollutant, year):
    """Two-row layout for mixed-network station populations.

    The model is a single quantity; what differs between the two rows
    is the **station population** the model is being compared against.

      - top row    = fixed stations    (model marker = circle ``●``)
      - bottom row = indicative stations (model marker = triangle ``▲``)

    Both rows share the y-axis range so the eye can compare bar heights
    directly. Per-row n counts are printed above each bar (so they
    don't collide with the shared x-tick labels at the bottom row).
    """
    fixed_stations = [s for s in per_station
                      if (s.measurement_type or "fixed") == "fixed"]
    ind_stations = [s for s in per_station
                    if (s.measurement_type or "fixed") == "indicative"]

    obs_fix, mod_fix, n_fix = _class_means(fixed_stations)
    obs_ind, mod_ind, n_ind = _class_means(ind_stations)

    # Shared y-axis range across both rows.
    finite_all = [v for v in obs_fix + mod_fix + obs_ind + mod_ind
                  if np.isfinite(v)]
    ymax = (max(finite_all) if finite_all else 1.0) * 1.15

    fig, (ax_fix, ax_ind) = plt.subplots(
        nrows=2, ncols=1, figsize=(10, 9),
        sharex=True, sharey=True,
    )
    x = np.arange(len(_CLASSES))

    def _draw(ax, obs, mod, n_stats, mtype, row_label):
        marker = _MTYPE_MARKERS_MPL[mtype]
        ax.bar(x, obs, width=0.7, color="#bbbbbb", edgecolor="black",
               linewidth=0.5, label=f"Obs ({mtype} stations)")
        # Plot only finite model points so empty classes don't get a
        # phantom marker at y=NaN. Marker shape encodes the
        # measurement-type group; the model itself is one model.
        finite_mask = np.array([np.isfinite(v) for v in mod])
        if finite_mask.any():
            ax.plot(x[finite_mask],
                    np.asarray(mod, dtype=float)[finite_mask],
                    marker=marker, linestyle="", markersize=9,
                    markeredgecolor="black", markerfacecolor="#d62728",
                    label=f"Model at {mtype} stations")
        # Per-class annotations: n=N just above the higher of the bar
        # top and the model marker; "no data" rotated text in empty
        # class columns. This avoids collision with the shared x-tick
        # labels at the bottom row.
        for xi, n, ob, mo in zip(x, n_stats, obs, mod):
            if n == 0:
                ax.text(xi, ymax * 0.05, "no data",
                        ha="center", va="bottom",
                        fontsize=7, color="#888888",
                        rotation=90)
            else:
                top = max(
                    ob if np.isfinite(ob) else 0.0,
                    mo if np.isfinite(mo) else 0.0,
                )
                ax.text(xi, top + ymax * 0.02, f"n={n}",
                        ha="center", va="bottom", fontsize=7,
                        color="#444444")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle=":", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
        # Row title — describes the station population shown.
        ax.text(0.01, 0.95, row_label, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top",
                bbox=dict(facecolor="white", alpha=0.85,
                          edgecolor="none", boxstyle="round,pad=0.2"))

    _draw(ax_fix, obs_fix, mod_fix, n_fix,
          "fixed",      "Fixed stations")
    _draw(ax_ind, obs_ind, mod_ind, n_ind,
          "indicative", "Indicative stations")

    ax_ind.set_xticks(x)
    ax_ind.set_xticklabels(_CLASSES, fontsize=9)
    ax_ind.set_xlabel("Station class (Area × Type)")
    ax_fix.set_ylabel(f"⟨{pollutant}⟩ (µg/m³)")
    ax_ind.set_ylabel(f"⟨{pollutant}⟩ (µg/m³)")
    fig.suptitle(f"Class means — {pollutant} {year}", fontsize=12)

    # Right-margin aggregate-means block: twin values for both rows.
    def _agg_block(ax, obs_means, mod_means, mtype_short: str):
        finite_obs = [v for v in obs_means if np.isfinite(v)]
        finite_mod = [v for v in mod_means if np.isfinite(v)]
        if finite_obs:
            ax.text(1.01, 0.85, f"⟨Obs⟩_{mtype_short} = "
                    f"{np.mean(finite_obs):.2f}",
                    transform=ax.transAxes, fontsize=9, family="monospace")
        if finite_mod:
            ax.text(1.01, 0.72, f"⟨Mod⟩_{mtype_short} = "
                    f"{np.mean(finite_mod):.2f}",
                    transform=ax.transAxes, fontsize=9, family="monospace",
                    color="#b00020")

    _agg_block(ax_fix, obs_fix, mod_fix, "fix")
    _agg_block(ax_ind, obs_ind, mod_ind, "ind")

    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
    return fig


# ---------------------------------------------------------------------------
# Plotly counterpart
# ---------------------------------------------------------------------------

def plot_bars_plotly(
    per_station: List[PerStationResult],
    pollutant: str,
    year: int,
):
    """Interactive plotly counterpart of :func:`plot_bars`.

    In mixed-network runs, produces a 2-row subplot grid with fixed on
    top (circles) and indicative on the bottom (triangle-up), sharing
    the y-axis range. Otherwise produces the legacy single-row layout.
    """
    if go is None:
        raise RuntimeError("plotly is not installed")

    if _is_mixed(per_station):
        return _plot_bars_plotly_mixed(per_station, pollutant, year)
    return _plot_bars_plotly_single(per_station, pollutant, year)


def _plot_bars_plotly_single(per_station, pollutant, year):
    """Single-row plotly layout (legacy)."""
    obs_means, mod_means, n_stats = _class_means(per_station)

    finite_vals = [v for v in obs_means + mod_means if np.isfinite(v)]
    ymax = (max(finite_vals) if finite_vals else 1.0) * 1.15

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=_CLASSES, y=obs_means,
        marker=dict(color="#bbbbbb",
                    line=dict(color="black", width=0.5)),
        width=0.7,
        name="Obs",
        customdata=n_stats,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "obs mean: %{y:.2f} µg/m³<br>"
            "n stations: %{customdata}<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=_CLASSES, y=mod_means, mode="markers",
        marker=dict(symbol="circle", color="#d62728", size=12,
                    line=dict(color="black", width=1.2)),
        name="Model",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "model mean: %{y:.2f} µg/m³<extra></extra>"
        ),
    ))

    for cls, n in zip(_CLASSES, n_stats):
        if n > 0:
            fig.add_annotation(
                x=cls, y=0, xref="x", yref="y",
                yshift=-22,
                text=f"n={n}",
                showarrow=False,
                font=dict(size=9),
                xanchor="center",
            )

    finite_obs = [v for v in obs_means if np.isfinite(v)]
    finite_mod = [v for v in mod_means if np.isfinite(v)]
    if finite_obs:
        fig.add_annotation(
            x=1.01, y=0.85, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Obs⟩ = {np.mean(finite_obs):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="black"),
        )
    if finite_mod:
        fig.add_annotation(
            x=1.01, y=0.78, xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=f"<span style='font-family:monospace'>"
                 f"⟨Mod⟩ = {np.mean(finite_mod):.2f}</span>",
            showarrow=False,
            font=dict(size=11, color="#b00020"),
        )

    fig.update_xaxes(
        title="Station class (Area × Type)",
        categoryorder="array", categoryarray=_CLASSES,
        showgrid=False, zeroline=False,
    )
    fig.update_yaxes(
        title=f"⟨{pollutant}⟩ (µg/m³)",
        range=[0, ymax],
        showgrid=True, gridcolor="#dddddd", griddash="dot",
        zeroline=True, zerolinecolor="black", zerolinewidth=1,
    )

    fig.update_layout(
        title=f"Class means — {pollutant} {year}",
        width=1000, height=620,
        margin=dict(l=80, r=180, t=70, b=90),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            x=0.985, y=0.985, xanchor="right", yanchor="top",
            bgcolor="white", bordercolor="#cccccc", borderwidth=0.5,
            font=dict(size=10),
        ),
        font=dict(family="Arial, Helvetica, sans-serif", size=12),
        bargap=0.3,
    )
    return fig


def _plot_bars_plotly_mixed(per_station, pollutant, year):
    """Two-row plotly layout for mixed networks."""
    fixed_stations = [s for s in per_station
                      if (s.measurement_type or "fixed") == "fixed"]
    ind_stations = [s for s in per_station
                    if (s.measurement_type or "fixed") == "indicative"]

    obs_fix, mod_fix, n_fix = _class_means(fixed_stations)
    obs_ind, mod_ind, n_ind = _class_means(ind_stations)

    finite_all = [v for v in obs_fix + mod_fix + obs_ind + mod_ind
                  if np.isfinite(v)]
    ymax = (max(finite_all) if finite_all else 1.0) * 1.15

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, shared_yaxes=True,
        subplot_titles=("<b>Fixed stations</b>", "<b>Indicative stations</b>"),
        vertical_spacing=0.10,
    )

    def _add_row(row, obs, mod, n_stats, mtype):
        marker_symbol = _MTYPE_MARKERS_PL[mtype]
        fig.add_trace(go.Bar(
            x=_CLASSES, y=obs,
            marker=dict(color="#bbbbbb",
                        line=dict(color="black", width=0.5)),
            width=0.7,
            name=f"Obs ({mtype} stations)",
            showlegend=True,
            legendgroup=f"obs_{mtype}",
            customdata=n_stats,
            hovertemplate=(
                f"<b>%{{x}}</b> ({mtype} stations)<br>"
                "obs mean: %{y:.2f} µg/m³<br>"
                "n stations: %{customdata}<extra></extra>"
            ),
        ), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=_CLASSES, y=mod, mode="markers",
            marker=dict(symbol=marker_symbol, color="#d62728", size=12,
                        line=dict(color="black", width=1.2)),
            name=f"Model at {mtype} stations",
            showlegend=True,
            legendgroup=f"mod_{mtype}",
            hovertemplate=(
                f"<b>%{{x}}</b> ({mtype} stations)<br>"
                "model mean: %{y:.2f} µg/m³<extra></extra>"
            ),
        ), row=row, col=1)

    _add_row(1, obs_fix, mod_fix, n_fix, "fixed")
    _add_row(2, obs_ind, mod_ind, n_ind, "indicative")

    # n=N annotations above each row's bars (positioned just above the
    # taller of the bar and the model marker); "no data" annotations for
    # empty classes in each row.
    for row_idx, obs_means, mod_means, n_stats in [
        (1, obs_fix, mod_fix, n_fix),
        (2, obs_ind, mod_ind, n_ind),
    ]:
        for cls, n, ob, mo in zip(_CLASSES, n_stats, obs_means, mod_means):
            if n > 0:
                top = max(
                    ob if np.isfinite(ob) else 0.0,
                    mo if np.isfinite(mo) else 0.0,
                )
                fig.add_annotation(
                    x=cls, y=top + ymax * 0.02,
                    xref=f"x{row_idx}", yref=f"y{row_idx}",
                    text=f"n={n}",
                    showarrow=False,
                    font=dict(size=9, color="#444444"),
                    xanchor="center",
                )
            else:
                fig.add_annotation(
                    x=cls, y=ymax * 0.05,
                    xref=f"x{row_idx}", yref=f"y{row_idx}",
                    text="no data",
                    showarrow=False,
                    font=dict(size=9, color="#888888"),
                    xanchor="center",
                    textangle=-90,
                )

    # Right-margin aggregate-means block, twin values per row.
    def _add_agg(row_idx, obs_means, mod_means, mtype_short):
        finite_obs = [v for v in obs_means if np.isfinite(v)]
        finite_mod = [v for v in mod_means if np.isfinite(v)]
        # Use paper-y aligned to each row's middle approximately
        # (row 1 ~ 0.78, row 2 ~ 0.30 with vertical_spacing=0.10).
        y_anchor = 0.85 if row_idx == 1 else 0.37
        if finite_obs:
            fig.add_annotation(
                x=1.01, y=y_anchor,
                xref="paper", yref="paper",
                xanchor="left", yanchor="top",
                text=f"<span style='font-family:monospace'>"
                     f"⟨Obs⟩_{mtype_short} = "
                     f"{np.mean(finite_obs):.2f}</span>",
                showarrow=False,
                font=dict(size=11, color="black"),
            )
        if finite_mod:
            fig.add_annotation(
                x=1.01, y=y_anchor - 0.07,
                xref="paper", yref="paper",
                xanchor="left", yanchor="top",
                text=f"<span style='font-family:monospace'>"
                     f"⟨Mod⟩_{mtype_short} = "
                     f"{np.mean(finite_mod):.2f}</span>",
                showarrow=False,
                font=dict(size=11, color="#b00020"),
            )

    _add_agg(1, obs_fix, mod_fix, "fix")
    _add_agg(2, obs_ind, mod_ind, "ind")

    # Axes.
    for row in (1, 2):
        fig.update_xaxes(
            categoryorder="array", categoryarray=_CLASSES,
            showgrid=False, zeroline=False,
            row=row, col=1,
        )
        fig.update_yaxes(
            title=f"⟨{pollutant}⟩ (µg/m³)",
            range=[0, ymax],
            showgrid=True, gridcolor="#dddddd", griddash="dot",
            zeroline=True, zerolinecolor="black", zerolinewidth=1,
            row=row, col=1,
        )
    fig.update_xaxes(title="Station class (Area × Type)", row=2, col=1)

    fig.update_layout(
        title=f"Class means — {pollutant} {year}",
        width=1050, height=900,
        margin=dict(l=80, r=200, t=70, b=90),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            x=0.985, y=0.985, xanchor="right", yanchor="top",
            bgcolor="white", bordercolor="#cccccc", borderwidth=0.5,
            font=dict(size=10),
        ),
        font=dict(family="Arial, Helvetica, sans-serif", size=12),
        bargap=0.3,
    )
    return fig
