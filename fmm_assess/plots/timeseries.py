"""
Time series plot (Tech Spec §9.8; DTL Manual §TIME SERIES).

One figure per requested station. Hourly obs in black, model in colour.
Means annotated on the right.

NUTS-level aggregation is supported only if the startup file carries a
NUTS column (currently it does not — see Tech Spec §13 open issue 4).
"""
from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Plotly is imported lazily at module level so that the matplotlib function
# above remains usable in environments where plotly is not installed. The
# `plot_timeseries_plotly` function below raises a clear error in that case.
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None


def plot_timeseries(
    station_code: str,
    obs_hourly: pd.Series,
    mod_hourly: pd.Series,
    pollutant: str,
    year: int,
    show_obs: bool = True,
):
    """Render a single station's hourly obs/model overlay."""
    fig, ax = plt.subplots(figsize=(12, 4))

    if show_obs:
        ax.plot(obs_hourly.index, obs_hourly.values, color="black",
                linewidth=0.5, label="Obs")
    ax.plot(mod_hourly.index, mod_hourly.values, color="#d62728",
            linewidth=0.6, label="Model", alpha=0.85)

    obs_mean = float(np.nanmean(obs_hourly.values))
    mod_mean = float(np.nanmean(mod_hourly.values))

    ax.set_xlabel("UTC time")
    ax.set_ylabel(f"{pollutant} (µg/m³)")
    ax.set_title(f"Time series — {pollutant} {year}  |  station {station_code}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(linestyle=":", alpha=0.3)

    info = f"⟨Obs⟩  = {obs_mean:.2f}\n⟨Model⟩ = {mod_mean:.2f}"
    ax.text(1.01, 0.5, info, transform=ax.transAxes, fontsize=9,
            family="monospace", va="center")

    fig.tight_layout()
    return fig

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


import pandas as pd
def plot_timeseries_plotly(
    station_code: str,
    obs_hourly: pd.Series,
    mod_hourly: pd.Series,
    pollutant: str,
    year: int,
    show_obs: bool = True,
):
    """Single-station hourly obs/model overlay with interactive zoom + range slider."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    fig = go.Figure()

    if show_obs:
        fig.add_trace(go.Scatter(
            x=obs_hourly.index, y=obs_hourly.values,
            mode="lines", line=dict(color="black", width=0.6),
            name="Obs",
            hovertemplate="<b>Obs</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:.2f} µg/m³<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=mod_hourly.index, y=mod_hourly.values,
        mode="lines", line=dict(color="#d62728", width=0.6),
        name="Model", opacity=0.85,
        hovertemplate="<b>Model</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:.2f} µg/m³<extra></extra>",
    ))

    obs_mean = float(np.nanmean(obs_hourly.values))
    mod_mean = float(np.nanmean(mod_hourly.values))

    fig.add_annotation(
        x=1.0, y=1.0, xref="paper", yref="paper",
        xanchor="right", yanchor="top",
        text=(f"<span style='font-family:monospace'>"
              f"⟨Obs⟩   = {obs_mean:.2f}<br>"
              f"⟨Model⟩ = {mod_mean:.2f}</span>"),
        showarrow=False,
        bgcolor="white", bordercolor="#888888", borderwidth=0.5,
        align="left",
    )

    fig.update_xaxes(
        title="UTC time",
        rangeslider=dict(visible=True, thickness=0.05),
    )
    fig.update_yaxes(title=f"{pollutant} (µg/m³)")

    fig.update_layout(
        title=f"Time series — {pollutant} {year}  |  station {station_code}",
        width=1200, height=480,
        margin=dict(l=70, r=40, t=70, b=80),
        template="plotly_white",
        legend=dict(x=0.99, y=0.85, xanchor="right"),
        font=dict(family="Arial, Helvetica, sans-serif", size=11),
    )
    return fig
