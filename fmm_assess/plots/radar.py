"""
Radar plot (Tech Spec §9.1; layout adapted from GMD 18 4231 2025).

Polar plot with one axis per indicator. The axis grouping follows
de Meij et al. 2025 (GMD): MQI summary first, then temporal MPIs,
then the nine winter–summer / week–weekend / day–night gradients
grouped by time contrast with {T, I, B} inside, then spatial MPIs
and spatial gradients at the end. Labels use the standard TI/SI
nomenclature from the Guidance Document and the mqor R package:

   1. MQI_HD       — hourly  MQI            (short-term MQI_p90)
   2. MQI_YR       — yearly  MQI            (long-term  MQI_p90)
   3. TI_B         — temporal bias MPI      (TI_B_p90)
   4. TI_R         — temporal correlation MPI (TI_R_p90)
   5. TI_σ         — temporal sigma MPI     (TI_σ_p90)
   6. W-S (T)      — winter–summer gradient, traffic
   7. W-S (I)      — winter–summer gradient, industry
   8. W-S (B)      — winter–summer gradient, background
   9. Wk-We (T)    — week–weekend gradient, traffic
  10. Wk-We (I)    — week–weekend gradient, industry
  11. Wk-We (B)    — week–weekend gradient, background
  12. D-N (T)      — day–night gradient, traffic
  13. D-N (I)      — day–night gradient, industry
  14. D-N (B)      — day–night gradient, background
  15. SI_B         — yearly spatial bias    (|SI_B|)
  16. SI_R         — spatial correlation MPI (SI_R)
  17. SI_σ         — spatial sigma MPI      (|SI_σ|)
  18. UT-UB        — urban-traffic vs urban-background gradient
  19. UB-RB        — urban-background vs rural-background gradient

The pale-grey unit disc marks the MPC-fulfilment region (|indicator| ≤ 1).
The right-hand legend column lists N stations, the long- and short-term
uncertainty parameters, the MQI pass/fail summary, and the uncertainty
definition — matching the layout of target.py / scatter.py.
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


# Style constants — consistent with target.py / scatter.py.
_MQOR_BLUE   = "#4f80c8"
_DISC_FILL   = "#ececec"
_DISC_EDGE   = "black"
_PASS, _FAIL = "#188a3c", "#c62828"

# Mixed-network palette — kept in sync with scatter.py / target.py / ts_report.py.
_MTYPE_COLOURS = {
    "fixed":      "#4f80c8",   # MQOR blue
    "indicative": "#f0a830",   # MQOR gold
}

# 0-indexed positions of the three SI axes within _LABELS (see _LABELS for
# the full ordering). Used to overlay per-type dots in mixed mode.
_SI_AXIS_POSITIONS = {
    14: "SI_B",
    15: "SI_R",
    16: "SI_sigma",
}


# ---------------------------------------------------------------------------
# Indicator ordering (matches GMD paper Figs. 1, 6, 10, 12 captions).
# Tuples are (display label, source key); source-key resolution lives in
# _build_radii to keep this list pure metadata.
# ---------------------------------------------------------------------------

_LABELS: list[str] = [
    "MQI$_{\\rm HD}$",
    "MQI$_{\\rm YR}$",
    "TI$_{\\rm B}$",
    "TI$_{\\rm R}$",
    "TI$_σ$",
    "W-S (T)",  "W-S (I)",  "W-S (B)",
    "Wk-We (T)", "Wk-We (I)", "Wk-We (B)",
    "D-N (T)",  "D-N (I)",  "D-N (B)",
    "SI$_{\\rm B}$",
    "SI$_{\\rm R}$",
    "SI$_σ$",
    "UT-UB",
    "UB-RB",
]


def _coh(grid, contrast: str, cls: str) -> float:
    """Look up a coherence MPI cell defensively (returns NaN if missing)."""
    try:
        if cls not in grid.columns or contrast not in grid.index:
            return float("nan")
        return float(grid.loc[contrast, cls])
    except Exception:
        return float("nan")


def _build_radii(
    agg: AggregateResult,
    agg_by_type: dict | None = None,
) -> list[float]:
    """Pack the 19 indicator magnitudes in the order defined by _LABELS.

    Order: MQI_HD, MQI_YR, TI_B, TI_R, TI_σ,
           W-S {T,I,B}, Wk-We {T,I,B}, D-N {T,I,B},
           SI_B, SI_R, SI_σ, UT-UB, UB-RB.

    All values returned non-negative (the radar uses magnitudes), with
    NaN replaced by 0.0 so the polygon still closes cleanly.

    Statistic type per axis
    -----------------------
    The 16 non-SI axes all carry the **90th percentile** of a
    per-station distribution:

      - Axes 1–5 (MQI_HD, MQI_YR, TI_B, TI_R, TI_σ) read from the
        explicitly named ``_p90`` fields on the aggregate.
      - Axes 6–14 form the 3×3 **temporal-coherence MPI grid**:
        three contrasts (Winter–Summer, WeekDays–WeekEnd, Day–Night)
        × three station-type classes (Traffic, Industry, Background).
        Each cell measures how well the model reproduces that
        temporal contrast within that class. The cell scalar (read
        from ``agg.MPI_coherence``) is the p90 across stations of
        the class of the per-station normalised gradient
        ``|Δ_mod − Δ_obs| / D_s`` (see
        ``_coherence_mpi_for_cell``). The underlying per-station
        distribution lives in ``agg.MPI_coherence_distributions``.
      - Axes 18–19 (UT-UB, UB-RB) read from ``agg.MPI_UT_UB`` and
        ``agg.MPI_UB_RB``. These are likewise the 90th percentile of
        per-station gradient MPIs (see the matching
        ``MPI_*_distribution`` fields on the aggregate).

    The 3 SI axes (15, 16, 17) are the odd ones out. SI_B, SI_R and
    SI_σ are network-level spatial statistics computed directly across
    annual means — there is no per-station SI distribution to take a
    percentile of, so these are scalars, not p90s.

    Mixed-network handling for the 3 SI axes (positions 14, 15, 16,
    zero-indexed):
        When ``agg_by_type`` contains both 'fixed' and 'indicative',
        the pooled ``agg.SI_*`` is NaN by design (see
        ``_spatial_indicators``). The polygon vertex is then taken as
        ``max(|per-type values|)`` — the MQOR-style worst-case reading
        across measurement types. The caller draws twin coloured dots
        on top of these vertices for full per-type visibility.
    """
    def safe(v) -> float:
        return float(v) if (v is not None and np.isfinite(v)) else 0.0

    grid = agg.MPI_coherence

    radii = [
        safe(agg.MQI_short_p90),     # 1. MQI_HD
        safe(agg.MQI_long_p90),      # 2. MQI_YR
        safe(agg.TI_B_p90),          # 3. TI_B (temporal bias MPI, p90)
        safe(agg.TI_R_p90),          # 4. TI_R
        safe(agg.TI_sigma_p90),      # 5. TI_σ
    ]
    # 6–14: gradients, grouped by contrast (W-S, Wk-We, D-N), each with
    # {traffic, industry, background} inside — matching GMD paper order.
    for contrast in ("seasonal", "week", "day"):
        for cls in ("traffic", "industry", "background"):
            radii.append(safe(_coh(grid, contrast, cls)))

    # 15–17: SI vertices.
    if _is_mixed(agg_by_type):
        # Per-MQOR convention: pooled SI is NaN; use max(|per-type|)
        # across types as the polygon vertex.
        si_b_max = _max_abs_by_type(agg_by_type, "SI_B")
        si_r_max = _max_abs_by_type(agg_by_type, "SI_R")
        si_sigma_max = _max_abs_by_type(agg_by_type, "SI_sigma")
        radii.extend([
            safe(si_b_max),          # 15. SI_B
            safe(si_r_max),          # 16. SI_R
            safe(si_sigma_max),      # 17. SI_σ
        ])
    else:
        radii.extend([
            safe(abs(agg.SI_B)),     # 15. SI_B   (|SI_B|, signed → magnitude)
            safe(agg.SI_R),          # 16. SI_R
            safe(abs(agg.SI_sigma)), # 17. SI_σ   (|SI_σ|)
        ])

    # 18–19: spatial gradients (UT-UB, UB-RB).
    radii.extend([
        safe(agg.MPI_UT_UB),         # 18. UT-UB
        safe(agg.MPI_UB_RB),         # 19. UB-RB
    ])
    return radii


def _max_abs_by_type(agg_by_type, attr: str) -> float:
    """Return ``max(|agg_by_type[mtype].<attr>|)`` across mtypes present.

    NaNs are skipped; returns NaN if no finite value found.
    """
    vals = []
    for mtype in ("fixed", "indicative"):
        agg_t = agg_by_type.get(mtype)
        if agg_t is None:
            continue
        v = getattr(agg_t, attr, float("nan"))
        if v is not None and np.isfinite(v):
            vals.append(abs(float(v)))
    return max(vals) if vals else float("nan")


def _abs_by_type(agg_by_type, attr: str) -> dict[str, float]:
    """Return ``{mtype → |agg_by_type[mtype].<attr>|}`` for each type present."""
    out: dict[str, float] = {}
    for mtype in ("fixed", "indicative"):
        agg_t = agg_by_type.get(mtype)
        if agg_t is None:
            continue
        v = getattr(agg_t, attr, float("nan"))
        out[mtype] = abs(float(v)) if (v is not None and np.isfinite(v)) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Side panel (right-hand legend column) — shares style with target/scatter
# ---------------------------------------------------------------------------


def _u_of_rv_pct(p: UncertaintyParams) -> float:
    """Relative measurement uncertainty at RV (or LV), as a percentage."""
    if p.definition == "cen":
        return float(p.Urv) * 100.0
    return float(p.U_Ofix_LV_rel) * 100.0


def _reference_value(p: UncertaintyParams) -> float:
    """RV for CEN, LV for AAQD — the numerical reference concentration."""
    return float(p.RV) if p.definition == "cen" else float(p.LV)


def _fmt(v, decimals: int = 2) -> str:
    """Numeric scalar → string; 'NaN' if not finite; clean integer rendering."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"


def _is_mixed(params_by_type) -> bool:
    """Same convention as scatter / target: both 'fixed' and 'indicative'
    keys must be present in the per-type dict to enable the MQOR-style
    twin-value layout. Anything else (None, empty, single-key dict) keeps
    the legacy single-row layout — radar polygon and side panel render
    bit-identically to the previous release.
    """
    if not params_by_type:
        return False
    keys = set(params_by_type.keys())
    return "fixed" in keys and "indicative" in keys


def _draw_side_panel(
    fig,
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
    params_short_by_type=None,
    params_long_by_type=None,
):
    """Right-hand legend column: MQI summary, N stations, parameters, footer.

    The radar covers both short- and long-term indicators on the same
    polygon, so the panel shows BOTH parameter sets — short and long.
    In a mixed-network run, every uncertainty parameter that varies
    between 'fixed' and 'indicative' is rendered as a twin value
    ``"X, Y"`` in MQOR canonical order (fixed first, indicative
    second) — see ``_is_mixed``.
    """
    x = 0.72
    text_kw = dict(transform=fig.transFigure, fontsize=10, va="top", ha="left")
    head_kw = dict(transform=fig.transFigure, fontsize=11, va="top", ha="left",
                   fontweight="bold")
    y = 0.96
    line = 0.030

    # ---- Twin-value helpers ---------------------------------------------
    # In a mixed run we pair up (fixed, indicative) for each aggregation
    # so a single call site can format either a single value or both.
    # The polygon itself is unaffected — only the panel text reflects
    # the type split.
    mixed_short = _is_mixed(params_short_by_type)
    mixed_long  = _is_mixed(params_long_by_type)

    if mixed_short:
        short_pairs = [
            ("fixed",      params_short_by_type["fixed"]),
            ("indicative", params_short_by_type["indicative"]),
        ]
    else:
        short_pairs = [(params_short.measurement_type or "fixed",
                        params_short)]
    if mixed_long:
        long_pairs = [
            ("fixed",      params_long_by_type["fixed"]),
            ("indicative", params_long_by_type["indicative"]),
        ]
    else:
        long_pairs = [(params_long.measurement_type or "fixed",
                       params_long)]

    def _vals(pairs, extract, dp=2, suffix=""):
        return ", ".join(_fmt(extract(p), dp) + suffix for _m, p in pairs)

    # ---- MQI block (both terms, coloured by pass/fail) ----------------
    short_kw = {**text_kw, "color": _PASS if agg.MQO_short_pass else _FAIL}
    long_kw  = {**text_kw, "color": _PASS if agg.MQO_long_pass  else _FAIL}
    s_flag   = "Pass" if agg.MQO_short_pass else "Fail"
    l_flag   = "Pass" if agg.MQO_long_pass  else "Fail"
    fig.text(x, y, fr"MQI$_{{\rm HD}}$ = {_fmt(agg.MQI_short_p90)} ({s_flag})", **short_kw); y -= line
    fig.text(x, y, fr"MQI$_{{\rm YR}}$ = {_fmt(agg.MQI_long_p90)} ({l_flag})",  **long_kw);  y -= line
    fig.text(x, y, f"N stations = {agg.n_stations}", **text_kw); y -= line
    fig.text(x, y, f"Year = {year}",                  **text_kw); y -= line
    fig.text(x, y, f"Pollutant = {pollutant}",         **text_kw); y -= line * 1.4

    # ---- Uncertainty parameters block ---------------------------------
    fig.text(x, y, "Uncertainty",  **head_kw); y -= line
    fig.text(x, y, "Parameters",   **head_kw); y -= line * 1.05
    udef = uncertainty_def.lower()
    if udef == "cen":
        # α is the same across measurement types in the bundled CEN CSV,
        # so it stays single even in mixed runs. β, RV, and U_Or vary.
        fig.text(x, y, fr"α$_{{\rm short}}$ = {_fmt(params_short.alpha, 2)}",                            **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_vals(short_pairs, lambda p: p.beta, 2)}",                **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm short}}$ = {_vals(short_pairs, _reference_value, 0)}",               **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm short}}$) = {_vals(short_pairs, _u_of_rv_pct, 0, '%')}", **text_kw); y -= line * 1.1
        fig.text(x, y, fr"α$_{{\rm long}}$ = {_fmt(params_long.alpha, 2)}",                              **text_kw); y -= line
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_vals(long_pairs, lambda p: p.beta, 2)}",                  **text_kw); y -= line
        fig.text(x, y, fr"RV$_{{\rm long}}$ = {_vals(long_pairs, _reference_value, 0)}",                 **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Or}}$(RV$_{{\rm long}}$) = {_vals(long_pairs, _u_of_rv_pct, 0, '%')}", **text_kw); y -= line
    else:
        # AAQD: LV is the legal limit (shared across types) but β, U_φ,
        # and U_Of(LV)/LV all vary between fixed and indicative rows.
        fig.text(x, y, fr"β$_{{\rm short}}$ = {_vals(short_pairs, lambda p: p.beta, 2)}",                **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm short}}$ = {_fmt(_reference_value(params_short), 0)}",               **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_vals(short_pairs, lambda p: p.U_phi, 2)}",                           **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_vals(short_pairs, _u_of_rv_pct, 0, '%')}",           **text_kw); y -= line * 1.1
        fig.text(x, y, fr"β$_{{\rm long}}$ = {_vals(long_pairs, lambda p: p.beta, 2)}",                  **text_kw); y -= line
        fig.text(x, y, fr"LV$_{{\rm long}}$ = {_fmt(_reference_value(params_long), 0)}",                 **text_kw); y -= line
        fig.text(x, y, fr"U$_φ$ = {_vals(long_pairs, lambda p: p.U_phi, 2)}",                            **text_kw); y -= line
        fig.text(x, y, fr"U$_{{\rm Of}}$(LV)/LV = {_vals(long_pairs, _u_of_rv_pct, 0, '%')}",            **text_kw); y -= line
    y -= line * 0.4

    # ---- Footer --------------------------------------------------------
    fig.text(x, y, "Uncertainty definition", **head_kw); y -= line * 1.05
    fig.text(x, y, uncertainty_def.upper(), **text_kw)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def plot_radar(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
    params_short_by_type=None,
    params_long_by_type=None,
    agg_by_type: dict | None = None,
):
    """Render the 18-axis radar diagram (GMD 18 4231 2025 layout).

    Parameters
    ----------
    per_station : list of PerStationResult
        Currently unused at the radar level (everything is aggregated in
        ``agg``); the argument is kept for signature symmetry with the
        other plot functions.
    agg : AggregateResult
        All p90s, SI_*, MPI_UT_UB / MPI_UB_RB and the 3×3 coherence grid.
    params_short, params_long : UncertaintyParams
        Full short- and long-term uncertainty parameter rows. Both are
        rendered in the side panel. In a mixed-network run these are
        the *primary* (run-default) rows.
    params_short_by_type, params_long_by_type : dict, optional
        Per-measurement-type uncertainty params (see ``plot_scatter`` /
        ``plot_target`` for the same convention). When both 'fixed' and
        'indicative' keys are present, the side panel emits twin values
        for every uncertainty parameter — e.g.
        ``β_short = 2.20, 1.10``, ``U_Or(RV_short) = 25%, 50%``. In
        single-type runs, pass ``None`` for both and the panel layout
        is identical to the previous release.
    agg_by_type : dict, optional
        Per-measurement-type ``AggregateResult`` dicts (one per type
        present). When both 'fixed' and 'indicative' keys are present,
        the radar treats the run as mixed:

        - Pooled ``agg.SI_*`` is NaN by design (see
          ``_spatial_indicators``). The three SI axes (positions 15,
          16, 17) draw their polygon vertex at ``max(|per-type SI|)``
          — the MQOR-style worst-case across measurement types.
        - On those three axes, two coloured dots overlay the polygon
          vertex: blue for ``agg_by_type["fixed"].SI_*`` and gold for
          ``agg_by_type["indicative"].SI_*``. The default blue dot
          (drawn on the 16 non-SI axes) is suppressed on the SI axes.

        The other 16 axes (MQIs, TIs, coherence grid, gradient MPIs)
        continue to use the pooled value, which is methodologically
        consistent: each station's MQI / TI is already normalised by
        its own ``D``, so the p90 is the merged network-level view
        regardless of mtype. Only SI requires per-type handling
        because the SI denominator pools across stations.
    """
    # Defensive guard: legacy callers used to pass two scalar β values.
    if not (isinstance(params_short, UncertaintyParams)
            and isinstance(params_long, UncertaintyParams)):
        raise TypeError(
            "plot_radar now expects two UncertaintyParams objects as its "
            f"6th and 7th arguments (got {type(params_short).__name__} and "
            f"{type(params_long).__name__}). Update the call site to pass "
            "params_short and params_long instead of their .beta values."
        )

    radii = _build_radii(agg, agg_by_type)
    n = len(_LABELS)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # Rotate so that MQI_HD sits at the top (12 o'clock), going clockwise
    # (matches the GMD figures).
    angles = (np.pi / 2 - angles) % (2 * np.pi)

    angles_closed = np.concatenate([angles, [angles[0]]])
    radii_closed = np.array(radii + [radii[0]], dtype=float)

    fig = plt.figure(figsize=(11.0, 8.0))
    # Polar axes occupy the left ~65 % of the canvas; the side panel uses
    # the remaining ~30 % (mirroring target.py / scatter.py). The top is
    # pulled down a little to leave clear room for the title above the
    # MQI_HD spoke label.
    ax = fig.add_axes([0.04, 0.05, 0.62, 0.83], polar=True)

    # Title centred over the polar axes (not the whole figure; the right
    # side carries the side panel).
    fig.text(0.35, 0.975, f"Radar — {pollutant} {year}",
             ha="center", va="top", fontsize=14, fontweight="bold")

    # ---- MPC-fulfilment disc (|indicator| ≤ 1) -------------------------
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.fill_between(theta, 0, 1, color=_DISC_FILL, alpha=0.8, zorder=0)
    ax.plot(theta, np.ones_like(theta),
            color=_DISC_EDGE, linewidth=1.2, zorder=1)

    # ---- Indicator polygon --------------------------------------------
    ax.plot(angles_closed, radii_closed,
            color=_MQOR_BLUE, linewidth=1.6, zorder=3)
    ax.fill(angles_closed, radii_closed,
            color=_MQOR_BLUE, alpha=0.22, zorder=2)

    # ---- Dots at each indicator ---------------------------------------
    mixed = _is_mixed(agg_by_type)
    if mixed:
        # Suppress the default blue dot on the SI axes (the per-type
        # dots are drawn below instead) and keep the default dot on
        # every other axis.
        non_si_mask = np.array(
            [i not in _SI_AXIS_POSITIONS for i in range(n)]
        )
        ax.scatter(angles[non_si_mask],
                   np.asarray(radii)[non_si_mask],
                   s=24, color=_MQOR_BLUE,
                   edgecolor=_MQOR_BLUE, zorder=4)
        # Per-type SI dots — one blue + one gold per SI axis (MQOR
        # convention; matches the ts_report side-by-side dots).
        for idx, attr in _SI_AXIS_POSITIONS.items():
            per_type = _abs_by_type(agg_by_type, attr)
            for mtype in ("fixed", "indicative"):
                v = per_type.get(mtype, float("nan"))
                if not np.isfinite(v):
                    continue
                ax.scatter([angles[idx]], [v],
                           s=36, color=_MTYPE_COLOURS[mtype],
                           edgecolor=_MTYPE_COLOURS[mtype],
                           zorder=5)
    else:
        ax.scatter(angles, radii, s=24, color=_MQOR_BLUE,
                   edgecolor=_MQOR_BLUE, zorder=4)

    # ---- Axis cosmetics ------------------------------------------------
    ax.set_xticks(angles)
    ax.set_xticklabels(_LABELS, fontsize=9)
    ax.tick_params(axis="x", pad=10)

    # Outer limit: comfortably above the largest indicator, minimum 1.3.
    finite = [r for r in radii if np.isfinite(r) and r > 0]
    rmax = max(1.3, 1.10 * (max(finite) if finite else 0.0))
    ax.set_ylim(0, rmax)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0.5", "1.0"], fontsize=8, color="#555555")
    ax.set_rlabel_position(90)  # radial-axis labels along the vertical
    ax.grid(color="#dddddd", linewidth=0.8)

    # ---- Side panel ---------------------------------------------------
    _draw_side_panel(fig, agg, pollutant, year, uncertainty_def,
                     params_short, params_long,
                     params_short_by_type, params_long_by_type)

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
    font=dict(family="Arial, Helvetica, sans-serif", size=15),
    margin=dict(l=60, r=240, t=70, b=60),
    showlegend=False,
)


_PL_LABELS = [
    "MQI<sub>HD</sub>",
    "MQI<sub>YR</sub>",
    "TI<sub>B</sub>",
    "TI<sub>R</sub>",
    "TI<sub>σ</sub>",
    "W-S (T)", "W-S (I)", "W-S (B)",
    "Wk-We (T)", "Wk-We (I)", "Wk-We (B)",
    "D-N (T)", "D-N (I)", "D-N (B)",
    "SI<sub>B</sub>",
    "SI<sub>R</sub>",
    "SI<sub>σ</sub>",
    "UT-UB",
    "UB-RB",
]


def _pl_coh(grid, contrast, cls):
    try:
        if cls not in grid.columns or contrast not in grid.index:
            return float("nan")
        return float(grid.loc[contrast, cls])
    except Exception:
        return float("nan")


def _pl_build_radii(
    agg: AggregateResult,
    agg_by_type: dict | None = None,
) -> list[float]:
    """Same ordering and quantities as the matplotlib _build_radii.

    In mixed mode the three SI radii are replaced with
    ``max(|per-type SI|)``; see _build_radii's docstring.
    """
    def safe(v):
        return float(v) if (v is not None and np.isfinite(v)) else 0.0
    grid = agg.MPI_coherence
    radii = [
        safe(agg.MQI_short_p90),
        safe(agg.MQI_long_p90),
        safe(agg.TI_B_p90),
        safe(agg.TI_R_p90),
        safe(agg.TI_sigma_p90),
    ]
    for contrast in ("seasonal", "week", "day"):
        for cls in ("traffic", "industry", "background"):
            radii.append(safe(_pl_coh(grid, contrast, cls)))

    if _is_mixed(agg_by_type):
        radii.extend([
            safe(_max_abs_by_type(agg_by_type, "SI_B")),
            safe(_max_abs_by_type(agg_by_type, "SI_R")),
            safe(_max_abs_by_type(agg_by_type, "SI_sigma")),
        ])
    else:
        radii.extend([
            safe(abs(agg.SI_B)),
            safe(agg.SI_R),
            safe(abs(agg.SI_sigma)),
        ])
    radii.extend([
        safe(agg.MPI_UT_UB),
        safe(agg.MPI_UB_RB),
    ])
    return radii


def _pl_fmt(v, decimals: int = 2) -> str:
    """Match matplotlib _pl_fmt exactly."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    if decimals == 0:
        return f"{int(fv)}" if fv == int(fv) else f"{fv:g}"
    return f"{fv:.{decimals}f}"


def plot_radar_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    params_short: UncertaintyParams,
    params_long: UncertaintyParams,
    params_short_by_type=None,
    params_long_by_type=None,
    agg_by_type: dict | None = None,
):
    """19-axis radar matching the matplotlib version one-to-one.

    See ``plot_radar`` for ``params_short_by_type`` /
    ``params_long_by_type`` and ``agg_by_type`` semantics. In short:
    when both 'fixed' and 'indicative' keys are present in
    ``agg_by_type``, the three SI vertices use ``max(|per-type|)`` and
    each carries twin coloured dots (blue=fixed, gold=indicative).
    """
    if go is None:
        raise RuntimeError("plotly is not installed")
    radii = _pl_build_radii(agg, agg_by_type)
    labels = list(_PL_LABELS)
    n = len(labels)

    # Build numeric angles (degrees). We use clockwise convention starting at
    # the top, matching matplotlib's ``angles = (π/2 − k·2π/n) % 2π`` so:
    #   axis 0 (MQI_HD) → 90°  (top)
    #   axis 1 (MQI_YR) → 90° − 360°/19 ≈ 71.05°  (just right of top)
    #   ...
    # In plotly the angular axis is clockwise + rotated to put 0° at top
    # by passing direction="clockwise" and rotation=90. Then the tick
    # positions are just k·(360°/n) for k = 0..n-1, i.e. equally spaced.
    angles_deg = np.linspace(0, 360, n, endpoint=False)

    # Close the polygon for the filled trace.
    radii_closed = list(radii) + [radii[0]]
    angles_closed = list(angles_deg) + [angles_deg[0]]
    labels_closed = labels + [labels[0]]

    finite = [r for r in radii if np.isfinite(r) and r > 0]
    r_max = max(1.3, 1.10 * (max(finite) if finite else 0.0))

    fig = go.Figure()

    # ---- MPC-fulfilment unit disc + light-grey polar grid ---------------
    # Plotly axis gridlines render *under* traces, so the grey disc fill
    # hides them. To match the matplotlib version we disable the axis grid
    # (see update_polars below) and draw the grid explicitly here — on top of
    # the disc but beneath the data polygon: radial spokes to the rim, a 0.5
    # ring, then the black criterion ring at r = 1.
    theta_disc = np.linspace(0, 360, 181)
    _GRID_GREY = "#d9d9d9"
    # (a) grey fulfilment disc (r <= 1), no visible edge.
    fig.add_trace(go.Scatterpolar(
        r=[1.0] * len(theta_disc), theta=theta_disc,
        mode="lines", line=dict(width=0),
        fill="toself", fillcolor="rgba(236, 236, 236, 0.85)",
        hoverinfo="skip", showlegend=False,
    ))
    # (b) radial spokes, centre -> rim, one per indicator axis.
    spoke_r: list = []
    spoke_t: list = []
    for _a in angles_deg:
        spoke_r += [0.0, r_max, None]
        spoke_t += [float(_a), float(_a), None]
    fig.add_trace(go.Scatterpolar(
        r=spoke_r, theta=spoke_t, mode="lines",
        line=dict(color=_GRID_GREY, width=0.8),
        hoverinfo="skip", showlegend=False,
    ))
    # (c) light-grey ring at r = 0.5 (the r = 1 ring is the black criterion).
    fig.add_trace(go.Scatterpolar(
        r=[0.5] * len(theta_disc), theta=theta_disc, mode="lines",
        line=dict(color=_GRID_GREY, width=0.8),
        hoverinfo="skip", showlegend=False,
    ))
    # (d) black criterion ring at r = 1, drawn over the grid spokes.
    fig.add_trace(go.Scatterpolar(
        r=[1.0] * len(theta_disc), theta=theta_disc, mode="lines",
        line=dict(color="black", width=1.2),
        hoverinfo="skip", showlegend=False,
    ))

    # ---- Indicator polygon (blue line + fill + dots) ---------------------
    # Match matplotlib (radar.py lines 284-290):
    #   ax.plot(..., linewidth=1.6)                  → width=1.6
    #   ax.scatter(..., s=24)                        → plotly size ≈ 5
    # The two traces (line+fill + markers-only) give us per-point hover
    # tooltips without distorting the closed-polygon shape.
    fig.add_trace(go.Scatterpolar(
        r=radii_closed, theta=angles_closed,
        mode="lines",
        line=dict(color=_PL_MQOR_BLUE, width=1.6),
        fill="toself",
        fillcolor="rgba(79, 128, 200, 0.22)",
        hoverinfo="skip", showlegend=False,
    ))

    mixed = _is_mixed(agg_by_type)
    if mixed:
        # Default blue dots on the 16 non-SI axes only.
        non_si_idx = [i for i in range(n) if i not in _SI_AXIS_POSITIONS]
        fig.add_trace(go.Scatterpolar(
            r=[radii[i] for i in non_si_idx],
            theta=[angles_deg[i] for i in non_si_idx],
            mode="markers",
            marker=dict(color=_PL_MQOR_BLUE, size=5),
            text=[labels[i] for i in non_si_idx],
            customdata=[labels[i] for i in non_si_idx],
            hovertemplate="<b>%{customdata}</b><br>value: %{r:.3f}<extra></extra>",
            showlegend=False,
        ))
        # Per-type SI dots — one blue + one gold per SI axis.
        for idx, attr in _SI_AXIS_POSITIONS.items():
            per_type = _abs_by_type(agg_by_type, attr)
            for mtype in ("fixed", "indicative"):
                v = per_type.get(mtype, float("nan"))
                if not np.isfinite(v):
                    continue
                fig.add_trace(go.Scatterpolar(
                    r=[v], theta=[angles_deg[idx]],
                    mode="markers",
                    marker=dict(color=_MTYPE_COLOURS[mtype], size=8,
                                line=dict(color=_MTYPE_COLOURS[mtype], width=0)),
                    text=[f"{labels[idx]} ({mtype})"],
                    customdata=[f"{labels[idx]} ({mtype})"],
                    hovertemplate=("<b>%{customdata}</b><br>"
                                   "value: %{r:.3f}<extra></extra>"),
                    showlegend=False,
                ))
    else:
        fig.add_trace(go.Scatterpolar(
            r=radii, theta=angles_deg,
            mode="markers",
            marker=dict(color=_PL_MQOR_BLUE, size=5),
            text=labels,
            customdata=labels,
            hovertemplate="<b>%{customdata}</b><br>value: %{r:.3f}<extra></extra>",
            showlegend=False,
        ))

    # ---- Radial scale labels ("0.5", "1.0") -----------------------------
    # Drawn as a text trace (not axis tick labels) so "1.0" can sit just
    # inside the criterion circle instead of being bisected by it. Placed on
    # the top (MQI_HD) radial, nudged a few degrees toward UB-RB so the spoke
    # line doesn't run through the digits — matching the matplotlib version's
    # set_rlabel_position(90).
    _rlabel_theta = (angles_deg[0] - 6.0) % 360.0
    fig.add_trace(go.Scatterpolar(
        r=[0.5, 0.92],
        theta=[_rlabel_theta, _rlabel_theta],
        mode="text",
        text=["0.5", "1.0"],
        textfont=dict(size=13, color="#555555"),
        textposition="middle center",
        hoverinfo="skip", showlegend=False, cliponaxis=False,
    ))

    # ---- Polar axes config ----------------------------------------------
    # Match matplotlib: clockwise, MQI_HD at top, indicator labels at each
    # spoke (matplotlib calls ax.set_xticklabels(_LABELS)). We configure
    # the angular axis with explicit tickvals (degrees) + ticktext (labels).
    # Radial tick labels at 0.5 and 1.0 only (matplotlib uses
    # ax.set_yticks([0.5, 1.0])).
    fig.update_polars(
        bgcolor="white",
        radialaxis=dict(
            range=[0, r_max],
            tickmode="array",
            tickvals=[0.5, 1.0],
            ticktext=["0.5", "1.0"],
            # Auto tick labels are hidden: the "1.0" tick falls exactly on the
            # black criterion circle and gets bisected by it. The labels are
            # redrawn just below as a text trace, with "1.0" nudged inside the
            # circle. Gridlines (tickvals) are kept.
            showticklabels=False,
            tickfont=dict(size=13, color="#555555"),
            showline=False,
            showgrid=False,
            gridcolor="#dddddd",
            gridwidth=0.8,
            angle=90,
            tickangle=90,
        ),
        angularaxis=dict(
            direction="clockwise",
            rotation=90,
            tickmode="array",
            tickvals=list(angles_deg),
            ticktext=labels,
            tickfont=dict(size=13),
            showgrid=False,
            gridcolor="#dddddd",
            gridwidth=0.8,
            # Outer ring (spine): thin black, matching the matplotlib
            # polar-axes spine that has the default thin width.
            linecolor="black",
            linewidth=1.0,
        ),
    )

    _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                    params_short, params_long,
                    params_short_by_type, params_long_by_type)

    # ---- Layout ---------------------------------------------------------
    # Title centred over the polar plot (left ~78 % of the canvas), not the
    # whole figure (the right side carries the side panel).
    fig.update_layout(
        title=dict(text=f"Radar — {pollutant} {year}",
                   x=0.39, xref="paper", xanchor="center",
                   y=0.99, yref="paper", yanchor="bottom",
                   font=dict(size=18, color="#1f1f1f")),
        width=1120, height=820,
        margin=dict(l=40, r=210, t=70, b=30),
        template="plotly_white",
        showlegend=False,
        font=dict(family="Arial, Helvetica, sans-serif", size=14),
        # Push the polar axes into the left ~65 % of the canvas; the
        # remaining ~30 % carries the side panel — matching the
        # ax = fig.add_axes([0.04, 0.06, 0.62, 0.88]) of the mpl version.
        polar=dict(domain=dict(x=[0.0, 0.78], y=[0.03, 0.92])),
    )
    return fig


def _pl_add_side_panel(fig, agg, pollutant, year, uncertainty_def,
                    params_short, params_long,
                    params_short_by_type=None, params_long_by_type=None):
    """Right-hand annotations — mirrors matplotlib _draw_side_panel.

    Honours the same mixed-network convention: when both 'fixed' and
    'indicative' rows are present in the per-type dicts, every
    type-varying parameter is rendered as a twin value ``"X, Y"`` in
    fixed-first, indicative-second order.
    """
    short_pass = bool(agg.MQO_short_pass)
    long_pass  = bool(agg.MQO_long_pass)
    short_colour = _PL_PASS_GREEN if short_pass else _PL_FAIL_RED
    long_colour  = _PL_PASS_GREEN if long_pass  else _PL_FAIL_RED

    # ---- Twin-value helpers --------------------------------------------
    mixed_short = _is_mixed(params_short_by_type)
    mixed_long  = _is_mixed(params_long_by_type)
    if mixed_short:
        short_pairs = [
            ("fixed",      params_short_by_type["fixed"]),
            ("indicative", params_short_by_type["indicative"]),
        ]
    else:
        short_pairs = [(params_short.measurement_type or "fixed",
                        params_short)]
    if mixed_long:
        long_pairs = [
            ("fixed",      params_long_by_type["fixed"]),
            ("indicative", params_long_by_type["indicative"]),
        ]
    else:
        long_pairs = [(params_long.measurement_type or "fixed",
                       params_long)]

    def _vals(pairs, extract, dp=2, suffix=""):
        return ", ".join(_pl_fmt(extract(p), dp) + suffix
                         for _m, p in pairs)

    # Each entry is (text, font_size_hint, is_header).
    # Empty-string entries become vertical gaps in the layout.
    entries: list[tuple[str, int, bool]] = []
    entries.append((
        f"<span style='color:{short_colour}'>"
        f"MQI<sub>HD</sub> = {_pl_fmt(agg.MQI_short_p90)} "
        f"({'Pass' if short_pass else 'Fail'})</span>", 11, False,
    ))
    entries.append((
        f"<span style='color:{long_colour}'>"
        f"MQI<sub>YR</sub> = {_pl_fmt(agg.MQI_long_p90)} "
        f"({'Pass' if long_pass else 'Fail'})</span>", 11, False,
    ))
    entries.append((f"N stations = {agg.n_stations}", 11, False))
    entries.append((f"Year = {year}",                  11, False))
    entries.append((f"Pollutant = {pollutant}",        11, False))
    entries.append(("", 1, False))    # gap

    entries.append(("<b>Uncertainty</b>",    12, True))
    entries.append(("<b>Parameters</b>",     12, True))
    udef = uncertainty_def.lower()
    if udef == "cen":
        # α stays single across measurement types (shared in CSV).
        entries += [
            (f"α<sub>short</sub> = {_pl_fmt(params_short.alpha)}", 11, False),
            (f"β<sub>short</sub> = {_vals(short_pairs, lambda p: p.beta)}",  11, False),
            (f"RV<sub>short</sub> = {_vals(short_pairs, lambda p: p.RV, 0)}", 11, False),
            (f"U<sub>Or</sub>(RV<sub>short</sub>) = {_vals(short_pairs, lambda p: p.Urv * 100, 0, '%')}", 11, False),
            (f"α<sub>long</sub> = {_pl_fmt(params_long.alpha)}",   11, False),
            (f"β<sub>long</sub> = {_vals(long_pairs, lambda p: p.beta)}",    11, False),
            (f"RV<sub>long</sub> = {_vals(long_pairs, lambda p: p.RV, 0)}",  11, False),
            (f"U<sub>Or</sub>(RV<sub>long</sub>) = {_vals(long_pairs, lambda p: p.Urv * 100, 0, '%')}",   11, False),
        ]
    else:
        # AAQD: LV is the legal limit (shared); β, U_φ, U_Of(LV)/LV vary.
        entries += [
            (f"β<sub>short</sub> = {_vals(short_pairs, lambda p: p.beta)}",  11, False),
            (f"LV<sub>short</sub> = {_pl_fmt(params_short.LV, 0)}",          11, False),
            (f"U<sub>φ</sub> = {_vals(short_pairs, lambda p: p.U_phi)}",     11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_vals(short_pairs, lambda p: p.U_Ofix_LV_rel * 100, 0, '%')}", 11, False),
            (f"β<sub>long</sub> = {_vals(long_pairs, lambda p: p.beta)}",    11, False),
            (f"LV<sub>long</sub> = {_pl_fmt(params_long.LV, 0)}",            11, False),
            (f"U<sub>φ</sub> = {_vals(long_pairs, lambda p: p.U_phi)}",      11, False),
            (f"U<sub>Of</sub>(LV)/LV = {_vals(long_pairs, lambda p: p.U_Ofix_LV_rel * 100, 0, '%')}",  11, False),
        ]
    entries.append(("", 1, False))    # gap

    entries.append(("<b>Uncertainty definition</b>", 12, True))
    entries.append((uncertainty_def.upper(),         11, False))

    # Vertical layout: start at y=0.96, step down by per-row spacing.
    # Headers use a slightly tighter step (consistent with matplotlib's
    # line * 1.05 inside the header block).
    y = 0.96
    gap = 0.040
    for text, size, is_header in entries:
        if text == "":
            y -= gap * 0.5    # smaller gap for blank separator
            continue
        fig.add_annotation(
            x=0.92, y=y,
            xref="paper", yref="paper",
            xanchor="left", yanchor="top",
            text=text, showarrow=False,
            align="left",
            font=dict(size=size + 3),
        )
        y -= gap if not is_header else gap * 1.0
