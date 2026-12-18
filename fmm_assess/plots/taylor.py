"""
Taylor diagram (Tech Spec §9.5; DTL Manual §TAYLOR PLOT).

Layout follows the FAIRMODE / DTL "Assessment Taylor Plot" reference:

  * Left column: run metadata (Species, Domain, Model, Period).
  * Main quadrant: normalised Taylor plot (σ_M/σ_O vs correlation),
                   one red dot per station, black '×' at the
                   reference point (σ_M/σ_O = 1, R = 1).
  * Below the quadrant: aggregate stats (Stdev, CC, CRMSE) and a
                   station-type × area-type count table.
"""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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


# -- Style ------------------------------------------------------------------
_DOT_COLOUR    = "#e74c3c"   # red, matching the reference
_GRID_GREY     = "#cfcfcf"
_ISO_CRMSE_GREY = "#7f7f7f"
_REF_BLACK     = "#000000"

# Marker shape per measurement type — same convention as bars.py and
# scatter_dyneval. Circle is the legacy default for pure-fixed runs;
# triangle distinguishes the indicative station population.
_MTYPE_MARKERS_MPL = {
    "fixed":      "o",
    "indicative": "^",
}
_MTYPE_MARKERS_PL = {
    "fixed":      "circle",
    "indicative": "triangle-up",
}


# Tick values used along the correlation arc.
_CORR_TICKS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0])

# Radial grid (normalised σ_M/σ_O) — sensible defaults; the upper limit is
# computed from the data.
_RADIAL_TICKS_DEFAULT = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
_ISO_CRMSE_TICKS      = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])


# -- Helper computations ----------------------------------------------------


def _is_mixed(per_station) -> bool:
    """True iff ``per_station`` carries both fixed and indicative stations."""
    mtypes = {(s.measurement_type or "fixed") for s in per_station}
    return "fixed" in mtypes and "indicative" in mtypes


def _station_norm_stats(s: PerStationResult):
    """Return (R, σ_M/σ_O, CRMSE/σ_O) for one station, or None if invalid."""
    if not (np.isfinite(s.sigma_O) and s.sigma_O > 0
            and np.isfinite(s.sigma_M) and np.isfinite(s.R)
            and np.isfinite(s.CRMSE)):
        return None
    return (
        max(0.0, min(1.0, float(s.R))),
        float(s.sigma_M) / float(s.sigma_O),
        float(s.CRMSE) / float(s.sigma_O),
    )


def _per_station_with_stats(per_station):
    """Pair each station with its finite normalised stats.

    Yields tuples ``(R, σ_M/σ_O, CRMSE/σ_O, mtype)``; stations whose
    sigma_O is zero or whose statistics are NaN are skipped. The
    ``mtype`` element is the measurement type ('fixed' / 'indicative')
    used by the Taylor renderer to pick marker shape.
    """
    out = []
    for s in per_station:
        t = _station_norm_stats(s)
        if t is None:
            continue
        out.append((t[0], t[1], t[2], s.measurement_type or "fixed"))
    return out


def _median_finite(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                     dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _count_table(per_station: List[PerStationResult], mtype: str | None = None):
    """Return a dict of two-letter codes → count.

    Codes (matching the DTL reference):
      UT, UB, UI   — Urban (Traffic / Background / Industrial)
      ST, SB, SI   — Suburban
      RT, RB, RI   — Rural

    If ``mtype`` is given, only stations of that measurement_type
    contribute to the counts; otherwise all stations are counted
    (pooled view).
    """
    area_code = {"urban": "U", "suburban": "S", "rural": "R"}
    type_code = {"traffic": "T", "background": "B", "industrial": "I"}
    counts = {f"{a}{t}": 0
              for a in area_code.values()
              for t in type_code.values()}
    for s in per_station:
        if mtype is not None and (s.measurement_type or "fixed") != mtype:
            continue
        a = area_code.get(s.area_type)
        t = type_code.get(s.station_type)
        if a is not None and t is not None:
            counts[f"{a}{t}"] += 1
    return counts


# -- Main entry point -------------------------------------------------------


def plot_taylor(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
):
    """Render the FAIRMODE/DTL-style Assessment Taylor Plot.

    In mixed-network runs (both 'fixed' and 'indicative' stations
    present) the diagram itself remains a single Taylor quadrant —
    that's the whole point of Taylor: cloud shape across all stations.
    What changes:

      - Dot **shape** encodes measurement type: circle ``●`` = fixed,
        triangle ``▲`` = indicative (same convention as ``bars.py``
        and ``scatter_dyneval.py``). Dot colour stays red.
      - The stats footer in the left column shows **twin** medians
        per indicator (``Stdev_fix / Stdev_ind``, etc.) and a small
        two-row legend keying the shapes.
      - The bottom count table grows from one value row to two
        (one per measurement type) with the run total on the right.

    Single-type runs are unchanged — output is bit-identical to the
    previous release for pure-fixed networks.
    """
    fig = plt.figure(figsize=(10.5, 7.2))

    # GridSpec: a left metadata column, a main square Taylor quadrant,
    # and a bottom row spanning the quadrant for the count table.
    gs = GridSpec(
        2, 2,
        width_ratios=[0.22, 0.78],
        height_ratios=[0.82, 0.18],
        left=0.04, right=0.98, top=0.94, bottom=0.06,
        wspace=0.04, hspace=0.10,
    )
    meta_ax  = fig.add_subplot(gs[:, 0])      # left, full height
    plot_ax  = fig.add_subplot(gs[0, 1])      # main, top-right
    table_ax = fig.add_subplot(gs[1, 1])      # bottom, right

    # ---- Compute per-station normalised stats -----------------------------
    stats_with_mtype = _per_station_with_stats(per_station)
    # Legacy 3-tuple shape (R, σ, CRMSE) kept for the quadrant's radial
    # auto-scaling and for the single-type median computation.
    finite = [(R, sig, crm) for (R, sig, crm, _m) in stats_with_mtype]
    mixed = _is_mixed(per_station)

    # Aggregate values used in the metadata footer.
    if mixed:
        med_R_fix = _median_finite(
            [R for (R, _s, _c, m) in stats_with_mtype if m == "fixed"]
        )
        med_sigma_fix = _median_finite(
            [s for (_R, s, _c, m) in stats_with_mtype if m == "fixed"]
        )
        med_crmse_fix = _median_finite(
            [c for (_R, _s, c, m) in stats_with_mtype if m == "fixed"]
        )
        med_R_ind = _median_finite(
            [R for (R, _s, _c, m) in stats_with_mtype if m == "indicative"]
        )
        med_sigma_ind = _median_finite(
            [s for (_R, s, _c, m) in stats_with_mtype if m == "indicative"]
        )
        med_crmse_ind = _median_finite(
            [c for (_R, _s, c, m) in stats_with_mtype if m == "indicative"]
        )
    else:
        med_R       = _median_finite([t[0] for t in finite]) if finite else float("nan")
        med_sigma   = _median_finite([t[1] for t in finite]) if finite else float("nan")
        med_crmse_n = _median_finite([t[2] for t in finite]) if finite else float("nan")

    # Choose a sensible radial extent: at least 2.5, room for the largest dot.
    if finite:
        max_sigma = max(t[1] for t in finite)
        r_max = max(2.5, np.ceil(max_sigma * 2) / 2 + 0.1)
    else:
        r_max = 2.5

    # ---- Draw the Taylor quadrant -----------------------------------------
    _draw_taylor_quadrant(plot_ax, stats_with_mtype, r_max, mixed)

    # ---- Left metadata column ---------------------------------------------
    if mixed:
        _draw_meta_column_mixed(
            meta_ax, pollutant, year,
            stdev_fix=med_sigma_fix, cc_fix=med_R_fix, crmse_fix=med_crmse_fix,
            stdev_ind=med_sigma_ind, cc_ind=med_R_ind, crmse_ind=med_crmse_ind,
        )
    else:
        _draw_meta_column(
            meta_ax, pollutant, year,
            stdev=med_sigma, cc=med_R, crmse=med_crmse_n,
        )

    # ---- Bottom count table -----------------------------------------------
    if mixed:
        n_fix = sum(1 for s in per_station
                    if (s.measurement_type or "fixed") == "fixed")
        n_ind = sum(1 for s in per_station
                    if (s.measurement_type or "fixed") == "indicative")
        _draw_count_table_mixed(
            table_ax,
            counts_fix=_count_table(per_station, mtype="fixed"),
            counts_ind=_count_table(per_station, mtype="indicative"),
            n_fix=n_fix, n_ind=n_ind,
        )
    else:
        _draw_count_table(table_ax, _count_table(per_station),
                          n_total=len(per_station))

    # ---- Figure title -----------------------------------------------------
    fig.suptitle("ASSESSMENT TAYLOR PLOT", fontsize=13, fontweight="bold",
                 y=0.985)

    return fig


# -- Quadrant ---------------------------------------------------------------


def _draw_taylor_quadrant(ax, stats_with_mtype, r_max: float, mixed: bool):
    """Draw the normalised Taylor quadrant on a Cartesian axis.

    We use Cartesian (not polar) so we have full control over the axis
    labels and tick positions — important for matching the reference,
    where StdevM/StdevO appears on both the vertical and horizontal axes.

    ``stats_with_mtype`` is a list of ``(R, σ_M/σ_O, CRMSE/σ_O, mtype)``
    4-tuples; each station's ``mtype`` selects the marker shape when
    ``mixed`` is True. When ``mixed`` is False, all dots render as
    circles (legacy bit-identical behaviour).
    """
    ax.set_xlim(-0.02 * r_max, r_max)
    ax.set_ylim(-0.02 * r_max, r_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")

    # Hide default frame; we draw our own clean structure.
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---- Outer quarter circle (radius = r_max) ----------------------------
    theta = np.linspace(0.0, np.pi / 2, 360)
    ax.plot(r_max * np.cos(theta), r_max * np.sin(theta),
            color="black", linewidth=1.0, zorder=4)

    # ---- Concentric arcs at the standard normalised σ_M/σ_O values --------
    radial_ticks = [v for v in _RADIAL_TICKS_DEFAULT if v < r_max - 0.05]
    for r in radial_ticks:
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                color=_GRID_GREY, linewidth=0.7, zorder=1)

    # ---- Radial spokes at correlation ticks -------------------------------
    for c in _CORR_TICKS:
        ang = np.arccos(c)
        ax.plot([0, r_max * np.cos(ang)], [0, r_max * np.sin(ang)],
                color=_GRID_GREY, linewidth=0.7, zorder=1)
        # Label on the outer arc.
        ax.text(
            (r_max + 0.05) * np.cos(ang), (r_max + 0.05) * np.sin(ang),
            f"{c:g}",
            ha="left" if np.cos(ang) >= 0.05 else "center",
            va="center" if np.sin(ang) < 0.9 else "bottom",
            fontsize=8.5, zorder=5,
        )

    # ---- "Cor-Coef" label on the upper-right outer arc -------------------
    ang_label = np.arccos(0.55)
    ax.text(
        (r_max + 0.30) * np.cos(ang_label),
        (r_max + 0.30) * np.sin(ang_label),
        "Cor-Coef",
        ha="center", va="center", fontsize=10, fontstyle="italic",
        rotation=np.degrees(ang_label) - 90,
        zorder=5,
    )

    # ---- iso-CRMSE arcs centred on (1, 0) ---------------------------------
    for crmse in _ISO_CRMSE_TICKS:
        phi = np.linspace(0, 2 * np.pi, 360)
        cx = 1.0 + crmse * np.cos(phi)
        cy = crmse * np.sin(phi)
        # Keep only the visible part (within the quadrant and inside r_max).
        in_q = (cx >= 0) & (cy >= 0) & (np.hypot(cx, cy) <= r_max)
        if in_q.any():
            # Split into contiguous valid segments.
            segs = np.where(np.diff(in_q.astype(int)) != 0)[0] + 1
            segments = np.split(np.where(in_q)[0], np.searchsorted(np.where(in_q)[0], segs))
            for seg in segments:
                if seg.size > 1:
                    ax.plot(cx[seg], cy[seg],
                            color=_ISO_CRMSE_GREY, linewidth=0.6,
                            linestyle=":", zorder=1)

    # ---- Reference point at (1, 0) ----------------------------------------
    ax.plot(1, 0, marker="x", markersize=10, color=_REF_BLACK,
            markeredgewidth=2.0, zorder=5)

    # ---- Station dots -----------------------------------------------------
    # Marker shape encodes measurement type in mixed mode; in single-type
    # mode every dot uses the legacy circle marker (bit-identical output).
    for R, sigma, _crmse, mtype in stats_with_mtype:
        x = sigma * R
        y = sigma * np.sqrt(max(1.0 - R * R, 0.0))
        marker = _MTYPE_MARKERS_MPL[mtype] if mixed else "o"
        ax.plot(x, y, marker=marker, markersize=5, color=_DOT_COLOUR,
                markeredgecolor=_DOT_COLOUR, alpha=0.85, zorder=3)

    # ---- Axis tick labels (StdevM/StdevO on both axes) --------------------
    tick_vals = [v for v in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5) if v <= r_max + 1e-6]
    ax.set_xticks(tick_vals)
    ax.set_yticks(tick_vals)
    ax.tick_params(axis="both", labelsize=8.5,
                   length=3, color="#666666", direction="out")
    ax.set_xlabel("StdevM / StdevO", fontsize=10)
    ax.set_ylabel("StdevM / StdevO", fontsize=10)


# -- Left metadata column ---------------------------------------------------


def _draw_meta_column(ax, pollutant: str, year: int,
                      stdev: float, cc: float, crmse: float):
    """Render the Species/Domain/Model/Period header and the Stats footer."""
    ax.axis("off")

    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")
    text_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")

    y = 0.96
    line = 0.06

    ax.text(0.00, y, "Species:", **head_kw)
    ax.text(0.45, y, pollutant,        **text_kw); y -= line
    ax.text(0.00, y, "Period:",  **head_kw)
    ax.text(0.45, y, f"{year}",        **text_kw); y -= line * 1.8

    # ---- Stats footer (boxed) --------------------------------------------
    # Drawn as text on the otherwise-empty axes; framed by a light rectangle.
    box_y_top    = 0.34
    box_y_bottom = 0.06
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle(
        (0.0, box_y_bottom), 1.0, box_y_top - box_y_bottom,
        facecolor="#f4f8fc", edgecolor="#bcd0e2", linewidth=0.8,
        transform=ax.transAxes, zorder=0,
    ))
    yb = box_y_top - 0.05
    ax.text(0.04, yb, "Stdev", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.40, yb, "CC",    fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.65, yb, "CRMSE", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.08
    ax.text(0.04, yb, _fmt(stdev), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.40, yb, _fmt(cc),    fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.65, yb, _fmt(crmse), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.08
    ax.plot([0.04, 0.10], [yb, yb], color=_DOT_COLOUR,
            transform=ax.transAxes, linewidth=2.5, zorder=5)
    ax.plot([0.07], [yb], marker="o", markersize=6, color=_DOT_COLOUR,
            transform=ax.transAxes, zorder=6, clip_on=False)
    ax.text(0.14, yb + 0.012, "stations", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")


def _draw_meta_column_mixed(
    ax, pollutant: str, year: int,
    stdev_fix: float, cc_fix: float, crmse_fix: float,
    stdev_ind: float, cc_ind: float, crmse_ind: float,
):
    """Mixed-mode metadata column.

    Same header as the single-type variant, plus a stats footer that
    shows twin median values per indicator (one row for fixed, one for
    indicative). A small two-row shape-key legend distinguishes circle
    (fixed) from triangle (indicative).
    """
    ax.axis("off")

    head_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")
    text_kw = dict(transform=ax.transAxes, fontsize=10, va="top", ha="left")

    y = 0.96
    line = 0.06

    ax.text(0.00, y, "Species:", **head_kw)
    ax.text(0.45, y, pollutant, **text_kw); y -= line
    ax.text(0.00, y, "Period:", **head_kw)
    ax.text(0.45, y, f"{year}", **text_kw); y -= line * 1.8

    # Stats footer — taller box to hold two value rows + the shape key.
    box_y_top    = 0.42
    box_y_bottom = 0.04
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle(
        (0.0, box_y_bottom), 1.0, box_y_top - box_y_bottom,
        facecolor="#f4f8fc", edgecolor="#bcd0e2", linewidth=0.8,
        transform=ax.transAxes, zorder=0,
    ))
    yb = box_y_top - 0.04
    # Column headers.
    ax.text(0.20, yb, "Stdev", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.50, yb, "CC",    fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.74, yb, "CRMSE", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.075
    # Row 1: fixed.
    ax.text(0.04, yb + 0.012, "fix", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")
    ax.text(0.20, yb, _fmt(stdev_fix), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.50, yb, _fmt(cc_fix),    fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.74, yb, _fmt(crmse_fix), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.07
    # Row 2: indicative.
    ax.text(0.04, yb + 0.012, "ind", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")
    ax.text(0.20, yb, _fmt(stdev_ind), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.50, yb, _fmt(cc_ind),    fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    ax.text(0.74, yb, _fmt(crmse_ind), fontsize=10, family="monospace",
            transform=ax.transAxes, va="top", ha="left")
    yb -= 0.085
    # Shape-key legend — two rows, same red colour, different markers.
    ax.plot([0.07], [yb], marker="o", markersize=6, color=_DOT_COLOUR,
            transform=ax.transAxes, zorder=6, clip_on=False)
    ax.text(0.14, yb + 0.012, "fixed stations", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")
    yb -= 0.06
    ax.plot([0.07], [yb], marker="^", markersize=6, color=_DOT_COLOUR,
            transform=ax.transAxes, zorder=6, clip_on=False)
    ax.text(0.14, yb + 0.012, "indicative stations", fontsize=9,
            transform=ax.transAxes, va="center", ha="left")


# -- Bottom count table -----------------------------------------------------


def _draw_count_table(ax, counts: dict, n_total: int):
    """Render the per-(area × type) count row with NbStats total.

    Column codes (left to right) match the DTL Taylor reference:
      UT, UB, UI, RT, RI, RB, ST, SI, SB, NbStats
    """
    ax.axis("off")

    column_codes = ["UT", "UB", "UI", "RT", "RI", "RB", "ST", "SI", "SB"]
    # Header row labels
    header = column_codes + ["NbStats"]
    values = [counts.get(c, 0) for c in column_codes] + [n_total]

    n_cols = len(header)
    # Distribute columns evenly across the axis.
    x_positions = np.linspace(0.02, 0.98, n_cols)

    label_kw = dict(transform=ax.transAxes, fontsize=10, fontweight="bold",
                    va="center", ha="center")
    val_kw   = dict(transform=ax.transAxes, fontsize=10, family="monospace",
                    va="center", ha="center")

    for x, h, v in zip(x_positions, header, values):
        ax.text(x, 0.75, h, **label_kw)
        ax.text(x, 0.25, str(v), **val_kw)

    # Faint underline between header and values.
    ax.plot([0.0, 1.0], [0.55, 0.55], color="#cccccc", linewidth=0.5,
            transform=ax.transAxes)


def _draw_count_table_mixed(ax, counts_fix: dict, counts_ind: dict,
                            n_fix: int, n_ind: int):
    """Mixed-mode count table.

    Two value rows under the header — one per measurement type — plus
    a per-row total in the NbStats column. Row label in a narrow
    leftmost column.
    """
    ax.axis("off")

    column_codes = ["UT", "UB", "UI", "RT", "RI", "RB", "ST", "SI", "SB"]
    header = column_codes + ["NbStats"]
    n_cols = len(header)
    # Reserve a small left-margin column for the row label.
    x_positions = np.linspace(0.07, 0.98, n_cols)

    label_kw = dict(transform=ax.transAxes, fontsize=10, fontweight="bold",
                    va="center", ha="center")
    val_kw   = dict(transform=ax.transAxes, fontsize=9.5, family="monospace",
                    va="center", ha="center")
    row_label_kw = dict(transform=ax.transAxes, fontsize=9,
                        va="center", ha="left", style="italic",
                        color="#444444")

    # Three rows now: header at y=0.85, fixed at y=0.50, indicative at y=0.15.
    y_header = 0.85
    y_fix    = 0.50
    y_ind    = 0.15

    # Header.
    for x, h in zip(x_positions, header):
        ax.text(x, y_header, h, **label_kw)
    # Fixed row.
    ax.text(0.0, y_fix, "fix", **row_label_kw)
    values_fix = [counts_fix.get(c, 0) for c in column_codes] + [n_fix]
    for x, v in zip(x_positions, values_fix):
        ax.text(x, y_fix, str(v), **val_kw)
    # Indicative row.
    ax.text(0.0, y_ind, "ind", **row_label_kw)
    values_ind = [counts_ind.get(c, 0) for c in column_codes] + [n_ind]
    for x, v in zip(x_positions, values_ind):
        ax.text(x, y_ind, str(v), **val_kw)

    # Underline between header and value rows.
    ax.plot([0.0, 1.0], [0.68, 0.68], color="#cccccc", linewidth=0.5,
            transform=ax.transAxes)


# -- Utilities --------------------------------------------------------------


def _fmt(v) -> str:
    """Numeric scalar → 3-decimal string; 'NaN' if not finite."""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "NaN"
    return f"{fv:.3f}"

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


_CORR_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
_RADIAL_TICKS = [0.5, 1.0, 1.5, 2.0, 2.5]
_ISO_CRMSE = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


def _pl_station_norm_stats(s: PerStationResult):
    if not (np.isfinite(s.sigma_O) and s.sigma_O > 0
            and np.isfinite(s.sigma_M) and np.isfinite(s.R)
            and np.isfinite(s.CRMSE)):
        return None
    R = max(0.0, min(1.0, float(s.R)))
    return R, float(s.sigma_M) / float(s.sigma_O), float(s.CRMSE) / float(s.sigma_O)


def _pl_median_finite(vals):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)],
                     dtype=float)
    return float(np.median(arr)) if arr.size else float("nan")


def _pl_count_table(per_station, mtype: str | None = None):
    """Plotly counterpart of _count_table; accepts an optional mtype filter.

    If ``mtype`` is given, only stations of that measurement_type
    contribute to the counts; otherwise all stations are counted
    (pooled view).
    """
    area = {"urban": "U", "suburban": "S", "rural": "R"}
    type_ = {"traffic": "T", "background": "B", "industrial": "I"}
    counts = {f"{a}{t}": 0 for a in area.values() for t in type_.values()}
    for s in per_station:
        if mtype is not None and (s.measurement_type or "fixed") != mtype:
            continue
        a, t = area.get(s.area_type), type_.get(s.station_type)
        if a and t:
            counts[f"{a}{t}"] += 1
    return counts


def plot_taylor_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
):
    if go is None:
        raise RuntimeError("plotly is not installed")
    fig = go.Figure()

    finite = [t for t in (_pl_station_norm_stats(s) for s in per_station) if t is not None]
    if finite:
        max_sigma = max(t[1] for t in finite)
        r_max = max(2.5, np.ceil(max_sigma * 2) / 2 + 0.1)
    else:
        r_max = 2.5

    theta = np.linspace(0, np.pi / 2, 180)

    # Outer arc.
    fig.add_trace(go.Scatter(
        x=r_max * np.cos(theta), y=r_max * np.sin(theta),
        mode="lines", line=dict(color="black", width=1.0),
        hoverinfo="skip", showlegend=False,
    ))
    # Concentric arcs (σ_M/σ_O).
    for r in _RADIAL_TICKS:
        if r >= r_max - 0.05:
            continue
        fig.add_trace(go.Scatter(
            x=r * np.cos(theta), y=r * np.sin(theta),
            mode="lines", line=dict(color="#cfcfcf", width=0.7),
            hoverinfo="skip", showlegend=False,
        ))
    # Correlation spokes.
    for c in _CORR_TICKS:
        ang = np.arccos(c)
        fig.add_trace(go.Scatter(
            x=[0, r_max * np.cos(ang)], y=[0, r_max * np.sin(ang)],
            mode="lines", line=dict(color="#cfcfcf", width=0.7),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_annotation(
            x=(r_max + 0.06) * np.cos(ang),
            y=(r_max + 0.06) * np.sin(ang),
            text=f"{c:g}", showarrow=False, font=dict(size=13),
            xanchor="left" if np.cos(ang) > 0.1 else "center",
        )
    # "Cor-Coef" italic label on the upper-right outer arc.
    ang_label = np.arccos(0.55)
    fig.add_annotation(
        x=(r_max + 0.30) * np.cos(ang_label),
        y=(r_max + 0.30) * np.sin(ang_label),
        text="<i>Cor-Coef</i>",
        showarrow=False, font=dict(size=14),
        textangle=-(np.degrees(ang_label) - 90),
        xanchor="center", yanchor="middle",
    )
    # iso-CRMSE arcs centred on (1, 0).
    for crmse in _ISO_CRMSE:
        phi = np.linspace(0, 2 * np.pi, 200)
        cx = 1.0 + crmse * np.cos(phi)
        cy = crmse * np.sin(phi)
        mask = (cx >= 0) & (cy >= 0) & (np.hypot(cx, cy) <= r_max)
        if mask.any():
            fig.add_trace(go.Scatter(
                x=cx[mask], y=cy[mask], mode="lines",
                line=dict(color="#7f7f7f", width=0.6, dash="dot"),
                hoverinfo="skip", showlegend=False,
            ))

    # Reference '×' at (1, 0).
    fig.add_trace(go.Scatter(
        x=[1.0], y=[0.0], mode="markers",
        marker=dict(symbol="x-thin", size=14, color="black",
                    line=dict(color="black", width=2)),
        hovertemplate="Reference (σ<sub>M</sub>/σ<sub>O</sub>=1, R=1)<extra></extra>",
        showlegend=False,
    ))

    # Station dots — marker shape encodes measurement type in mixed mode.
    mixed = _is_mixed(per_station)
    if finite:
        if mixed:
            # Two traces — one per measurement type — same red colour,
            # different marker shape.
            for mtype in ("fixed", "indicative"):
                xs, ys, codes, Rs, sigmas, crmses = [], [], [], [], [], []
                for s in per_station:
                    if (s.measurement_type or "fixed") != mtype:
                        continue
                    t = _pl_station_norm_stats(s)
                    if t is None:
                        continue
                    R, sig, crm = t
                    xs.append(sig * R)
                    ys.append(sig * np.sqrt(max(1.0 - R * R, 0.0)))
                    codes.append(s.station)
                    Rs.append(R)
                    sigmas.append(sig)
                    crmses.append(crm)
                if not xs:
                    continue
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="markers",
                    marker=dict(color=_PL_DOT_RED, size=8,
                                symbol=_MTYPE_MARKERS_PL[mtype]),
                    name=f"{mtype} stations",
                    showlegend=True,
                    customdata=np.column_stack([codes, Rs, sigmas, crmses]),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b>"
                        f" ({mtype} station)<br>"
                        "R: %{customdata[1]:.3f}<br>"
                        "σ<sub>M</sub>/σ<sub>O</sub>: %{customdata[2]:.3f}<br>"
                        "CRMSE/σ<sub>O</sub>: %{customdata[3]:.3f}<extra></extra>"
                    ),
                ))
        else:
            xs, ys, codes, Rs, sigmas, crmses = [], [], [], [], [], []
            for s in per_station:
                t = _pl_station_norm_stats(s)
                if t is None:
                    continue
                R, sig, crm = t
                xs.append(sig * R)
                ys.append(sig * np.sqrt(max(1.0 - R * R, 0.0)))
                codes.append(s.station)
                Rs.append(R)
                sigmas.append(sig)
                crmses.append(crm)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                marker=dict(color=_PL_DOT_RED, size=8),
                customdata=np.column_stack([codes, Rs, sigmas, crmses]),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "R: %{customdata[1]:.3f}<br>"
                    "σ<sub>M</sub>/σ<sub>O</sub>: %{customdata[2]:.3f}<br>"
                    "CRMSE/σ<sub>O</sub>: %{customdata[3]:.3f}<extra></extra>"
                ),
                showlegend=False,
            ))

    tick_vals = [v for v in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5) if v <= r_max + 1e-6]
    fig.update_xaxes(range=[-0.02 * r_max, r_max * 1.10],
                     title="StdevM / StdevO",
                     tickvals=tick_vals,
                     showgrid=False, zeroline=False,
                     scaleanchor="y", scaleratio=1)
    # No y-axis title: it duplicates the x-axis title and the vertical text
    # collides with the left-hand metadata/stats panel. The x-axis title
    # alone labels the normalised-stdev scale (both axes share it).
    fig.update_yaxes(range=[-0.02 * r_max, r_max * 1.10],
                     title="",
                     tickvals=tick_vals,
                     showgrid=False, zeroline=False)

    # Left metadata + stats footer + bottom count row, as annotations.
    if mixed:
        finite_fix = [t for t in (_pl_station_norm_stats(s) for s in per_station
                                  if (s.measurement_type or "fixed") == "fixed")
                      if t is not None]
        finite_ind = [t for t in (_pl_station_norm_stats(s) for s in per_station
                                  if (s.measurement_type or "fixed") == "indicative")
                      if t is not None]
        med_sigma_fix = _pl_median_finite([t[1] for t in finite_fix]) if finite_fix else float("nan")
        med_R_fix     = _pl_median_finite([t[0] for t in finite_fix]) if finite_fix else float("nan")
        med_crmse_fix = _pl_median_finite([t[2] for t in finite_fix]) if finite_fix else float("nan")
        med_sigma_ind = _pl_median_finite([t[1] for t in finite_ind]) if finite_ind else float("nan")
        med_R_ind     = _pl_median_finite([t[0] for t in finite_ind]) if finite_ind else float("nan")
        med_crmse_ind = _pl_median_finite([t[2] for t in finite_ind]) if finite_ind else float("nan")
        counts_fix = _pl_count_table(per_station, mtype="fixed")
        counts_ind = _pl_count_table(per_station, mtype="indicative")
        n_fix = sum(1 for s in per_station
                    if (s.measurement_type or "fixed") == "fixed")
        n_ind = sum(1 for s in per_station
                    if (s.measurement_type or "fixed") == "indicative")
    else:
        med_sigma   = _pl_median_finite([t[1] for t in finite]) if finite else float("nan")
        med_R       = _pl_median_finite([t[0] for t in finite]) if finite else float("nan")
        med_crmse_n = _pl_median_finite([t[2] for t in finite]) if finite else float("nan")
        counts = _pl_count_table(per_station)
        n_total = len(per_station)

    fig.add_annotation(x=-0.16, y=0.96, xref="paper", yref="paper",
                       text=f"<b>Species:</b> {pollutant}",
                       showarrow=False, xanchor="left", font=dict(size=14))
    fig.add_annotation(x=-0.16, y=0.90, xref="paper", yref="paper",
                       text=f"<b>Period:</b> {year}",
                       showarrow=False, xanchor="left", font=dict(size=14))

    if mixed:
        # Stats footer with twin rows. The shape-key legend is supplied
        # by the per-type traces' `name=` (rendered in the plotly legend).
        stats_html = (
            "<span style='font-family:monospace'>"
            "      <b>Stdev</b>   <b>CC</b>   <b>CRMSE</b><br>"
            f"fix   {med_sigma_fix:.3f}  {med_R_fix:.3f}  {med_crmse_fix:.3f}<br>"
            f"ind   {med_sigma_ind:.3f}  {med_R_ind:.3f}  {med_crmse_ind:.3f}"
            "</span><br>"
            f"<span style='color:{_PL_DOT_RED}'>●</span> fixed stations<br>"
            f"<span style='color:{_PL_DOT_RED}'>▲</span> indicative stations"
        )
        fig.add_annotation(
            x=-0.16, y=0.40, xref="paper", yref="paper",
            text=stats_html,
            showarrow=False, xanchor="left", font=dict(size=14),
            align="left",
            bgcolor="#f4f8fc", bordercolor="#bcd0e2",
        )
    else:
        fig.add_annotation(
            x=-0.16, y=0.35, xref="paper", yref="paper",
            text=(f"<b>Stdev</b>   <b>CC</b>   <b>CRMSE</b><br>"
                  f"<span style='font-family:monospace'>"
                  f"{med_sigma:.3f}  {med_R:.3f}  {med_crmse_n:.3f}</span>"
                  f"<br><span style='color:{_PL_DOT_RED}'>●</span> stations"),
            showarrow=False, xanchor="left", font=dict(size=14),
            align="left",
            bgcolor="#f4f8fc", bordercolor="#bcd0e2",
        )

    # Count row (placed below the plot).
    codes_order = ["UT", "UB", "UI", "RT", "RI", "RB", "ST", "SI", "SB"]
    if mixed:
        # Three-row layout: header, fixed row, indicative row.
        header_parts = [f"<b>{c}</b>" for c in codes_order] + ["<b>NbStats</b>"]
        fix_parts    = [str(counts_fix.get(c, 0)) for c in codes_order] + [str(n_fix)]
        ind_parts    = [str(counts_ind.get(c, 0)) for c in codes_order] + [str(n_ind)]
        x_pos = np.linspace(0.07, 0.95, len(header_parts))
        # Row label (italic).
        for y_row, label in [(-0.13, ""), (-0.18, "fix"), (-0.23, "ind")]:
            if label:
                fig.add_annotation(
                    x=0.005, y=y_row, xref="paper", yref="paper",
                    text=f"<i>{label}</i>",
                    showarrow=False, xanchor="left",
                    font=dict(size=13, color="#444444"),
                )
        for xp, hdr, vf, vi in zip(x_pos, header_parts, fix_parts, ind_parts):
            fig.add_annotation(x=xp, y=-0.13, xref="paper", yref="paper",
                               text=hdr, showarrow=False, xanchor="center",
                               font=dict(size=13))
            fig.add_annotation(x=xp, y=-0.18, xref="paper", yref="paper",
                               text=vf, showarrow=False, xanchor="center",
                               font=dict(size=13, family="monospace"))
            fig.add_annotation(x=xp, y=-0.23, xref="paper", yref="paper",
                               text=vi, showarrow=False, xanchor="center",
                               font=dict(size=13, family="monospace"))
        # Underline between header and the value rows.
        fig.add_shape(type="line",
                      x0=0.02, x1=0.98, y0=-0.155, y1=-0.155,
                      xref="paper", yref="paper",
                      line=dict(color="#cccccc", width=0.6))
    else:
        parts = [f"<b>{c}</b><br>{counts.get(c, 0)}" for c in codes_order]
        parts.append(f"<b>NbStats</b><br>{n_total}")
        x_pos = np.linspace(0.05, 0.95, len(parts))
        for xp, txt in zip(x_pos, parts):
            fig.add_annotation(x=xp, y=-0.15, xref="paper", yref="paper",
                               text=txt, showarrow=False, xanchor="center",
                               font=dict(size=13))
        # Faint underline between header and value rows of the count table.
        fig.add_shape(type="line",
                      x0=0.02, x1=0.98, y0=-0.165, y1=-0.165,
                      xref="paper", yref="paper",
                      line=dict(color="#cccccc", width=0.6))

    fig.update_layout(
        title=dict(text="ASSESSMENT TAYLOR PLOT", x=0.5, xanchor="center",
                   font=dict(size=16)),
        width=1100, height=(820 if mixed else 750),
        margin=dict(l=260, r=60, t=60, b=(140 if mixed else 100)),
        template="plotly_white",
        showlegend=mixed,
        legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top",
                    bgcolor="white", bordercolor="#cccccc", borderwidth=0.5,
                    font=dict(size=13)),
        font=dict(family="Arial, Helvetica, sans-serif", size=15),
    )
    return fig
