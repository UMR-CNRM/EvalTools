"""
Temporal–Spatial Report (Tech Spec §9.3; DTL Manual §TS REPORT).

Horizontal-bar diagram, one row per indicator. Within each row:

  * For TI_B / TI_R / TI_σ: one dot per station; ≥ 15 stations → switch
    to a Tukey-style box-plus-whiskers (25/50/75 quartiles + min/max).
    A vertical mark shows the 90th-percentile; the rightmost column
    prints the number (green if MPC fulfilled, red otherwise).
  * For SI / MPI scalars: a single dot at the row's value.
  * For the §7.7 coherence grid: a 3 × 3 block of single dots at the
    bottom of the figure.

MQO/MPC-fulfilment zone (|x| ≤ 1) shaded green.

Mixed-network mode
------------------
When ``agg_by_type`` is provided and contains BOTH ``'fixed'`` and
``'indicative'`` keys, the TI rows split by measurement type:

  * < 15 stations per type → coloured dots offset to y ± 0.13
    (blue = fixed, gold = indicative — matches scatter/target/radar)
  * ≥ 15 per type → two side-by-side Tukey boxes at y ± 0.13, each
    height 0.10, in the type's colour. A short p90 tick sits inside
    each box at the type's own ``TI_*_p90``.

The right-hand numeric annotation continues to show the pooled p90
(one number per row) so the column stays compact. SI / MPI / coherence
rows are unchanged.
"""
from __future__ import annotations

from typing import List, Optional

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


# Mixed-network palette — kept in sync with scatter.py / target.py.
_MTYPE_COLOURS = {
    "fixed":      "#4f80c8",   # MQOR blue
    "indicative": "#f0a830",   # MQOR gold
}
_MTYPE_BOX_FILLS = {
    "fixed":      "#cddaf0",   # light blue
    "indicative": "#fbe2b3",   # light gold
}


# ---------------------------------------------------------------------------
# Visual grouping of the rows on the report. Purely cosmetic: the row order,
# the values plotted, the aggregations and the CSV outputs are unchanged.
# Each tuple is ``(title, n_rows)`` and the rows are taken in the same order
# they are appended below (MQI_short → coherence cells).
# ---------------------------------------------------------------------------
_TS_REPORT_GROUPS: list[tuple[str, int]] = [
    ("Performance in time",                                4),  # MQI_short, TI_B, TI_R, TI_σ
    ("Performance in space",                               5),  # MQI_long, SI_RMSE, SI_B, SI_R, SI_σ
    ("Additional indicators: spatial gradients",   2),  # MPI_UT-UB, MPI_UB-RB
    ("Additional indicators: temporal coherence",  9),  # seas/week/day × ind/tra/bac
]


def _group_layout(y_positions: list[float]) -> list[dict]:
    """Map ``_TS_REPORT_GROUPS`` to drawing coordinates.

    Given the per-row ``y_positions`` (top-to-bottom, decreasing), return
    one dict per group with:

      * ``title``  — the group label,
      * ``y_top``  — y of the topmost row in the group (highest y value),
      * ``y_bottom`` — y of the bottommost row in the group (lowest y),
      * ``y_title`` — y at which to anchor the group title (above the
        topmost row, below the separator),
      * ``y_sep`` — y at which to draw the separator line ABOVE the group
        (between this group and the previous one). ``None`` for the first
        group (no top separator).

    The y-positions are built with a one-unit gap between groups (see
    ``_build_y_positions``) so titles and separators have room without
    visually intruding on the rows.
    """
    layout: list[dict] = []
    cursor = 0
    for i, (title, n) in enumerate(_TS_REPORT_GROUPS):
        y_top = y_positions[cursor]
        y_bottom = y_positions[cursor + n - 1]
        # Separator: half-way into the one-unit gap above this group.
        # For group 0 there is no separator (top of plot).
        if i > 0:
            # ``y_top`` of THIS group + 1 == bottom of previous group.
            # The gap is one full unit wide. Place the separator at the
            # midpoint of the gap.
            y_sep = y_top + 1.0  # at the row-1 line above this group's top
        else:
            y_sep = None
        # Title anchored half a unit above the topmost row — sits clearly
        # inside the visual region of this group, between the separator
        # (if any, at y_top + 1) and the topmost row (at y_top).
        y_title = y_top + 0.5
        layout.append({
            "title": title,
            "y_top": y_top,
            "y_bottom": y_bottom,
            "y_title": y_title,
            "y_sep": y_sep,
        })
        cursor += n
    return layout


def _build_y_positions(n_rows: int) -> list[float]:
    """Top-to-bottom y-coordinates with a one-unit gap between groups.

    Rows are placed at integer y values, but a single full unit of
    vertical space is reserved between consecutive groups so the
    separator line and group title have somewhere clean to sit. The
    output is a flat list of length ``n_rows`` matching the row order
    used by ``plot_ts_report`` / ``plot_ts_report_plotly``.

    The function checks ``sum(n for _, n in _TS_REPORT_GROUPS) == n_rows``
    defensively — if a future caller changes the row set without updating
    the group definition, this will raise and the report falls back to
    the legacy contiguous layout (see callers).
    """
    if sum(n for _, n in _TS_REPORT_GROUPS) != n_rows:
        # Defensive fallback: keep the contiguous integer layout so a
        # caller with a non-standard row set still renders.
        return list(range(n_rows, 0, -1))
    positions: list[float] = []
    # Start from the top: y = total_height, working downwards.
    total_height = n_rows + (len(_TS_REPORT_GROUPS) - 1)
    y = float(total_height)
    for gi, (_title, n) in enumerate(_TS_REPORT_GROUPS):
        for _ in range(n):
            positions.append(y)
            y -= 1.0
        # Skip one unit of vertical space before the next group.
        if gi < len(_TS_REPORT_GROUPS) - 1:
            y -= 1.0
    return positions


def _is_mixed(agg_by_type) -> bool:
    """True iff ``agg_by_type`` carries both fixed and indicative aggregates."""
    if not agg_by_type:
        return False
    keys = set(agg_by_type.keys())
    return "fixed" in keys and "indicative" in keys


def _ti_attr(label: str) -> str:
    """Map the row label to the matching PerStationResult attribute name."""
    return {
        "MQI_short": "MQI_short",
        "MQI_long":  "MQI_long",
        "TI_B":  "TI_B",
        "TI_R":  "TI_R",
        "TI_σ":  "TI_sigma",
    }[label]


def _ti_p90_attr(label: str) -> str:
    """Map the row label to the matching AggregateResult per-type p90 name."""
    return {
        "MQI_short": "MQI_short_p90",
        "MQI_long":  "MQI_long_p90",
        "TI_B":  "TI_B_p90",
        "TI_R":  "TI_R_p90",
        "TI_σ":  "TI_sigma_p90",
    }[label]


def _draw_bar(ax, y: float, vals, p90: float, pass_flag: bool, abs_pass: bool):
    """One pooled-mode horizontal bar (single distribution)."""
    finite = [v for v in vals if np.isfinite(v)]
    if not finite:
        ax.text(0, y, "  no data", fontsize=8, va="center")
        return

    if len(finite) >= 15:
        # Tukey-style box.
        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        ax.hlines(y, np.min(finite), np.max(finite), color="C0", linewidth=0.7)
        ax.add_patch(plt.Rectangle((q25, y - 0.12), q75 - q25, 0.24,
                                    facecolor="#9ec5ed", edgecolor="C0",
                                    linewidth=1.0, zorder=2))
        ax.vlines(q50, y - 0.12, y + 0.12, color="C0", linewidth=1.5)
    else:
        # Individual dots.
        ax.plot(finite, [y] * len(finite), marker="o", linestyle="",
                color="C0", markersize=5)

    # 90th-percentile marker.
    if np.isfinite(p90):
        ax.vlines(p90, y - 0.18, y + 0.18, color="black", linewidth=2.0, zorder=3)


def _draw_bar_mixed(ax, y: float,
                    vals_by_type: dict[str, list[float]],
                    per_type_p90: dict[str, float] | None = None):
    """Mixed-mode distribution row: side-by-side boxes (≥15 per type) or
    coloured dots.

    Used by TI rows, MPI rows (gradient + coherence) — anywhere a per-
    station distribution exists. The caller pre-computes
    ``vals_by_type`` from the underlying source (PerStationResult
    attributes for TI; AggregateResult distribution lists with a
    code→mtype lookup for MPI / coherence).

    Each population is drawn at its own y-offset (``y + 0.13`` for
    indicative, ``y - 0.13`` for fixed). Boxes are 0.12 high; dots are
    size 5. If ``per_type_p90`` is provided, a short coloured tick is
    drawn at each type's p90 inside its row. The pooled p90 (drawn by
    the caller as a full-height black tick) sits on top.
    """
    # Two offsets — indicative on top, fixed below, matching scatter_dyneval.
    offsets = {"indicative": +0.13, "fixed": -0.13}
    box_half_height = 0.06   # box height = 0.12 (each of the two boxes)
    tick_half_height = 0.08

    for mtype in ("indicative", "fixed"):
        finite = [v for v in vals_by_type.get(mtype, []) if np.isfinite(v)]
        if not finite:
            continue
        y_off = y + offsets[mtype]
        colour = _MTYPE_COLOURS[mtype]
        fill = _MTYPE_BOX_FILLS[mtype]

        if len(finite) >= 15:
            q25, q50, q75 = np.percentile(finite, [25, 50, 75])
            ax.hlines(y_off, np.min(finite), np.max(finite),
                      color=colour, linewidth=0.7, zorder=2)
            ax.add_patch(plt.Rectangle(
                (q25, y_off - box_half_height),
                q75 - q25, 2 * box_half_height,
                facecolor=fill, edgecolor=colour, linewidth=1.0, zorder=3,
            ))
            ax.vlines(q50, y_off - box_half_height, y_off + box_half_height,
                      color=colour, linewidth=1.5, zorder=4)
        else:
            ax.plot(finite, [y_off] * len(finite),
                    marker="o", linestyle="",
                    markerfacecolor=colour, markeredgecolor=colour,
                    markersize=5, zorder=3)

        # Per-type p90 tick — short, in the type's colour.
        if per_type_p90 is not None:
            p90_t = per_type_p90.get(mtype, float("nan"))
            if np.isfinite(p90_t):
                ax.vlines(p90_t,
                          y_off - tick_half_height,
                          y_off + tick_half_height,
                          color=colour, linewidth=1.6, zorder=5)


def _draw_bar_pooled_marker(ax, y: float, p90: float):
    """Draw just the pooled p90 black tick (shared by mixed + legacy)."""
    if np.isfinite(p90):
        ax.vlines(p90, y - 0.20, y + 0.20,
                  color="black", linewidth=2.0, zorder=6)


# Mapping from row label to AggregateResult scalar attribute. Used by the
# mixed-mode SI/MPI renderer to look up per-type values from agg_by_type.
_SCALAR_ATTRS = {
    "SI_RMSE":   "SI_RMSE",
    "SI_B":      "SI_B",
    "SI_R":      "SI_R",
    "SI_σ":      "SI_sigma",
    "MPI_UT-UB": "MPI_UT_UB",
    "MPI_UB-RB": "MPI_UB_RB",
}


def _build_code_mtype_lookup(per_station) -> dict[str, str]:
    """Return ``{station_code → measurement_type}`` from a per_station list.

    Used to attribute a distribution's ``(code, value)`` tuples to the
    right measurement type when splitting MPI / coherence rows.
    """
    return {s.station: (s.measurement_type or "fixed") for s in per_station}


def _split_distribution_by_type(
    distribution,
    code_to_mtype: dict[str, str],
) -> dict[str, list[float]]:
    """Partition a ``[(code, value), ...]`` distribution by measurement type.

    Stations whose code is not in the lookup default to ``'fixed'`` —
    matches the default elsewhere in the pipeline. Non-finite values
    are dropped.
    """
    out: dict[str, list[float]] = {"fixed": [], "indicative": []}
    for code, val in distribution or []:
        if not np.isfinite(val):
            continue
        mtype = code_to_mtype.get(code, "fixed")
        if mtype not in out:
            continue
        out[mtype].append(float(val))
    return out


def _ti_vals_by_type(per_station, attr: str) -> dict[str, list[float]]:
    """Partition a TI attribute (e.g. ``TI_B``) by measurement type.

    Unlike MPI/coherence distributions which are stored on the
    aggregate, TI values live directly on each ``PerStationResult``.
    """
    out: dict[str, list[float]] = {"fixed": [], "indicative": []}
    for s in per_station:
        mtype = s.measurement_type or "fixed"
        if mtype not in out:
            continue
        v = getattr(s, attr)
        if np.isfinite(v):
            out[mtype].append(float(v))
    return out


def _per_type_p90(vals_by_type: dict[str, list[float]]) -> dict[str, float]:
    """Return the 90th percentile of each non-empty per-type list.

    Empty subsets yield NaN. The caller uses this for the short
    coloured per-type ticks inside each population's row.
    """
    out: dict[str, float] = {}
    for mtype, vals in vals_by_type.items():
        if vals:
            out[mtype] = float(np.percentile(vals, 90))
        else:
            out[mtype] = float("nan")
    return out


def _per_type_scalar_values(attr: str, agg_by_type) -> dict[str, float]:
    """Return {mtype → per-type scalar} for a given AggregateResult attribute.

    Reads ``agg_by_type[mtype].<attr>`` for each mtype present. Values
    may be NaN; the caller decides how to render and how to summarise.
    """
    out: dict[str, float] = {}
    for mtype in ("fixed", "indicative"):
        agg_t = agg_by_type.get(mtype)
        if agg_t is None:
            continue
        v = getattr(agg_t, attr, float("nan"))
        out[mtype] = float(v) if v is not None else float("nan")
    return out


def _draw_scalar_row_mixed(ax, y: float, attr: str, agg_by_type) -> float:
    """MQOR-style per-type scalar row: one coloured dot per measurement type.

    Used for SI rows in mixed mode. ``attr`` is the AggregateResult
    field name (``"SI_RMSE"``, ``"SI_B"``, ``"SI_R"``, ``"SI_sigma"``).
    Returns ``max(|values|)`` across types — the MQOR reference value,
    which the caller renders as the right-hand numeric and as a thin
    reference tick on the row.
    """
    offsets = {"indicative": +0.13, "fixed": -0.13}
    vals = _per_type_scalar_values(attr, agg_by_type)

    for mtype, v in vals.items():
        if not np.isfinite(v):
            continue
        y_off = y + offsets[mtype]
        colour = _MTYPE_COLOURS[mtype]
        ax.plot(v, y_off,
                marker="o", linestyle="",
                markerfacecolor=colour, markeredgecolor=colour,
                markersize=7, zorder=4)

    finite_abs = [abs(v) for v in vals.values() if np.isfinite(v)]
    return max(finite_abs) if finite_abs else float("nan")


def plot_ts_report(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    agg_by_type: Optional[dict] = None,
):
    """Render the TS report.

    Single-type mode (default) is byte-identical to the previous
    implementation. Mixed mode is enabled iff ``agg_by_type`` is
    provided AND contains both ``'fixed'`` and ``'indicative'``.
    """
    mixed = _is_mixed(agg_by_type)

    # Rows we want to display, in order.
    rows = []

    # Per-station distributions:
    # MQI_short heads the time-domain block (one dot per station, p90 across stations).
    rows.append(("MQI_short", [s.MQI_short for s in per_station],
                 agg.MQI_short_p90, agg.MQO_short_pass, False))
    rows.append(("TI_B",      [s.TI_B for s in per_station],     agg.TI_B_p90,     agg.TI_B_pass,     True))
    rows.append(("TI_R",      [s.TI_R for s in per_station],     agg.TI_R_p90,     agg.TI_R_pass,     False))
    rows.append(("TI_σ",      [s.TI_sigma for s in per_station], agg.TI_sigma_p90, agg.TI_sigma_pass, True))

    # MQI_long heads the space-domain block (per-station distribution, p90 across stations).
    rows.append(("MQI_long",  [s.MQI_long for s in per_station],
                 agg.MQI_long_p90, agg.MQO_long_pass, False))
    # Single scalars (one dot, p90 set equal to the scalar):
    rows.append(("SI_RMSE",  [agg.SI_RMSE],  agg.SI_RMSE,  agg.SI_RMSE_pass, False))
    rows.append(("SI_B",     [agg.SI_B],     agg.SI_B,     agg.SI_B_pass,    True))
    rows.append(("SI_R",     [agg.SI_R],     agg.SI_R,     agg.SI_R_pass,    False))
    rows.append(("SI_σ",     [agg.SI_sigma], agg.SI_sigma, agg.SI_sigma_pass, True))

    # Gradient MPIs are now per-station-then-p90 (§3.7.3 Eqs. 13–14, with
    # √(1+β²)·U(Ō_s) denominator). The distributions on the aggregate
    # give one MPI per near-source station, so the row shows the same
    # distribution + p90 marker style as TI rows and the coherence grid.
    ut_ub_dist = [d for _code, d in getattr(agg, "MPI_UT_UB_distribution", []) or []]
    ub_rb_dist = [d for _code, d in getattr(agg, "MPI_UB_RB_distribution", []) or []]
    if not ut_ub_dist:
        ut_ub_dist = [agg.MPI_UT_UB]
    if not ub_rb_dist:
        ub_rb_dist = [agg.MPI_UB_RB]
    rows.append(("MPI_UT-UB", ut_ub_dist, agg.MPI_UT_UB, agg.MPI_UT_UB_pass, False))
    rows.append(("MPI_UB-RB", ub_rb_dist, agg.MPI_UB_RB, agg.MPI_UB_RB_pass, False))

    # Coherence grid (9 cells appended as rows).
    # Per-station distributions are stored on agg.MPI_coherence_distributions
    # so the rows show the spread of |Δ_s| across stations, with the p90
    # marker at the cell scalar (matching DTL behaviour).
    grid_vals = agg.MPI_coherence
    grid_dists = getattr(agg, "MPI_coherence_distributions", {}) or {}
    for contrast in ("seasonal", "week", "day"):
        for cls in ("industry", "traffic", "background"):
            v = grid_vals.loc[contrast, cls]
            v = float(v) if v is not None else float("nan")
            label = f"{contrast[:4]} ({cls[:3]})"
            passes = bool(v <= 1.0) if np.isfinite(v) else False
            # Pull the per-station |Δ_s| values (one per station in the class)
            # so this row shows the same distribution + p90 marker style as
            # the TI rows above.
            station_vals = [d for _code, d in grid_dists.get((contrast, cls), [])]
            if not station_vals:
                station_vals = [v]  # graceful fallback if distribution missing
            rows.append((label, station_vals, v, passes, False))

    # Plot.
    n_rows = len(rows)
    # In mixed mode we add a small bit of extra height to fit the type
    # legend in a footer; the TI rows themselves take the same space.
    # The grouping introduces inter-group gaps plus a topmost title;
    # height is scaled on the y-position extent (n_rows + 3 gaps + ~1
    # of headroom) rather than ``n_rows`` alone.
    extra_h = 0.6 if mixed else 0.0
    n_gaps = max(0, len(_TS_REPORT_GROUPS) - 1)
    layout_units = n_rows + n_gaps + 1  # rows + inter-group gaps + headroom
    fig, ax = plt.subplots(figsize=(10, 0.45 * layout_units + 1.5 + extra_h))

    # Find sensible x-limits.
    all_finite = []
    for label, vals, p90, _, _ in rows:
        all_finite.extend([v for v in vals if np.isfinite(v)])
        if np.isfinite(p90):
            all_finite.append(p90)
    if all_finite:
        x_max = max(1.5, np.max(np.abs(all_finite)) * 1.10)
    else:
        x_max = 1.5

    # MPC-fulfilment shading.
    ax.axvspan(-1.0, 1.0, color="#cdebc7", alpha=0.45, zorder=0)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.axvline(1.0, color="#2a7a1f", linewidth=0.8, linestyle="--")
    ax.axvline(-1.0, color="#2a7a1f", linewidth=0.8, linestyle="--")

    y_positions = _build_y_positions(n_rows)
    ti_labels = {"MQI_short", "MQI_long", "TI_B", "TI_R", "TI_σ"}
    mpi_distribution_labels = {"MPI_UT-UB", "MPI_UB-RB"}
    si_labels = {"SI_RMSE", "SI_B", "SI_R", "SI_σ"}
    # Coherence row labels look like "seas (tra)", "week (bac)", etc.
    coherence_label_to_key = {}
    for contrast in ("seasonal", "week", "day"):
        for cls in ("industry", "traffic", "background"):
            coherence_label_to_key[f"{contrast[:4]} ({cls[:3]})"] = (contrast, cls)

    # Cached code → mtype lookup, used by every distribution-based mixed
    # row (MPI gradients + coherence cells).
    code_to_mtype = _build_code_mtype_lookup(per_station) if mixed else {}

    for y, (label, vals, p90, pass_flag, abs_pass) in zip(y_positions, rows):
        # Default right-side numeric and its passing tinge come from the
        # pooled p90 (legacy behaviour). The mixed SI branch overrides.
        right_value = p90
        right_passes = pass_flag

        if mixed and label in ti_labels:
            # TI rows: split by mtype using PerStationResult attributes,
            # then draw the pooled p90 marker on top.
            vals_by_type = _ti_vals_by_type(per_station, _ti_attr(label))
            per_type_p90 = {
                m: getattr(agg_by_type[m], _ti_p90_attr(label), float("nan"))
                for m in ("fixed", "indicative") if m in agg_by_type
            }
            _draw_bar_mixed(ax, y, vals_by_type, per_type_p90)
            _draw_bar_pooled_marker(ax, y, p90)
        elif mixed and label in mpi_distribution_labels:
            # MPI gradient rows: distribution stored on the aggregate as
            # ``[(code, value), ...]`` — split using the lookup table.
            dist_attr = {"MPI_UT-UB": "MPI_UT_UB_distribution",
                         "MPI_UB-RB": "MPI_UB_RB_distribution"}[label]
            distribution = getattr(agg, dist_attr, []) or []
            vals_by_type = _split_distribution_by_type(distribution, code_to_mtype)
            per_type_p90 = _per_type_p90(vals_by_type)
            _draw_bar_mixed(ax, y, vals_by_type, per_type_p90)
            _draw_bar_pooled_marker(ax, y, p90)
        elif mixed and label in coherence_label_to_key:
            # Coherence cells: similar — pull (contrast, class)'s
            # distribution and split by mtype.
            contrast, cls = coherence_label_to_key[label]
            distribution = (agg.MPI_coherence_distributions or {}).get(
                (contrast, cls), []
            )
            vals_by_type = _split_distribution_by_type(distribution, code_to_mtype)
            per_type_p90 = _per_type_p90(vals_by_type)
            _draw_bar_mixed(ax, y, vals_by_type, per_type_p90)
            _draw_bar_pooled_marker(ax, y, p90)
        elif mixed and label in si_labels:
            # SI rows: MQOR convention — one coloured dot per type, no
            # pooled black dot. Right-side numeric is max(|per-type|);
            # a thin coloured reference tick is drawn at that value.
            # Map the matplotlib display label to the AggregateResult attr.
            si_label_to_attr = {
                "SI_RMSE": "SI_RMSE", "SI_B": "SI_B",
                "SI_R": "SI_R", "SI_σ": "SI_sigma",
            }
            attr = si_label_to_attr[label]
            ref = _draw_scalar_row_mixed(ax, y, attr, agg_by_type)
            if np.isfinite(ref):
                right_value = ref
                vals_by_type = _per_type_scalar_values(attr, agg_by_type)
                right_passes = all(
                    np.isfinite(v)
                    and (abs(v) <= 1.0 if abs_pass else v <= 1.0)
                    for v in vals_by_type.values()
                )
                # Visible reference line at the max-across-types value
                # (thin coloured tick, distinct from the pooled-p90
                # black tick used on every other row). Colour matches
                # the dominating type so the eye links the tick to the
                # offending dot.
                dominant_mtype = max(
                    vals_by_type.items(),
                    key=lambda kv: abs(kv[1]) if np.isfinite(kv[1]) else -1,
                )[0]
                ax.vlines(ref, y - 0.20, y + 0.20,
                          color=_MTYPE_COLOURS[dominant_mtype],
                          linewidth=1.3, zorder=4)
            else:
                right_value = float("nan")
                right_passes = False
        else:
            _draw_bar(ax, y, vals, p90, pass_flag, abs_pass)

        # Numeric annotation on the right.
        if np.isfinite(right_value):
            colour = "#117a13" if right_passes else "#b00020"
            txt = f"{right_value:.3f}"
        else:
            colour = "#888888"
            txt = "  N/A"
        ax.text(x_max * 1.02, y, txt, fontsize=8, va="center",
                ha="left", color=colour, family="monospace")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(-x_max, x_max * 1.20)

    # ---- Group separators + titles (purely cosmetic) -------------------
    # The four blocks are: Performance in time / in space / additional
    # spatial gradients / additional temporal coherence. Numerics, row
    # order and CSV output are unchanged; this only adds horizontal
    # separator lines and overlaid bold titles to make the structure
    # readable at a glance. The y-positions already include a one-unit
    # gap between groups (see ``_build_y_positions``) so the separator
    # and title sit cleanly inside that gap.
    groups_layout = _group_layout(y_positions)
    sep_xmin, sep_xmax = -x_max, x_max
    # Group titles sit slightly inset from the y-axis (left edge of the
    # data range) so they don't visually glue to the axis line.
    title_x = -x_max + 0.08 * x_max
    for grp in groups_layout:
        if grp["y_sep"] is not None:
            ax.plot([sep_xmin, sep_xmax], [grp["y_sep"], grp["y_sep"]],
                    color="#888888", linewidth=0.6,
                    linestyle=(0, (4, 2)), zorder=1)
        ax.text(title_x, grp["y_title"], grp["title"],
                fontsize=9, fontweight="bold", color="#1f1f1f",
                ha="left", va="center", zorder=5)

    # Lift the top of the y-axis enough to fit the topmost group title
    # comfortably (it sits at y_top + 0.5). Half a unit of extra headroom
    # keeps it from kissing the title bar.
    y_top_first = y_positions[0]
    ax.set_ylim(0.4, y_top_first + 1.0)
    ax.set_xlabel("Indicator value")
    title = (f"Temporal–Spatial Report — {pollutant} {year} "
             f"| uncertainty: {uncertainty_def.upper()}")
    ax.set_title(title, fontsize=11)

    fig.tight_layout()

    # Footer legend in mixed mode — placed at the figure bottom AFTER
    # tight_layout so it doesn't compete with the x-axis label.
    if mixed:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [
            Patch(facecolor=_MTYPE_BOX_FILLS["fixed"],
                  edgecolor=_MTYPE_COLOURS["fixed"], label="fixed"),
            Patch(facecolor=_MTYPE_BOX_FILLS["indicative"],
                  edgecolor=_MTYPE_COLOURS["indicative"], label="indicative"),
            Line2D([0], [0], color="black", linewidth=2.0,
                   label="pooled p90"),
        ]
        # Figure-level legend pinned below the axes, with a small margin
        # added back to subplots so the legend doesn't get clipped.
        fig.subplots_adjust(bottom=0.10)
        fig.legend(
            handles=handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=3, frameon=False, fontsize=9,
        )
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

# Plotly equivalents of the matplotlib palette.
_PL_MTYPE_COLOURS = {
    "fixed":      "#4f80c8",
    "indicative": "#f0a830",
}
_PL_MTYPE_BOX_FILLS = {
    "fixed":      "#cddaf0",
    "indicative": "#fbe2b3",
}


def _pl_draw_bar_mixed(fig, y: float, label: str,
                       vals_by_type: dict[str, list[float]],
                       per_type_p90: dict[str, float] | None = None):
    """Plotly mixed-mode distribution row.

    Generalised counterpart of ``_draw_bar_mixed`` (matplotlib). Caller
    pre-computes ``vals_by_type`` and ``per_type_p90``; this routine
    renders boxes (≥15 per type) or coloured dots (<15) at the
    appropriate y-offsets, with optional per-type p90 ticks.
    """
    offsets = {"indicative": +0.13, "fixed": -0.13}
    box_h = 0.06
    tick_h = 0.08

    for mtype in ("indicative", "fixed"):
        finite = [v for v in vals_by_type.get(mtype, []) if np.isfinite(v)]
        if not finite:
            continue
        y_off = y + offsets[mtype]
        colour = _PL_MTYPE_COLOURS[mtype]
        fill = _PL_MTYPE_BOX_FILLS[mtype]

        if len(finite) >= 15:
            q25, q50, q75 = np.percentile(finite, [25, 50, 75])
            vmin, vmax = float(np.min(finite)), float(np.max(finite))
            fig.add_shape(type="line",
                          x0=vmin, x1=vmax, y0=y_off, y1=y_off,
                          line=dict(color=colour, width=0.8))
            fig.add_shape(type="rect",
                          x0=q25, x1=q75,
                          y0=y_off - box_h, y1=y_off + box_h,
                          fillcolor=fill,
                          line=dict(color=colour, width=1.0),
                          layer="above")
            fig.add_shape(type="line",
                          x0=q50, x1=q50,
                          y0=y_off - box_h, y1=y_off + box_h,
                          line=dict(color=colour, width=1.5))
            # Invisible hover scatter so individual values are still readable.
            fig.add_trace(go.Scatter(
                x=finite, y=[y_off] * len(finite),
                mode="markers",
                marker=dict(color="rgba(0,0,0,0)", size=10),
                hovertemplate=(f"<b>{label}</b> ({mtype})<br>"
                               "value: %{x:.3f}<extra></extra>"),
                showlegend=False,
            ))
        else:
            fig.add_trace(go.Scatter(
                x=finite, y=[y_off] * len(finite),
                mode="markers",
                marker=dict(color=colour, size=8,
                            line=dict(color=colour, width=0)),
                hovertemplate=(f"<b>{label}</b> ({mtype})<br>"
                               "value: %{x:.3f}<extra></extra>"),
                showlegend=False,
            ))

        # Per-type p90 tick (if supplied).
        if per_type_p90 is not None:
            p90_t = per_type_p90.get(mtype, float("nan"))
            if np.isfinite(p90_t):
                fig.add_shape(type="line",
                              x0=p90_t, x1=p90_t,
                              y0=y_off - tick_h, y1=y_off + tick_h,
                              line=dict(color=colour, width=2.0))


def _pl_draw_scalar_row_mixed(fig, y: float, label: str, attr: str,
                              agg_by_type) -> tuple[float, bool]:
    """MQOR-style per-type scalar row in plotly.

    Returns (max_abs_value, all_pass) so the caller can render the
    right-side numeric and pick the green/red colour.
    """
    offsets = {"indicative": +0.13, "fixed": -0.13}
    abs_pass = attr in {"SI_B", "SI_sigma"}  # symmetric MPC indicators

    vals: dict[str, float] = {}
    for mtype in ("fixed", "indicative"):
        agg_t = agg_by_type.get(mtype) if agg_by_type else None
        if agg_t is None:
            continue
        v = getattr(agg_t, attr, float("nan"))
        v = float(v) if v is not None else float("nan")
        vals[mtype] = v
        if not np.isfinite(v):
            continue
        y_off = y + offsets[mtype]
        colour = _PL_MTYPE_COLOURS[mtype]
        fig.add_trace(go.Scatter(
            x=[v], y=[y_off],
            mode="markers",
            marker=dict(color=colour, size=10,
                        line=dict(color=colour, width=0)),
            hovertemplate=(f"<b>{label}</b> ({mtype})<br>"
                           "value: %{x:.3f}<extra></extra>"),
            showlegend=False,
        ))

    finite_abs = [abs(v) for v in vals.values() if np.isfinite(v)]
    if not finite_abs:
        return float("nan"), False
    ref = max(finite_abs)
    all_pass = all(
        np.isfinite(v) and (abs(v) <= 1.0 if abs_pass else v <= 1.0)
        for v in vals.values()
    )
    return ref, all_pass


def plot_ts_report_plotly(
    per_station: List[PerStationResult],
    agg: AggregateResult,
    pollutant: str,
    year: int,
    uncertainty_def: str,
    agg_by_type: Optional[dict] = None,
):
    """Horizontal-bar diagram, one row per indicator, interactive hover."""
    if go is None:
        raise RuntimeError("plotly is not installed")
    mixed = _is_mixed(agg_by_type)

    rows: list[tuple] = []
    # Tuple shape: (label, vals, p90, passes, attr, p90_attr, coh_key)
    # - attr: indicator name on the aggregate ("TI_B", "SI_RMSE",
    #   "MPI_UT_UB", "MPI_UB_RB", or "" for coherence rows).
    # - p90_attr: per-type p90 field name on the aggregate (only used
    #   for TI rows).
    # - coh_key: (contrast, class) for coherence rows; None otherwise.
    rows.append(("MQI<sub>short</sub>", [s.MQI_short for s in per_station],
                 agg.MQI_short_p90, agg.MQO_short_pass,
                 "MQI_short", "MQI_short_p90", None))
    rows.append(("TI<sub>B</sub>", [s.TI_B     for s in per_station],
                 agg.TI_B_p90,     agg.TI_B_pass,
                 "TI_B",     "TI_B_p90", None))
    rows.append(("TI<sub>R</sub>", [s.TI_R     for s in per_station],
                 agg.TI_R_p90,     agg.TI_R_pass,
                 "TI_R",     "TI_R_p90", None))
    rows.append(("TI<sub>σ</sub>", [s.TI_sigma for s in per_station],
                 agg.TI_sigma_p90, agg.TI_sigma_pass,
                 "TI_sigma", "TI_sigma_p90", None))
    rows.append(("MQI<sub>long</sub>", [s.MQI_long for s in per_station],
                 agg.MQI_long_p90, agg.MQO_long_pass,
                 "MQI_long", "MQI_long_p90", None))
    rows.append(("SI<sub>RMSE</sub>", [agg.SI_RMSE], agg.SI_RMSE, agg.SI_RMSE_pass, "SI_RMSE",  "", None))
    rows.append(("SI<sub>B</sub>",    [agg.SI_B],    agg.SI_B,    agg.SI_B_pass,    "SI_B",     "", None))
    rows.append(("SI<sub>R</sub>",    [agg.SI_R],    agg.SI_R,    agg.SI_R_pass,    "SI_R",     "", None))
    rows.append(("SI<sub>σ</sub>",    [agg.SI_sigma], agg.SI_sigma, agg.SI_sigma_pass, "SI_sigma", "", None))

    ut_ub_dist = [d for _c, d in (agg.MPI_UT_UB_distribution or [])] or [agg.MPI_UT_UB]
    ub_rb_dist = [d for _c, d in (agg.MPI_UB_RB_distribution or [])] or [agg.MPI_UB_RB]
    rows.append(("MPI<sub>UT-UB</sub>", ut_ub_dist, agg.MPI_UT_UB, agg.MPI_UT_UB_pass, "MPI_UT_UB", "", None))
    rows.append(("MPI<sub>UB-RB</sub>", ub_rb_dist, agg.MPI_UB_RB, agg.MPI_UB_RB_pass, "MPI_UB_RB", "", None))

    grid_vals = agg.MPI_coherence
    grid_dists = agg.MPI_coherence_distributions or {}
    for contrast in ("seasonal", "week", "day"):
        for cls in ("industry", "traffic", "background"):
            v = grid_vals.loc[contrast, cls]
            v = float(v) if v is not None and np.isfinite(v) else float("nan")
            station_vals = [d for _c, d in grid_dists.get((contrast, cls), [])]
            if not station_vals:
                station_vals = [v]
            label = f"{contrast[:4]} ({cls[:3]})"
            passes = bool(v <= 1.0) if np.isfinite(v) else False
            rows.append((label, station_vals, v, passes, "", "", (contrast, cls)))

    # Compute x extent.
    all_finite = []
    for row in rows:
        _label, vals, p90 = row[0], row[1], row[2]
        all_finite.extend([v for v in vals if np.isfinite(v)])
        if np.isfinite(p90):
            all_finite.append(p90)
    x_max = max(1.5, max((abs(v) for v in all_finite), default=1.5) * 1.10)

    fig = go.Figure()

    n_rows = len(rows)
    y_positions = _build_y_positions(n_rows)
    y_top_first = y_positions[0] if y_positions else float(n_rows)
    y_axis_top = y_top_first + 1.0
    y_axis_bottom = 0.4

    # MPC-fulfilment band — spans the data row range (rows + inter-group
    # gaps) but stops short of the topmost group title bar.
    fig.add_shape(type="rect",
                  x0=-1.0, x1=1.0,
                  y0=y_axis_bottom, y1=y_top_first + 0.6,
                  fillcolor="rgba(205, 235, 199, 0.45)",
                  line=dict(color="rgba(0,0,0,0)"),
                  layer="below")

    BOX_FILL = "#9ec5ed"   # light blue rect fill (matches matplotlib)
    GREY     = "#888888"
    ti_attrs = {"MQI_short", "MQI_long", "TI_B", "TI_R", "TI_sigma"}
    mpi_distribution_attrs = {"MPI_UT_UB", "MPI_UB_RB"}
    si_attrs = {"SI_RMSE", "SI_B", "SI_R", "SI_sigma"}

    # Cached code → mtype lookup, used by every distribution-based mixed
    # row (MPI gradients + coherence cells).
    code_to_mtype = _build_code_mtype_lookup(per_station) if mixed else {}

    for y, row in zip(y_positions, rows):
        label, vals, p90, passes, attr, p90_attr, coh_key = row
        # Defaults used when not in a mixed-scalar branch.
        right_value = p90
        right_passes = passes
        # In mixed SI rows we DON'T draw a pooled black p90 marker
        # (MQOR convention). Track this so the marker code below can skip.
        suppress_pooled_marker = False
        # In mixed SI rows we draw a thin coloured reference tick at
        # max(|per-type|) instead. ``si_ref_value`` & ``si_ref_colour``
        # carry that info to the post-loop marker code; remain None
        # when not in the SI branch.
        si_ref_value = None
        si_ref_colour = None

        finite = [v for v in vals if np.isfinite(v)]
        if mixed and attr in ti_attrs:
            # TI rows: split by mtype using PerStationResult attributes.
            vals_by_type = _ti_vals_by_type(per_station, attr)
            per_type_p90 = {
                m: getattr(agg_by_type[m], p90_attr, float("nan"))
                for m in ("fixed", "indicative") if m in agg_by_type
            }
            _pl_draw_bar_mixed(fig, y, label, vals_by_type, per_type_p90)
        elif mixed and attr in mpi_distribution_attrs:
            # MPI gradient rows: distribution on the aggregate, split by mtype.
            dist_attr = {"MPI_UT_UB": "MPI_UT_UB_distribution",
                         "MPI_UB_RB": "MPI_UB_RB_distribution"}[attr]
            distribution = getattr(agg, dist_attr, []) or []
            vals_by_type = _split_distribution_by_type(distribution, code_to_mtype)
            per_type_p90 = _per_type_p90(vals_by_type)
            _pl_draw_bar_mixed(fig, y, label, vals_by_type, per_type_p90)
        elif mixed and coh_key is not None:
            # Coherence cells: (contrast, class)'s distribution split by mtype.
            distribution = (agg.MPI_coherence_distributions or {}).get(coh_key, [])
            vals_by_type = _split_distribution_by_type(distribution, code_to_mtype)
            per_type_p90 = _per_type_p90(vals_by_type)
            _pl_draw_bar_mixed(fig, y, label, vals_by_type, per_type_p90)
        elif mixed and attr in si_attrs:
            # SI rows: MQOR convention — twin coloured dots, no pooled
            # black dot. A thin coloured reference tick is drawn at
            # max(|per-type|) further below.
            ref, all_pass = _pl_draw_scalar_row_mixed(
                fig, y, label, attr, agg_by_type)
            right_value = ref
            right_passes = all_pass
            suppress_pooled_marker = True
            # Compute the dominant mtype for the reference tick colour.
            vals_by_type = _per_type_scalar_values(attr, agg_by_type)
            if np.isfinite(ref):
                dominant_mtype = max(
                    vals_by_type.items(),
                    key=lambda kv: abs(kv[1]) if np.isfinite(kv[1]) else -1,
                )[0]
                si_ref_value = ref
                si_ref_colour = _PL_MTYPE_COLOURS[dominant_mtype]
        elif not finite:
            # "no data" centred on the row.
            fig.add_annotation(
                x=0.0, y=y, xref="x", yref="y",
                text="no data", showarrow=False,
                xanchor="left", font=dict(size=12),
            )
        elif len(finite) >= 15:
            # Tukey-style box: whiskers min..max, rect q25..q75, median line.
            q25, q50, q75 = np.percentile(finite, [25, 50, 75])
            vmin, vmax = float(np.min(finite)), float(np.max(finite))
            # Whiskers (horizontal segment).
            fig.add_shape(type="line",
                          x0=vmin, x1=vmax, y0=y, y1=y,
                          line=dict(color=_PL_MQOR_BLUE, width=0.8))
            # Box (filled rectangle q25..q75).
            fig.add_shape(type="rect",
                          x0=q25, x1=q75,
                          y0=y - 0.12, y1=y + 0.12,
                          fillcolor=BOX_FILL,
                          line=dict(color=_PL_MQOR_BLUE, width=1.0),
                          layer="above")
            # Median tick.
            fig.add_shape(type="line",
                          x0=q50, x1=q50,
                          y0=y - 0.12, y1=y + 0.12,
                          line=dict(color=_PL_MQOR_BLUE, width=1.5))
            # Invisible hover scatter so the user can still read individual values.
            fig.add_trace(go.Scatter(
                x=finite, y=[y] * len(finite),
                mode="markers",
                marker=dict(color="rgba(0,0,0,0)", size=10),
                hovertemplate=f"<b>{label}</b><br>value: %{{x:.3f}}<extra></extra>",
                showlegend=False,
            ))
        else:
            fig.add_trace(go.Scatter(
                x=finite, y=[y] * len(finite),
                mode="markers",
                marker=dict(color=_PL_MQOR_BLUE, size=8),
                hovertemplate=f"<b>{label}</b><br>value: %{{x:.3f}}<extra></extra>",
                showlegend=False,
            ))

        # Pooled p90 marker — black vertical tick (drawn in mixed mode too,
        # except for SI scalar rows in mixed mode, where MQOR convention
        # is twin coloured dots + a thin coloured reference tick at
        # max(|per-type|) drawn below.
        if np.isfinite(p90) and not suppress_pooled_marker:
            fig.add_shape(type="line",
                          x0=p90, x1=p90,
                          y0=y - 0.20, y1=y + 0.20,
                          line=dict(color="black", width=2.5))
        # SI reference tick in mixed mode (thin coloured, max(|per-type|)).
        if si_ref_value is not None and np.isfinite(si_ref_value):
            fig.add_shape(type="line",
                          x0=si_ref_value, x1=si_ref_value,
                          y0=y - 0.20, y1=y + 0.20,
                          line=dict(color=si_ref_colour, width=1.6))
        # Right-hand numeric annotation (or N/A in grey if missing).
        if np.isfinite(right_value):
            colour = _PL_PASS_GREEN if right_passes else _PL_FAIL_RED
            fig.add_annotation(
                x=x_max * 1.02, y=y,
                xref="x", yref="y",
                text=f"<b>{right_value:.3f}</b>",
                showarrow=False, xanchor="left",
                font=dict(family="monospace", color=colour, size=14),
            )
        else:
            fig.add_annotation(
                x=x_max * 1.02, y=y,
                xref="x", yref="y",
                text="N/A",
                showarrow=False, xanchor="left",
                font=dict(family="monospace", color=GREY, size=14),
            )

    # ---- Group separators + titles (purely cosmetic) -------------------
    # Same logic as the matplotlib backend (see ``_group_layout``); shapes
    # for separators, annotations for titles. Numerics and CSV outputs
    # unchanged.
    groups_layout = _group_layout(y_positions)
    # Group titles sit slightly inset from the y-axis so they don't
    # visually glue to the axis line.
    title_x = -x_max + 0.08 * x_max
    for grp in groups_layout:
        if grp["y_sep"] is not None:
            fig.add_shape(
                type="line",
                x0=-x_max, x1=x_max,
                y0=grp["y_sep"], y1=grp["y_sep"],
                line=dict(color="#888888", width=0.7, dash="dash"),
                layer="below",
            )
        # Long "Additional indicators: ..." titles overrun rightward across
        # the plotted glyphs and the reference lines. Break them after the
        # colon so the qualifier drops to a second line, keeping the header
        # narrow and inside the left clear zone. Two-line headers use a
        # slightly smaller font and a small upward nudge so the block stays
        # clear of both the separator above and the top data row below.
        title_txt = grp["title"]
        if ": " in title_txt:
            head, qualifier = title_txt.split(": ", 1)
            title_html = f"<b>{head}:<br>{qualifier}</b>"
            title_size = 12
            title_y = grp["y_title"] + 0.12
        else:
            title_html = f"<b>{title_txt}</b>"
            title_size = 14
            title_y = grp["y_title"]
        fig.add_annotation(
            x=title_x, y=title_y,
            xref="x", yref="y",
            text=title_html,
            showarrow=False, xanchor="left", yanchor="middle",
            font=dict(size=title_size, color="#1f1f1f",
                      family="Arial, Helvetica, sans-serif"),
        )

    # Vertical reference lines — span the row range (incl. gaps) but stop
    # short of the topmost group title.
    ref_y1 = y_top_first + 0.6
    fig.add_shape(type="line", x0=0, x1=0,
                  y0=y_axis_bottom, y1=ref_y1,
                  line=dict(color="black", width=0.5))
    for x in (-1.0, 1.0):
        fig.add_shape(type="line", x0=x, x1=x,
                      y0=y_axis_bottom, y1=ref_y1,
                      line=dict(color="#2a7a1f", width=1.0, dash="dash"))

    fig.update_xaxes(range=[-x_max, x_max * 1.20],
                     title="Indicator value",
                     showgrid=False, zeroline=False)
    fig.update_yaxes(
        tickmode="array",
        tickvals=y_positions,
        ticktext=[r[0] for r in rows],
        showgrid=False, zeroline=False, range=[y_axis_bottom, y_axis_top],
    )

    # Figure height scales on layout units (rows + inter-group gaps + a
    # bit of headroom for the topmost title) rather than rows alone.
    n_gaps = max(0, len(_TS_REPORT_GROUPS) - 1)
    layout_units = n_rows + n_gaps + 1
    fig.update_layout(
        title=f"Temporal–Spatial Report — {pollutant} {year} | uncertainty: {uncertainty_def.upper()}",
        width=1100, height=max(500, 32 * layout_units + 120),
        margin=dict(l=120, r=80, t=70, b=60),
        template="plotly_white", showlegend=mixed,
        font=dict(family="Arial, Helvetica, sans-serif", size=14),
    )

    # Legend dummies in mixed mode (so the colour key is visible).
    if mixed:
        for mtype in ("fixed", "indicative"):
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(color=_PL_MTYPE_COLOURS[mtype], size=10,
                            symbol="square"),
                name=mtype, showlegend=True,
            ))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color="black", width=2.5),
            name="pooled p90", showlegend=True,
        ))
        fig.update_layout(
            legend=dict(orientation="h", x=0.5, y=-0.08, xanchor="center"),
            margin=dict(l=120, r=80, t=70, b=110),
        )

    return fig
