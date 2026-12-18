"""
Data-capture filtering (Tech Spec §6.3).

A station is dropped for an aggregation if the fraction of paired valid
(obs, model) timesteps is below ``min_data_capture`` (default 0.75).
The fraction is computed on the **paired** series — NaN in either side
disqualifies that timestep.
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def rule_75(
    obs: pd.DataFrame,
    mod: pd.DataFrame,
    min_data_capture: float = 0.75,
) -> Dict[str, float]:
    """
    Compute paired data-capture fraction per station.

    Returns ``{station_code: fraction_valid}``. Caller decides which to drop.
    """
    common = [c for c in obs.columns if c in mod.columns]
    out: Dict[str, float] = {}
    for c in common:
        o = obs[c].to_numpy(dtype=float)
        m = mod[c].to_numpy(dtype=float)
        n_total = len(o)
        if n_total == 0:
            out[c] = 0.0
            continue
        n_paired = int((~np.isnan(o) & ~np.isnan(m)).sum())
        out[c] = n_paired / n_total
    return out


def stations_meeting_capture(
    obs: pd.DataFrame,
    mod: pd.DataFrame,
    min_data_capture: float = 0.75,
) -> list[str]:
    """Return the list of station codes that pass the 75 % rule."""
    fracs = rule_75(obs, mod, min_data_capture)
    keep = [c for c, f in fracs.items() if f >= min_data_capture]
    dropped = [(c, f) for c, f in fracs.items() if f < min_data_capture]
    if dropped:
        logger.warning(
            "rule_75: dropped %d stations below %.0f%% capture: %s",
            len(dropped), 100 * min_data_capture,
            ", ".join(f"{c}({100*f:.0f}%)" for c, f in dropped[:5])
            + (" ..." if len(dropped) > 5 else "")
        )
    return keep
