"""
Per-station observation CSV reader (Tech Spec §4.2).

Each station has a CSV under ``obs_dir/<StationName>.csv`` with header:

    year;month;day;hour;<pollutant>;...;

Missing value is -999. The station file's local times are converted to
UTC using the GMT lag from startup.ini, then reindexed onto a continuous
hourly UTC timeline for the calendar year.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd

from fmm_assess.io_startup import Station


logger = logging.getLogger(__name__)


def _utc_hourly_index(year: int) -> pd.DatetimeIndex:
    """Continuous hourly UTC index for a full calendar year."""
    start = pd.Timestamp(year=year, month=1, day=1, hour=0, tz="UTC")
    end = pd.Timestamp(year=year, month=12, day=31, hour=23, tz="UTC")
    return pd.date_range(start, end, freq="h")


def _read_station_csv(path: Path, pollutant: str, gmt_lag: int) -> pd.Series:
    """Read a single station CSV; return a UTC-indexed hourly Series."""
    df = pd.read_csv(path, sep=";")
    # Tolerate a trailing empty column due to trailing ';'
    df = df.dropna(axis=1, how="all")
    cols_lower = {c.lower(): c for c in df.columns}
    needed = ["year", "month", "day", "hour"]
    for k in needed:
        if k not in cols_lower:
            raise ValueError(f"{path}: missing column '{k}' (found {list(df.columns)})")
    # Find the pollutant column case-insensitively.
    poll = pollutant.upper()
    poll_col = None
    for c in df.columns:
        if c.upper() == poll:
            poll_col = c
            break
    if poll_col is None:
        raise ValueError(f"{path}: no column for pollutant '{poll}'")

    y = df[cols_lower["year"]].astype(int).to_numpy()
    m = df[cols_lower["month"]].astype(int).to_numpy()
    d = df[cols_lower["day"]].astype(int).to_numpy()
    h = df[cols_lower["hour"]].astype(int).to_numpy()
    vals = df[poll_col].astype(float).to_numpy()
    vals = np.where(vals == -999, np.nan, vals)

    # Build local-time timestamps then shift to UTC.
    local = pd.to_datetime({"year": y, "month": m, "day": d, "hour": h})
    utc = local - pd.Timedelta(hours=gmt_lag)
    utc = utc.dt.tz_localize("UTC")
    s = pd.Series(vals, index=pd.DatetimeIndex(utc))
    # Duplicates (DST or sloppy data) → keep first.
    s = s[~s.index.duplicated(keep="first")]
    return s


def load_dir(
    obs_dir: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Load observations for every station in ``stations``.

    The ``obs_dir`` argument is dispatched on its type, mirroring
    :func:`fmm_assess.io_model.load_model`:

    * a **directory** of per-station CSVs (one file per station, named
      after the Station Name or Code) → CSV path (legacy default);
    * a **NetCDF** file (``.cdf`` / ``.nc`` / ``.nc4``) holding one
      variable per station, dims ``(T, V)`` → NetCDF path (same layout
      DeltaTool uses for model outputs).

    Returns a wide DataFrame indexed by UTC hourly DatetimeIndex (one
    full calendar year), columns = station code (NOT name).
    """
    p = Path(obs_dir)
    if p.is_dir():
        return _load_csv_dir(p, stations, pollutant, year)
    if p.suffix.lower() in (".cdf", ".nc", ".nc4"):
        # Reuse the model NetCDF reader — the layout is identical and the
        # local-time → UTC handling is the same. Imported lazily to avoid
        # an io_obs ↔ io_model circular import at module load time.
        from fmm_assess.io_model import _load_netcdf
        return _load_netcdf(p, stations, pollutant, year)
    raise ValueError(
        f"Cannot infer obs layout for {p}: not a directory and not NetCDF."
    )


def _load_csv_dir(
    obs_dir: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Read a directory of per-station observation CSVs."""
    idx = _utc_hourly_index(year)
    out = pd.DataFrame(index=idx, columns=list(stations.keys()), dtype=float)

    missing: list[str] = []
    for code, st in stations.items():
        # The file naming convention in the spec/README is by Station Name.
        candidates = [obs_dir / f"{st.name}.csv", obs_dir / f"{code}.csv"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            missing.append(st.name)
            continue
        try:
            s = _read_station_csv(path, pollutant, st.gmt_lag)
        except Exception as exc:
            logger.warning("obs station %s (%s): %s", code, st.name, exc)
            continue
        out[code] = s.reindex(idx)

    if missing:
        logger.warning("obs CSV missing for %d stations: %s", len(missing),
                       ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
    return out
