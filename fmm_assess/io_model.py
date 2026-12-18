"""
Model-results reader (Tech Spec §4.3).

Two input formats auto-detected by extension:

* NetCDF (.cdf / .nc): DeltaTool layout. One variable per station,
  dimensions (T, V) where T is the number of hours in the year and V is
  the *species* axis. The order of species along V is given by the
  case-sensitive ``Parameters`` global attribute (see ``_parse_parameters``);
  V is NOT a vertical level. Variable names match either Station Name or
  Station Code.
* Directory of per-station CSVs: same layout as observations
  (year;month;day;hour;<pollutant>;...;), one file per station.

Either way, the model series is local-time (per the station's GMT lag)
unless the NetCDF carries a UTC convention attribute; we conservatively
treat both as local-time and shift to UTC using the station's gmt_lag.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Mapping, Optional

import numpy as np
import pandas as pd

from fmm_assess.io_startup import Station
from fmm_assess.io_obs import _utc_hourly_index, _read_station_csv


logger = logging.getLogger(__name__)


def _is_netcdf(path: Path) -> bool:
    return path.suffix.lower() in (".cdf", ".nc", ".nc4")


# --------------------------------------------------------------------------- #
# 'Parameters' global attribute -> ordered species list -> V-axis index
# --------------------------------------------------------------------------- #
# Groups of species names that denote the same pollutant under different
# spellings. Compared after normalisation (uppercase, alphanumerics only).
_SPECIES_ALIASES = (
    frozenset({"BENZENE", "C6H6"}),
)


def _decode_parameters_attr(value: object) -> str:
    """Decode the NetCDF global attribute ``Parameters`` to a plain string.

    DeltaTool writes ``Parameters`` as a byte/char array. Depending on the
    netCDF4 build it surfaces as ``str``, ``bytes``, or a numpy array of
    chars or integer byte-codes; normalise all of these to one string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("latin-1", errors="ignore")
    if isinstance(value, np.ndarray):
        kind = value.dtype.kind
        if kind in ("S", "a"):          # char / byte-string array
            joined = b"".join(
                bytes(x) for x in np.asarray(value).ravel().astype("S").tolist()
            )
            return joined.decode("latin-1", errors="ignore")
        if kind == "U":                 # unicode-string array
            return " ".join(str(x) for x in value.ravel().tolist())
        if kind in ("i", "u"):          # array of integer byte-codes
            return value.astype("uint8").tobytes().decode("latin-1", errors="ignore")
        return value.tobytes().decode("latin-1", errors="ignore")
    if isinstance(value, (list, tuple)):
        return " ".join(str(x) for x in value)
    return str(value)


def _parse_parameters(nc) -> Optional[List[str]]:
    """Ordered species list from the case-sensitive ``Parameters`` global
    attribute, or ``None`` if the attribute is absent.

    Species names are delimited by whitespace / comma / semicolon and may be
    null- or space-padded (IDL fixed-width char arrays), so we split on any
    run of those characters after stripping NULs.
    """
    if "Parameters" not in nc.ncattrs():
        return None
    raw = _decode_parameters_attr(nc.getncattr("Parameters"))
    tokens = re.split(r"[\s,;]+", raw.replace("\x00", " ").strip())
    species = [t for t in (tok.strip() for tok in tokens) if t]
    return species or None


def _norm_species(name: str) -> str:
    """Normalise a species/pollutant name for matching (e.g. PM2.5 -> PM25)."""
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _species_to_index(species: List[str], pollutant: str) -> Optional[int]:
    """Index along the V axis whose species matches ``pollutant`` (or None)."""
    norm = [_norm_species(s) for s in species]
    target = _norm_species(pollutant)
    if target in norm:
        return norm.index(target)
    for group in _SPECIES_ALIASES:
        if target in group:
            for i, n in enumerate(norm):
                if n in group:
                    return i
    return None


def _select_species_series(
    arr: np.ndarray,
    v_index: Optional[int],
    n_species: Optional[int],
    var_name: str,
    path: Path,
) -> np.ndarray:
    """Reduce a per-station NetCDF array to a 1-D time series.

    The DeltaTool layout is (T, V) with V the species axis. We select the
    column resolved from the ``Parameters`` attribute. If V is genuinely a
    singleton (one species), it is squeezed unambiguously. A multi-species
    array with no resolvable index is an error rather than a silent ``[:, 0]``.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Orient so the species axis is axis 1 (handles a transposed file).
        if (
            n_species is not None
            and arr.shape[1] != n_species
            and arr.shape[0] == n_species
        ):
            arr = arr.T
        if v_index is not None:
            if v_index >= arr.shape[1]:
                raise ValueError(
                    f"NetCDF variable {var_name!r} in {path}: species index "
                    f"{v_index} out of range for V-axis of length {arr.shape[1]}."
                )
            return arr[:, v_index]
        if arr.shape[1] == 1:
            return arr[:, 0]
        raise ValueError(
            f"NetCDF variable {var_name!r} in {path} has {arr.shape[1]} species "
            f"columns but the 'Parameters' global attribute could not be used "
            f"to select one. Add/repair the case-sensitive 'Parameters' attribute."
        )
    # ndim > 2: drop singleton dims and retry, else give up explicitly.
    squeezed = np.squeeze(arr)
    if squeezed.ndim < arr.ndim:
        return _select_species_series(squeezed, v_index, n_species, var_name, path)
    raise ValueError(
        f"Unexpected NetCDF array shape {arr.shape} for variable "
        f"{var_name!r} in {path}."
    )


def _load_netcdf(
    path: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Read DeltaTool-style NetCDF: one variable per station, dims (T, V).

    The V (second) axis is a *species* axis; its order is given by the
    case-sensitive ``Parameters`` global attribute. The column matching
    ``pollutant`` is selected, instead of blindly taking ``[:, 0]``.
    """
    try:
        import netCDF4  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read NetCDF model files. "
            "Install with: pip install netCDF4"
        ) from exc

    idx = _utc_hourly_index(year)
    out = pd.DataFrame(index=idx, columns=list(stations.keys()), dtype=float)

    with netCDF4.Dataset(path, "r") as nc:
        var_names = list(nc.variables.keys())
        var_upper = {v.upper(): v for v in var_names}

        # Resolve the requested pollutant to its V-axis index once, from the
        # case-sensitive 'Parameters' global attribute (same for all stations).
        species = _parse_parameters(nc)
        v_index = _species_to_index(species, pollutant) if species else None
        if species is not None and v_index is None:
            raise ValueError(
                f"Pollutant {pollutant!r} not found in NetCDF 'Parameters' "
                f"species list {species} for file {path}."
            )
        if species is None:
            logger.warning(
                "NetCDF %s has no 'Parameters' global attribute; cannot map "
                "pollutant %s to a species column. Single-species files will "
                "still load; multi-species files will raise.", path, pollutant
            )
        n_species = len(species) if species else None

        for code, st in stations.items():
            # Try Station Name first, then Code.
            picked = None
            for key in (st.name, code, st.abbreviation):
                if key is None:
                    continue
                if key.upper() in var_upper:
                    picked = var_upper[key.upper()]
                    break
            if picked is None:
                continue
            raw = nc.variables[picked][:]
            arr = _select_species_series(raw, v_index, n_species, picked, path)
            # Replace -999 fills.
            arr = np.where(arr == -999, np.nan, arr)
            n_expected = len(idx)
            if arr.size < n_expected:
                # Pad with NaN; if more, truncate (sloppy files).
                padded = np.full(n_expected, np.nan, dtype=float)
                padded[: arr.size] = arr
                arr = padded
            elif arr.size > n_expected:
                arr = arr[:n_expected]

            # Build the local-time index, shift to UTC.
            local_idx = pd.date_range(
                start=pd.Timestamp(year=year, month=1, day=1, hour=0),
                periods=n_expected,
                freq="h",
            )
            utc_idx = (local_idx - pd.Timedelta(hours=st.gmt_lag)).tz_localize("UTC")
            s = pd.Series(arr, index=utc_idx)
            s = s[~s.index.duplicated(keep="first")]
            out[code] = s.reindex(idx)
    return out


def _load_csv_dir(
    model_dir: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Read a directory of per-station model CSVs (obs-like layout)."""
    idx = _utc_hourly_index(year)
    out = pd.DataFrame(index=idx, columns=list(stations.keys()), dtype=float)
    missing: list[str] = []
    for code, st in stations.items():
        candidates = [model_dir / f"{st.name}.csv", model_dir / f"{code}.csv"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            missing.append(st.name)
            continue
        try:
            s = _read_station_csv(path, pollutant, st.gmt_lag)
        except Exception as exc:
            logger.warning("model station %s (%s): %s", code, st.name, exc)
            continue
        out[code] = s.reindex(idx)
    if missing:
        logger.warning("model CSV missing for %d stations: %s", len(missing),
                       ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
    return out


def load_model(
    path: Path,
    stations: Mapping[str, Station],
    pollutant: str,
    year: int,
) -> pd.DataFrame:
    """Auto-dispatch on path type (file vs directory, NetCDF vs CSV dir)."""
    p = Path(path)
    if p.is_dir():
        return _load_csv_dir(p, stations, pollutant, year)
    if _is_netcdf(p):
        return _load_netcdf(p, stations, pollutant, year)
    raise ValueError(f"Cannot infer model layout for {p}: not a directory and not NetCDF.")
