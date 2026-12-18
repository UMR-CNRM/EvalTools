"""
Reader for the DeltaTool startup.ini file.

Format (Tech Spec §4.1):

    [MODEL]
    2005
    hour
    urban

    [PARAMETERS]
    NO2;GAS;ugm-3
    O3;GAS;ugm-3
    ...

    [MONITORING]
    Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;GMTLag;Region;Station Type;Area Type;Siting;listOfvariables[;MeasurementType]
    803620;MODENA_XX_SETTEMBRE;MXXS;30;10.9292;44.6431;GMT+1;EMR;background;urban;plane;NO2*NOx*O3*PM10*;fixed
    ...

The semicolon is the field separator. listOfvariables is *-separated.
Lines beginning with `;` are treated as comments.

The optional 13th column ``MeasurementType`` is ``fixed`` or
``indicative`` (case-insensitive). When omitted the per-station type
falls back to ``RunConfig.measurement_type`` (default ``fixed``), so
existing 12-column startup.ini files keep producing bit-identical
results.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class Station:
    code: str
    name: str
    abbreviation: str
    altitude: float
    lon: float
    lat: float
    gmt_lag: int          # signed hours, e.g. GMT+1 -> +1, GMT-5 -> -5
    region: str
    station_type: str     # background / traffic / industrial
    area_type: str        # urban / suburban / rural
    siting: str
    variables: List[str]  # e.g. ['NO2','NOx','O3','PM10']
    measurement_type: str = ""   # 'fixed' | 'indicative' — per-station
                                 # measurement category, drives U(O) lookup in
                                 # uncertainty.load_uncertainty. The empty
                                 # string is the "unspecified" sentinel: when
                                 # the optional 13th column is missing from
                                 # the startup.ini row, the run default
                                 # (RunConfig.measurement_type) is filled in
                                 # by the pipeline via apply_run_default_type.
                                 # This preserves bit-identical behaviour for
                                 # legacy 12-column files.


@dataclass
class Parameter:
    code: str             # NO2, O3, PM10, PM25
    type: str             # GAS / PM
    unit: str             # ugm-3


@dataclass
class Startup:
    year: int
    frequency: str        # 'hour' | 'day' | 'year'
    scale: str            # 'urban' | 'rural' | 'regional'
    parameters: Dict[str, Parameter]
    stations: Dict[str, Station]


def _parse_gmtlag(s: str) -> int:
    """Parse 'GMT+1' / 'UTC+1' / 'GMT-5' / 'GMT0' into signed integer hours.

    Both the 'GMT' and 'UTC' prefixes are accepted (some startup.ini files
    write the offset as e.g. 'UTC+1'); they denote the same signed lag.
    """
    s = s.strip().upper().replace("GMT", "").replace("UTC", "").strip()
    if s in ("", "0", "+0", "-0"):
        return 0
    return int(s)


def load_startup(path: str | Path) -> Startup:
    """Load and parse a startup.ini file. Falls back from UTF-8 to CP1252."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = p.read_text(encoding="cp1252")

    section: str | None = None
    model_lines: List[str] = []
    param_lines: List[str] = []
    monitor_lines: List[str] = []

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(";"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].upper()
            continue
        if section == "MODEL":
            model_lines.append(stripped)
        elif section == "PARAMETERS":
            param_lines.append(stripped)
        elif section == "MONITORING":
            monitor_lines.append(stripped)

    if len(model_lines) < 3:
        raise ValueError(
            f"{p}: [MODEL] section needs Year, frequency, Scale "
            f"(got {len(model_lines)} lines)"
        )
    year = int(model_lines[0])
    frequency = model_lines[1].lower()
    scale = model_lines[2].lower()

    parameters: Dict[str, Parameter] = {}
    for ln in param_lines:
        parts = [t.strip() for t in ln.split(";") if t.strip()]
        if len(parts) < 3:
            continue
        code, ptype, unit = parts[0], parts[1], parts[2]
        parameters[code] = Parameter(code=code, type=ptype, unit=unit)

    stations: Dict[str, Station] = {}
    for ln in monitor_lines:
        if ln.lower().startswith("station code"):
            continue
        parts = [t.strip() for t in ln.split(";")]
        if len(parts) < 12:
            continue
        try:
            code = parts[0]
            name = parts[1]
            abbrev = parts[2]
            altitude = float(parts[3]) if parts[3] else 0.0
            lon = float(parts[4])
            lat = float(parts[5])
            gmt_lag = _parse_gmtlag(parts[6])
            region = parts[7]
            stype = parts[8].lower()
            atype = parts[9].lower()
            siting = parts[10]
            varlist = [v for v in parts[11].split("*") if v]
            # Optional 13th column: measurement type ('fixed' | 'indicative').
            # An empty string here means "not specified" — the pipeline will
            # later fill in the run-level default. We normalise case so the
            # downstream comparison against the 'type' column of the params
            # CSV (which is lowercase) is unambiguous.
            mtype_raw = parts[12] if len(parts) > 12 else ""
            mtype = mtype_raw.strip().lower()
            if mtype not in ("", "fixed", "indicative"):
                # Unknown value: treat as unspecified and warn via the dataclass
                # default. Loud failure would break legacy files that happen to
                # have a trailing semicolon or stray text in this column.
                mtype = ""
        except (ValueError, IndexError):
            continue
        stations[code] = Station(
            code=code, name=name, abbreviation=abbrev, altitude=altitude,
            lon=lon, lat=lat, gmt_lag=gmt_lag, region=region,
            station_type=stype, area_type=atype, siting=siting, variables=varlist,
            measurement_type=mtype,
        )

    return Startup(year=year, frequency=frequency, scale=scale,
                   parameters=parameters, stations=stations)


def filter_stations(
    startup: Startup,
    pollutant: str,
    include_station_types: List[str],
    include_area_types: List[str],
) -> Dict[str, Station]:
    """Apply station-type / area-type / listOfvariables filters."""
    poll = pollutant.upper()
    out: Dict[str, Station] = {}
    for code, st in startup.stations.items():
        if st.station_type not in include_station_types:
            continue
        if st.area_type not in include_area_types:
            continue
        # listOfvariables is *-separated, case-insensitive match.
        if poll not in [v.upper() for v in st.variables]:
            continue
        out[code] = st
    return out


def apply_run_default_type(
    stations: Dict[str, Station],
    default_type: str,
) -> Dict[str, Station]:
    """Fill ``Station.measurement_type`` for any station that left it blank.

    The 13th column ``MeasurementType`` in startup.ini is optional. When
    absent for a given row, ``load_startup`` parses it as the empty
    string. This helper replaces those blanks with the run-level default
    (``RunConfig.measurement_type``), so the rest of the pipeline can
    treat ``Station.measurement_type`` as authoritative without ever
    consulting the run config again.

    Returns a NEW dict; the originals are not mutated (Station is a
    plain dataclass, not frozen, so we copy by recreation to keep this
    function explicitly non-destructive).
    """
    if default_type not in ("fixed", "indicative"):
        raise ValueError(
            f"apply_run_default_type: default_type must be 'fixed' or "
            f"'indicative', got {default_type!r}"
        )
    out: Dict[str, Station] = {}
    for code, st in stations.items():
        if st.measurement_type:
            out[code] = st
        else:
            out[code] = Station(
                code=st.code, name=st.name, abbreviation=st.abbreviation,
                altitude=st.altitude, lon=st.lon, lat=st.lat,
                gmt_lag=st.gmt_lag, region=st.region,
                station_type=st.station_type, area_type=st.area_type,
                siting=st.siting, variables=list(st.variables),
                measurement_type=default_type,
            )
    return out
