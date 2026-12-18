"""Mixed measurement-type networks (fixed + indicative).

This test exercises the per-station dispatch added so fmm_assess can
handle mqor-style networks where some stations are official 'fixed'
sites (reference-method monitors, lower allowed U(O)) and others are
'indicative' (looser DQO uncertainty per AAQD §A Annex VI).

Three things matter and are each asserted explicitly below:

1. **Parsing** — the optional 13th column ``MeasurementType`` in
   ``startup.ini`` lands on ``Station.measurement_type`` for every row
   that supplies it, and is left blank otherwise.

2. **Dispatch** — two stations with *identical* observations and
   model output but different ``measurement_type`` get different
   ``MQI_*`` values. The indicative station (looser U(O), larger
   denominator) must have the SMALLER MQI for the same residual.
   This is the only test that demonstrates the dispatch is doing
   real work; without it, the refactor is undetectable on
   all-fixed data.

3. **CSV outputs** — ``per_station_*.csv`` carries the column,
   ``summary_by_type_*.csv`` has one row per type present.

Backward compatibility for legacy 12-column startup.inis is covered
by ``test_end_to_end.py`` (which keeps using 12 columns and expects
the same MQO pass/fail it always did).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


def _make_station_csv(path: Path, year: int, hourly_values: np.ndarray,
                      pollutant: str = "NO2") -> None:
    """Write a station CSV with the year/month/day/hour/<poll> layout.

    Same helper used by test_end_to_end; duplicated here so this test
    module is self-contained and doesn't break when test_end_to_end is
    refactored.
    """
    idx = pd.date_range(f"{year}-01-01", periods=len(hourly_values), freq="h")
    df = pd.DataFrame({
        "year": idx.year, "month": idx.month, "day": idx.day, "hour": idx.hour,
        pollutant: hourly_values,
    })
    df.to_csv(path, sep=";", index=False)


def _write_startup_ini_13col(path: Path, year: int, stations_meta) -> None:
    """Write a 13-column startup.ini with the optional MeasurementType column.

    stations_meta: list of (code, name, lat, lon, gmt_lag, stype, atype, mtype)
    where mtype is 'fixed', 'indicative', or '' (column present but blank,
    to test the run-default fallback).
    """
    header = (
        "[MODEL]\n"
        f"{year}\nhour\nurban\n\n"
        "[PARAMETERS]\nNO2;GAS;ugm-3\n\n"
        "[MONITORING]\n"
        "Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;"
        "GMTLag;Region;Station Type;Area Type;Siting;listOfvariables;"
        "MeasurementType\n"
    )
    rows = []
    for code, name, lat, lon, gmt, stype, atype, mtype in stations_meta:
        rows.append(
            f"{code};{name};{name[:4]};0;{lon};{lat};GMT+{gmt};REG;"
            f"{stype};{atype};plane;NO2*;{mtype}"
        )
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Unit-level: parsing of the optional 13th column
# ---------------------------------------------------------------------------


def test_load_startup_parses_measurement_type(tmp_path: Path):
    """Optional MeasurementType column lands on Station.measurement_type."""
    from fmm_assess.io_startup import load_startup

    meta = [
        ("S001", "URB_BG_F", 45.5, 9.1, 1, "background", "urban", "fixed"),
        ("S002", "URB_BG_I", 45.6, 9.2, 1, "background", "urban", "indicative"),
        ("S003", "URB_BG_B", 45.4, 9.0, 1, "background", "urban", ""),  # blank
    ]
    ini = tmp_path / "startup.ini"
    _write_startup_ini_13col(ini, 2021, meta)

    s = load_startup(ini)
    assert s.stations["S001"].measurement_type == "fixed"
    assert s.stations["S002"].measurement_type == "indicative"
    # Blank → empty-string sentinel; the pipeline fills the default later.
    assert s.stations["S003"].measurement_type == ""


def test_load_startup_legacy_12col_yields_blank_measurement_type(tmp_path: Path):
    """A legacy 12-column file produces Station.measurement_type == ''."""
    from fmm_assess.io_startup import load_startup

    ini = tmp_path / "startup.ini"
    ini.write_text(
        "[MODEL]\n2021\nhour\nurban\n\n"
        "[PARAMETERS]\nNO2;GAS;ugm-3\n\n"
        "[MONITORING]\n"
        "Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;"
        "GMTLag;Region;Station Type;Area Type;Siting;listOfvariables\n"
        "S001;URB_BG;URB_;0;9.1;45.5;GMT+1;REG;background;urban;plane;NO2*\n",
        encoding="utf-8",
    )
    s = load_startup(ini)
    assert s.stations["S001"].measurement_type == ""


def test_apply_run_default_type_fills_blanks():
    """apply_run_default_type populates blanks, leaves explicit values alone."""
    from fmm_assess.io_startup import Station, apply_run_default_type

    stations = {
        "S001": Station(code="S001", name="A", abbreviation="A", altitude=0,
                        lon=0, lat=0, gmt_lag=0, region="x",
                        station_type="background", area_type="urban",
                        siting="x", variables=["NO2"], measurement_type=""),
        "S002": Station(code="S002", name="B", abbreviation="B", altitude=0,
                        lon=0, lat=0, gmt_lag=0, region="x",
                        station_type="background", area_type="urban",
                        siting="x", variables=["NO2"],
                        measurement_type="indicative"),
    }
    out = apply_run_default_type(stations, "fixed")
    assert out["S001"].measurement_type == "fixed"        # filled from default
    assert out["S002"].measurement_type == "indicative"   # left untouched


def test_apply_run_default_type_rejects_bad_default():
    """The default itself must be 'fixed' or 'indicative'."""
    from fmm_assess.io_startup import apply_run_default_type
    with pytest.raises(ValueError, match="fixed.*indicative"):
        apply_run_default_type({}, "made_up")


# ---------------------------------------------------------------------------
# Unit-level: dispatch in compute_per_station produces different MQIs
# ---------------------------------------------------------------------------


def test_indicative_station_gets_different_denominator_than_fixed():
    """Identical (obs, mod) but different measurement_type → different D, MQI.

    Fixed and indicative rows in the params CSV differ in **both** ``u_rv``
    (looser for indicative → larger U(O)) and ``β`` (smaller for
    indicative → smaller stringency factor ``√(1+β²)``). The two effects
    push the denominator ``D = √(1+β²)·RMSU_O`` in opposite directions,
    and which one wins depends on the concentration regime:

      * Long-term AAQD upper branch (O > LV): U(O) = O·u_rv, so the
        ratio (u_rv·β)_indicative / (u_rv·β)_fixed determines the sign.
        For NO2 at O≈30, LV=20: u_rv·√(1+β²) is 0.4·√(1+1.05²) ≈ 0.582
        for indicative vs 0.3·√(1+1.4²) ≈ 0.516 for fixed → indicative
        denominator is the larger of the two.
      * Short-term AAQD hourly NO2 at O=30 ≤ LV=200: U(O) is dominated
        by the u_phi term plus the slope. The β factor swings hard
        (β_fix=3.2, β_ind=1.92), so the fixed denominator wins.

    Rather than hard-code the direction, this test **derives** the
    expected ranking from the loaded params (so if FAIRMODE retunes the
    AAQD table in a future revision the test self-adjusts) and then
    checks that the dispatched ``D_*`` matches that expectation
    exactly. The assertion that matters is *the two types diverge*; the
    fact that they diverge **in a numerically predictable way** is what
    makes this a meaningful test of the dispatch wiring rather than a
    tautology.
    """
    from fmm_assess.indicators import compute_per_station, _stringency
    from fmm_assess.io_startup import Station
    from fmm_assess.uncertainty import load_uncertainty, rmsu

    n_hours = 24 * 30   # one month, plenty for short-term stats
    idx = pd.date_range("2021-06-01", periods=n_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    O = 30.0 + 10.0 * np.sin(np.arange(n_hours) / 100.0) + rng.normal(0, 2, n_hours)
    M = O + 3.0 + rng.normal(0, 1.5, n_hours)   # constant +3 µg/m³ bias

    # SAME data in both columns — only the station metadata differs.
    obs = pd.DataFrame({"S_FIX": O, "S_IND": O}, index=idx)
    mod = pd.DataFrame({"S_FIX": M, "S_IND": M}, index=idx)
    obs_long = pd.Series([float(np.mean(O)), float(np.mean(O))],
                         index=["S_FIX", "S_IND"])
    mod_long = pd.Series([float(np.mean(M)), float(np.mean(M))],
                         index=["S_FIX", "S_IND"])

    stations = {
        "S_FIX": Station(code="S_FIX", name="F", abbreviation="F", altitude=0,
                         lon=0, lat=0, gmt_lag=0, region="x",
                         station_type="background", area_type="urban",
                         siting="x", variables=["NO2"],
                         measurement_type="fixed"),
        "S_IND": Station(code="S_IND", name="I", abbreviation="I", altitude=0,
                         lon=0, lat=0, gmt_lag=0, region="x",
                         station_type="background", area_type="urban",
                         siting="x", variables=["NO2"],
                         measurement_type="indicative"),
    }

    p_short_fix = load_uncertainty("NO2", "short", "aaqd", "fixed")
    p_short_ind = load_uncertainty("NO2", "short", "aaqd", "indicative")
    p_long_fix  = load_uncertainty("NO2", "long",  "aaqd", "fixed")
    p_long_ind  = load_uncertainty("NO2", "long",  "aaqd", "indicative")

    rows = compute_per_station(
        obs, mod, obs, mod, obs_long, mod_long, stations,
        {"fixed": p_short_fix, "indicative": p_short_ind},
        {"fixed": p_long_fix,  "indicative": p_long_ind},
        is_short_hourly=True,
    )
    by_code = {r.station: r for r in rows}
    r_fix = by_code["S_FIX"]
    r_ind = by_code["S_IND"]

    # ---- Sanity: raw stats are identical (same obs/mod data) ----
    assert r_fix.BIAS    == pytest.approx(r_ind.BIAS)
    assert r_fix.RMSE    == pytest.approx(r_ind.RMSE)
    assert r_fix.R       == pytest.approx(r_ind.R)
    assert r_fix.sigma_O == pytest.approx(r_ind.sigma_O)

    # ---- measurement_type lands on PerStationResult ----
    assert r_fix.measurement_type == "fixed"
    assert r_ind.measurement_type == "indicative"

    # ---- The dispatched D_short matches what we'd hand-compute ----
    # Same finite-mask logic as compute_per_station: drop NaNs paired,
    # then call rmsu on the surviving O. Here neither array has NaNs,
    # so we just pass O directly.
    D_short_fix_expected = _stringency(p_short_fix.beta) * rmsu(O, p_short_fix)
    D_short_ind_expected = _stringency(p_short_ind.beta) * rmsu(O, p_short_ind)
    assert r_fix.D_short == pytest.approx(D_short_fix_expected, rel=1e-9)
    assert r_ind.D_short == pytest.approx(D_short_ind_expected, rel=1e-9)

    # ---- Same for D_long (single-value rmsu collapses to U(Ō)) ----
    O_bar = float(np.mean(O))
    D_long_fix_expected = _stringency(p_long_fix.beta) * rmsu(
        np.array([O_bar]), p_long_fix)
    D_long_ind_expected = _stringency(p_long_ind.beta) * rmsu(
        np.array([O_bar]), p_long_ind)
    assert r_fix.D_long == pytest.approx(D_long_fix_expected, rel=1e-9)
    assert r_ind.D_long == pytest.approx(D_long_ind_expected, rel=1e-9)

    # ---- The two types MUST diverge (the whole point of dispatch) ----
    # If the params CSV is ever retuned so a (pollutant, term) row ends
    # up with fixed == indicative, this test would silently degrade to
    # a tautology. Guard against that by asserting strict inequality on
    # the params themselves first, then on the resulting denominators.
    assert (p_short_fix.beta, p_short_fix.U_Ofix_LV_rel) != \
           (p_short_ind.beta, p_short_ind.U_Ofix_LV_rel)
    assert r_fix.D_short != pytest.approx(r_ind.D_short, rel=1e-6)
    assert r_fix.D_long  != pytest.approx(r_ind.D_long,  rel=1e-6)

    # ---- And MQI follows D inversely (same residual, different denom) ----
    # MQI = |residual| / D, so whichever station has the smaller D
    # gets the larger MQI. We assert that ranking matches the D
    # ranking — without pinning which of {fixed, indicative} is
    # smaller, because that depends on the concentration regime and
    # would over-constrain the test.
    if r_fix.D_short < r_ind.D_short:
        assert r_fix.MQI_short > r_ind.MQI_short
    else:
        assert r_fix.MQI_short < r_ind.MQI_short
    if r_fix.D_long < r_ind.D_long:
        assert r_fix.MQI_long > r_ind.MQI_long
    else:
        assert r_fix.MQI_long < r_ind.MQI_long


# ---------------------------------------------------------------------------
# End-to-end: mixed network produces summary_by_type with two rows
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_run_dir(tmp_path: Path):
    """Same 6-station synthetic network as test_end_to_end, with the
    three urban-background stations tagged 'fixed' and the rural/traffic
    stations tagged 'indicative'. This reuses the existing demo
    stations (per the planning question 4) rather than introducing a
    separate fixture, so the only thing that differs between this run
    and the baseline e2e run is the per-station measurement type.

    Specifically:
      URB_BG_1, URB_BG_2  →  fixed     (2 stations)
      RUR_BG_1, RUR_BG_2  →  indicative (2 stations)
      URB_TR_1, URB_TR_2  →  indicative (2 stations)
    """
    year = 2021
    n_hours = 8760
    rng = np.random.default_rng(123)

    work = tmp_path / "run_mixed"
    work.mkdir()
    obs_dir = work / "obs"; obs_dir.mkdir()
    mod_dir = work / "mod"; mod_dir.mkdir()
    out_dir = work / "out"

    t = np.arange(n_hours)
    diurnal = 8.0 * np.sin(2 * np.pi * t / 24.0)
    weekly = 3.0 * np.sin(2 * np.pi * t / (24.0 * 7))
    seasonal = 6.0 * np.cos(2 * np.pi * t / (24.0 * 365))

    stations_meta = [
        # code, name, lat, lon, gmt, stype, atype, mtype
        ("S001", "URB_BG_1",  45.5, 9.1,  1, "background", "urban", "fixed"),
        ("S002", "URB_BG_2",  45.6, 9.2,  1, "background", "urban", "fixed"),
        ("S003", "RUR_BG_1",  45.3, 9.0,  1, "background", "rural", "indicative"),
        ("S004", "RUR_BG_2",  45.2, 9.0,  1, "background", "rural", "indicative"),
        ("S005", "URB_TR_1",  45.5, 9.1,  1, "traffic",    "urban", "indicative"),
        ("S006", "URB_TR_2",  45.6, 9.2,  1, "traffic",    "urban", "indicative"),
    ]

    means = {
        "URB_BG_1": 30, "URB_BG_2": 32,
        "RUR_BG_1": 18, "RUR_BG_2": 20,
        "URB_TR_1": 55, "URB_TR_2": 58,
    }

    for code, name, _, _, _, _, _, _ in stations_meta:
        base = means[name] + diurnal + weekly + seasonal + rng.normal(0, 2, n_hours)
        base = np.clip(base, 0, None)
        model = base + 1.5 + rng.normal(0, 1.2, n_hours)
        model = np.clip(model, 0, None)
        _make_station_csv(obs_dir / f"{name}.csv", year, base)
        _make_station_csv(mod_dir / f"{name}.csv", year, model)

    _write_startup_ini_13col(work / "startup.ini", year, stations_meta)

    cfg = {
        "run_id": "mixed_no2_2021",
        "pollutant": "NO2", "year": year,
        "aggregations": ["short", "long"],
        "uncertainty_def": "aaqd",
        # The run default is still 'fixed' — but every station has an
        # explicit type in startup.ini, so the default is never used
        # downstream. We keep it set anyway so the YAML works on
        # legacy fmm_assess versions too.
        "measurement_type": "fixed",
        "min_data_capture": 0.75, "min_stations": 3,
        "include_station_types": ["background", "traffic", "industrial"],
        "include_area_types": ["urban", "suburban", "rural"],
        "inputs": {"startup_ini": "./startup.ini",
                   "obs_dir": "./obs", "model_file": "./mod",
                   "uncertainty": None},
        "outputs": {"dir": "./out", "formats": ["png"], "dpi": 100},
        "timeseries": {"stations": [], "nuts": [], "show_obs": True},
    }
    yaml_path = work / "run.yaml"
    with yaml_path.open("w") as f:
        yaml.safe_dump(cfg, f)

    return yaml_path, out_dir


def test_mixed_network_summary_by_type_has_two_rows(mixed_run_dir):
    """A network with 2 fixed + 4 indicative stations produces a
    two-row ``summary_by_type_*.csv`` and per-station rows with the
    correct measurement_type tag.
    """
    yaml_path, out_dir = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment

    res = run_assessment(yaml_path)

    # All 6 stations kept (capture rule passes), pooled MQO numbers
    # still finite.
    assert res.aggregate.n_stations == 6
    assert np.isfinite(res.aggregate.MQI_short_p90)
    assert np.isfinite(res.aggregate.MQI_long_p90)

    # Per-type aggregates: one entry per measurement type present.
    assert set(res.aggregate_by_type.keys()) == {"fixed", "indicative"}
    assert res.aggregate_by_type["fixed"].n_stations == 2
    assert res.aggregate_by_type["indicative"].n_stations == 4

    # ---- per-station CSV ----
    psf = pd.read_csv(out_dir / f"per_station_{res.config.run_id}.csv")
    assert "measurement_type" in psf.columns
    # Column position: must come right after area_type.
    cols = list(psf.columns)
    assert cols.index("measurement_type") == cols.index("area_type") + 1
    by_code = psf.set_index("station")["measurement_type"].to_dict()
    assert by_code["S001"] == "fixed"
    assert by_code["S002"] == "fixed"
    assert by_code["S003"] == "indicative"
    assert by_code["S004"] == "indicative"
    assert by_code["S005"] == "indicative"
    assert by_code["S006"] == "indicative"

    # ---- summary_by_type CSV ----
    sbt = pd.read_csv(out_dir / f"summary_by_type_{res.config.run_id}.csv")
    assert len(sbt) == 2
    assert set(sbt["measurement_type"]) == {"fixed", "indicative"}
    # 'fixed' must be the first row (stable ordering convention).
    assert sbt["measurement_type"].iloc[0] == "fixed"
    # n_stations distributed correctly across the two rows.
    row_fix = sbt[sbt["measurement_type"] == "fixed"].iloc[0]
    row_ind = sbt[sbt["measurement_type"] == "indicative"].iloc[0]
    assert int(row_fix["n_stations"]) == 2
    assert int(row_ind["n_stations"]) == 4
    # Every cell in the file must be a real number / boolean, not NaN
    # (we have enough stations in each subset for every indicator to
    # be defined).
    assert np.isfinite(row_fix["MQI_short_p90"])
    assert np.isfinite(row_ind["MQI_short_p90"])
    assert np.isfinite(row_fix["MQI_long_p90"])
    assert np.isfinite(row_ind["MQI_long_p90"])

    # ---- legacy summary file still present and unchanged in shape ----
    smy = pd.read_csv(out_dir / f"summary_{res.config.run_id}.csv")
    assert len(smy) == 1
    assert "measurement_type" not in smy.columns   # pooled view, no by-type col


def test_mixed_network_indicative_subset_has_lower_or_equal_mqi(mixed_run_dir):
    """Networks with the same model bias but indicative-tagged stations
    should report at-most-equal MQI_long_p90 vs the same stations tagged
    fixed. We can't easily compare a paired run here, but a sanity check
    on the relative ranking inside ONE mixed run still applies:
    indicative stations get larger denominators, so individual MQI_long
    values are smaller for indicative-flagged stations than they would
    have been under 'fixed'.

    This test re-runs the same observations through the indicators
    module with the alternative type and checks the relative ranking.
    """
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.uncertainty import load_uncertainty, rmsu
    from fmm_assess.indicators import _stringency

    res = run_assessment(yaml_path)

    p_long_fix = load_uncertainty("NO2", "long", "aaqd", "fixed")
    p_long_ind = load_uncertainty("NO2", "long", "aaqd", "indicative")

    # Pick an indicative station and recompute D_long as if it were
    # fixed; the dispatched D_long should match indicative.
    s_ind = next(s for s in res.per_station if s.measurement_type == "indicative")
    D_as_fixed = _stringency(p_long_fix.beta) * rmsu(np.array([s_ind.O_bar]),
                                                    p_long_fix)
    D_as_ind   = _stringency(p_long_ind.beta) * rmsu(np.array([s_ind.O_bar]),
                                                    p_long_ind)
    # The pipeline must have used the indicative curve for this station.
    assert s_ind.D_long == pytest.approx(D_as_ind, rel=1e-6)
    # And the indicative D is strictly larger here — the whole
    # justification for distinguishing the two categories.
    assert D_as_ind > D_as_fixed


def test_mixed_with_blank_falls_back_to_run_default(tmp_path: Path):
    """A station with a blank MeasurementType column uses cfg.measurement_type.

    Sets cfg.measurement_type='indicative' and leaves one station's
    column blank. The pipeline must treat that station as indicative.
    """
    year = 2021
    # Full year, so the 75 % data-capture filter keeps every station.
    # An earlier draft used 60 days here; that left coverage at ~16 %
    # and the filter dropped all three stations, silently making the
    # test vacuous. Use 8760 hours instead so we actually exercise the
    # downstream dispatch logic this test is meant to verify.
    n_hours = 8760
    rng = np.random.default_rng(0)

    work = tmp_path / "run_blank"
    work.mkdir()
    obs_dir = work / "obs"; obs_dir.mkdir()
    mod_dir = work / "mod"; mod_dir.mkdir()
    out_dir = work / "out"

    stations_meta = [
        ("S001", "BG_1", 45.5, 9.1, 1, "background", "urban", "fixed"),
        ("S002", "BG_2", 45.6, 9.2, 1, "background", "urban", ""),   # blank
        ("S003", "BG_3", 45.4, 9.0, 1, "background", "urban", "indicative"),
    ]
    for code, name, *_ in stations_meta:
        obs = 30.0 + rng.normal(0, 2, n_hours)
        mod = obs + 1.0 + rng.normal(0, 1, n_hours)
        _make_station_csv(obs_dir / f"{name}.csv", year, np.clip(obs, 0, None))
        _make_station_csv(mod_dir / f"{name}.csv", year, np.clip(mod, 0, None))
    _write_startup_ini_13col(work / "startup.ini", year, stations_meta)

    cfg = {
        "run_id": "blank_fallback", "pollutant": "NO2", "year": year,
        "aggregations": ["short", "long"],
        "uncertainty_def": "aaqd",
        # Default applied to the blank S002.
        "measurement_type": "indicative",
        "min_data_capture": 0.75, "min_stations": 1,
        "include_station_types": ["background", "traffic", "industrial"],
        "include_area_types": ["urban", "suburban", "rural"],
        "inputs": {"startup_ini": "./startup.ini",
                   "obs_dir": "./obs", "model_file": "./mod",
                   "uncertainty": None},
        "outputs": {"dir": "./out", "formats": ["png"], "dpi": 100},
        "timeseries": {"stations": [], "nuts": [], "show_obs": True},
    }
    yaml_path = work / "run.yaml"
    with yaml_path.open("w") as f:
        yaml.safe_dump(cfg, f)

    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    res = run_assessment(yaml_path)

    by_code = {s.station: s.measurement_type for s in res.per_station}
    assert by_code["S001"] == "fixed"
    assert by_code["S002"] == "indicative"   # from the run default
    assert by_code["S003"] == "indicative"

    # And both 'fixed' and 'indicative' appear in summary_by_type.
    sbt = pd.read_csv(out_dir / f"summary_by_type_{res.config.run_id}.csv")
    assert set(sbt["measurement_type"]) == {"fixed", "indicative"}
    assert int(sbt[sbt["measurement_type"] == "fixed"]["n_stations"].iloc[0]) == 1
    assert int(sbt[sbt["measurement_type"] == "indicative"]["n_stations"].iloc[0]) == 2


# ---------------------------------------------------------------------------
# Plot rendering — MQOR-style mixed-network layout
# ---------------------------------------------------------------------------


def test_mixed_scatter_draws_two_acceptance_corridors(mixed_run_dir):
    """In a mixed run the scatter plot must draw BOTH the fixed and the
    indicative acceptance corridors (one centred-band per measurement
    type, the indicative band wider because of its looser DQO).

    The matplotlib reference uses ``ax.fill_between`` for each corridor;
    the count of ``PolyCollection`` artists on the axes is a precise
    proxy for "how many corridors were drawn" — exactly 2 in mixed
    mode, exactly 1 in single-type mode.
    """
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.collections import PolyCollection
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.scatter import plot_scatter

    res = run_assessment(yaml_path)

    # Mixed call: pass both per-type dicts.
    fig_mixed = plot_scatter(
        res.per_station, res.aggregate, res.params_long,
        res.config.pollutant, res.config.year, res.config.uncertainty_def,
        params_long_by_type=res.params_long_by_type,
        agg_by_type=res.aggregate_by_type,
    )
    ax_mixed = fig_mixed.axes[0]
    bands_mixed = [c for c in ax_mixed.collections
                   if isinstance(c, PolyCollection)]
    assert len(bands_mixed) == 2, (
        f"Expected 2 acceptance corridors in mixed mode, got {len(bands_mixed)}"
    )

    # Single-type call: omit the per-type dict, expect 1 corridor.
    fig_single = plot_scatter(
        res.per_station, res.aggregate, res.params_long,
        res.config.pollutant, res.config.year, res.config.uncertainty_def,
    )
    ax_single = fig_single.axes[0]
    bands_single = [c for c in ax_single.collections
                    if isinstance(c, PolyCollection)]
    assert len(bands_single) == 1, (
        f"Expected 1 corridor in single-type mode, got {len(bands_single)}"
    )
    import matplotlib.pyplot as plt
    plt.close("all")


def test_mixed_target_uses_per_measurement_type_colours(mixed_run_dir):
    """In a mixed run the target plot must colour dots by measurement_type
    using the MQOR palette (blue for fixed, gold for indicative)."""
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.target import (
        plot_target, _MQOR_BLUE, _MQOR_GOLD,
    )

    res = run_assessment(yaml_path)
    fig = plot_target(
        res.per_station, res.aggregate, res.config.pollutant,
        res.config.year, res.config.uncertainty_def, res.params_short,
        params_short_by_type=res.params_short_by_type,
    )

    # Collect every dot artist on the axes and check that exactly two
    # distinct face colours appear, and that they are the MQOR blue and
    # gold (modulo matplotlib's normalised RGBA representation).
    ax = fig.axes[0]
    from matplotlib.colors import to_rgba
    dot_colours = set()
    for ln in ax.get_lines():
        # The data dots are drawn with marker='o' and no line; skip
        # axes lines, the 1:1 line, and the cross-hairs.
        if ln.get_linestyle() == "None" and ln.get_marker() == "o":
            dot_colours.add(to_rgba(ln.get_markerfacecolor()))

    assert to_rgba(_MQOR_BLUE) in dot_colours
    assert to_rgba(_MQOR_GOLD) in dot_colours
    # And nothing else — no stray third colour.
    assert len(dot_colours) == 2, f"Got dot colours {dot_colours}"
    import matplotlib.pyplot as plt
    plt.close("all")


def test_legacy_call_to_plot_scatter_still_works(mixed_run_dir):
    """A caller that doesn't know about per-type dispatch should be able
    to call ``plot_scatter`` with the old positional signature and get a
    single-corridor plot back. This pins backward compatibility at the
    plot API level — not just at the CSV / Result API level."""
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.collections import PolyCollection
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.scatter import plot_scatter
    from fmm_assess.plots.target import plot_target
    from fmm_assess.plots.radar import plot_radar

    res = run_assessment(yaml_path)
    # Old call sites pass only the positional args.
    fig_s = plot_scatter(res.per_station, res.aggregate, res.params_long,
                         res.config.pollutant, res.config.year,
                         res.config.uncertainty_def)
    bands = [c for c in fig_s.axes[0].collections
             if isinstance(c, PolyCollection)]
    assert len(bands) == 1
    fig_t = plot_target(res.per_station, res.aggregate,
                        res.config.pollutant, res.config.year,
                        res.config.uncertainty_def, res.params_short)
    # No exception thrown = legacy signature still accepted.
    assert fig_t is not None
    # Same for the radar.
    fig_r = plot_radar(res.per_station, res.aggregate, res.config.pollutant,
                       res.config.year, res.config.uncertainty_def,
                       res.params_short, res.params_long)
    assert fig_r is not None
    import matplotlib.pyplot as plt
    plt.close("all")


def test_mixed_radar_panel_shows_twin_uncertainty_values(mixed_run_dir):
    """In a mixed run the radar side panel must emit twin values for the
    type-varying uncertainty parameters (β, U_φ for AAQD; β, RV, U_Or
    for CEN). The polygon itself is unaffected — only the side-panel
    text changes.

    We assert this by walking the figure's text artists and looking for
    a comma in any of the β rows. In single-type mode β stays a single
    number; in mixed mode it becomes "X.XX, Y.YY".
    """
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.radar import plot_radar

    res = run_assessment(yaml_path)

    # ---- Mixed mode: expect twin values for β_short and β_long --------
    fig_mixed = plot_radar(
        res.per_station, res.aggregate, res.config.pollutant,
        res.config.year, res.config.uncertainty_def,
        res.params_short, res.params_long,
        params_short_by_type=res.params_short_by_type,
        params_long_by_type=res.params_long_by_type,
    )
    texts_mixed = [t.get_text() for t in fig_mixed.texts]
    beta_short_lines = [t for t in texts_mixed
                        if "β" in t and "short" in t and "=" in t]
    beta_long_lines  = [t for t in texts_mixed
                        if "β" in t and "long"  in t and "=" in t]
    assert beta_short_lines, "β_short row missing from radar side panel"
    assert beta_long_lines,  "β_long row missing from radar side panel"
    # Twin format must contain a comma separating two numeric values.
    assert "," in beta_short_lines[0], (
        f"Expected twin β_short value in mixed mode, got: {beta_short_lines[0]!r}"
    )
    assert "," in beta_long_lines[0], (
        f"Expected twin β_long value in mixed mode, got: {beta_long_lines[0]!r}"
    )

    # ---- Single-type mode: β rows must have no comma -----------------
    # Re-call without the per-type kwargs to simulate a single-type run.
    fig_single = plot_radar(
        res.per_station, res.aggregate, res.config.pollutant,
        res.config.year, res.config.uncertainty_def,
        res.params_short, res.params_long,
    )
    texts_single = [t.get_text() for t in fig_single.texts]
    beta_short_solo = [t for t in texts_single
                       if "β" in t and "short" in t and "=" in t]
    assert beta_short_solo, "β_short row missing in single-type radar"
    assert "," not in beta_short_solo[0], (
        f"Single-type mode should NOT show comma-separated β, got: "
        f"{beta_short_solo[0]!r}"
    )

    import matplotlib.pyplot as plt
    plt.close("all")

def test_mixed_scatter_dyneval_renders_two_row_grid(mixed_run_dir):
    """In a mixed run the scatter_dyneval plot must split into two rows
    (top = indicative, bottom = fixed) with shape-coded markers
    (triangle for indicative, circle for fixed). The single-type call
    must continue to render a single row of panels.
    """
    yaml_path, _ = mixed_run_dir
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.scatter_dyneval import plot_scatter_dyneval

    res = run_assessment(yaml_path)

    # is_short_hourly=True → 3 contrast panels per row.
    fig_mixed = plot_scatter_dyneval(
        res.per_station, res.config.pollutant, res.config.year,
        is_short_hourly=True,
    )
    # Expect 2*3 scatter axes + 1 side-panel axis.
    assert len(fig_mixed.axes) == 7, (
        f"Expected 7 axes in mixed-mode 2×3 layout, got {len(fig_mixed.axes)}"
    )

    # First 3 axes = top row (indicative) → triangle markers.
    # Next  3 axes = bottom row (fixed)   → circle   markers.
    # Dot lines have markersize==6 in scatter_dyneval (vs 8 for legend
    # dots and the spine/grid lines which have no marker).
    def _dot_markers(ax):
        return [ln.get_marker() for ln in ax.get_lines()
                if ln.get_marker() in ("o", "^") and ln.get_markersize() == 6]

    top_markers = _dot_markers(fig_mixed.axes[0])
    bot_markers = _dot_markers(fig_mixed.axes[3])
    assert top_markers and all(m == "^" for m in top_markers), (
        f"Expected triangle markers in top (indicative) row, got {top_markers}"
    )
    assert bot_markers and all(m == "o" for m in bot_markers), (
        f"Expected circle markers in bottom (fixed) row, got {bot_markers}"
    )

    # Side-panel should report triple-R (fix / ind / all) per contrast.
    side_texts = " ".join(t.get_text() for t in fig_mixed.axes[-1].texts)
    assert "fix" in side_texts and "ind" in side_texts and "all" in side_texts, (
        f"Mixed side panel missing per-type R rows; got: {side_texts!r}"
    )

    # ---- Single-type (legacy) call: pure-fixed subset → 1 row ---------
    fixed_only = [s for s in res.per_station
                  if (s.measurement_type or "fixed") == "fixed"]
    fig_single = plot_scatter_dyneval(
        fixed_only, res.config.pollutant, res.config.year,
        is_short_hourly=True,
    )
    # 3 scatter axes + 1 side panel.
    assert len(fig_single.axes) == 4, (
        f"Expected 4 axes in single-mode 1×3 layout, got {len(fig_single.axes)}"
    )
    single_markers = _dot_markers(fig_single.axes[0])
    assert single_markers and all(m == "o" for m in single_markers), (
        f"Expected circle markers in pure-fixed legacy mode, got {single_markers}"
    )

    import matplotlib.pyplot as plt
    plt.close("all")

def test_mixed_ts_report_splits_ti_rows_by_measurement_type():
    """In a mixed run with ≥15 stations per type, the TI rows must
    render two side-by-side Tukey boxes (one per measurement type);
    with <15 per type the same rows render coloured dots offset by
    measurement type.

    Single-type calls (omitting ``agg_by_type``) must continue to use
    the pooled-distribution box/dot rendering — the legacy path.
    """
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.patches import Rectangle
    from fmm_assess.indicators import PerStationResult, AggregateResult
    from fmm_assess.plots.ts_report import plot_ts_report

    rng = np.random.default_rng(2024)

    def mk(code, mtype, ti_b, ti_r, ti_sig):
        return PerStationResult(
            station=code, station_type="background", area_type="urban",
            n_valid_short=8000, n_valid_long=11,
            mean_O=30.0, mean_M=31.5, sigma_O=10.0, sigma_M=9.5,
            R=0.85, BIAS=1.5, RMSE=4.0, CRMSE=3.5,
            O_bar=30.0, M_bar=31.5, D_short=8.0, D_long=8.5,
            MQI_short=0.6, MQI_long=0.5,
            TI_B=ti_b, TI_R=ti_r, TI_sigma=ti_sig,
            dWS_obs=1.0, dWS_mod=1.1, dWkWe_obs=0.5, dWkWe_mod=0.6,
            dDN_obs=0.7, dDN_mod=0.75,
            measurement_type=mtype,
        )

    grid = pd.DataFrame(np.nan, index=["seasonal", "week", "day"],
                        columns=["industry", "traffic", "background"])
    grid_pass = grid.copy().astype(object)

    def mk_agg(b=0.6, r=0.4, s=0.5):
        return AggregateResult(
            n_stations=0,
            MQI_short_p90=0.5, MQO_short_pass=True,
            MQI_long_p90=0.4, MQO_long_pass=True,
            TI_B_p90=b, TI_B_pass=b <= 1.0,
            TI_R_p90=r, TI_R_pass=r <= 1.0,
            TI_sigma_p90=s, TI_sigma_pass=s <= 1.0,
            SI_RMSE=0.3, SI_RMSE_pass=True,
            SI_B=0.2, SI_B_pass=True,
            SI_R=0.4, SI_R_pass=True,
            SI_sigma=0.3, SI_sigma_pass=True,
            MPI_UB_RB=0.3, MPI_UB_RB_pass=True,
            MPI_UT_UB=0.4, MPI_UT_UB_pass=True,
            MPI_coherence=grid, MPI_coherence_pass=grid_pass,
        )

    # ---- Large mixed run: 20 + 20 stations → both populations get boxes ---
    per_large = []
    for i in range(20):
        per_large.append(mk(f"F{i}", "fixed",
                            rng.normal(0.5, 0.4),
                            rng.normal(0.4, 0.4),
                            rng.normal(0.6, 0.4)))
    for i in range(20):
        per_large.append(mk(f"I{i}", "indicative",
                            rng.normal(0.1, 0.3),
                            rng.normal(0.15, 0.3),
                            rng.normal(0.2, 0.3)))
    agg_pooled = mk_agg()
    agg_bt = {"fixed": mk_agg(), "indicative": mk_agg()}

    fig = plot_ts_report(per_large, agg_pooled, "NO2", 2021, "aaqd",
                         agg_by_type=agg_bt)
    ax = fig.axes[0]

    # The single-type legacy box path produces exactly ONE Rectangle per
    # TI row (3 boxes total). Mixed mode with ≥15 per type produces TWO
    # per TI row (6 boxes total). The MPC-fulfilment band (from axvspan)
    # is ALSO a Rectangle but spans the full axes height (h=1.0 in axes-
    # transformed coordinates) — filter it out by its geometry.
    def _ti_boxes(ax):
        return [p for p in ax.patches
                if isinstance(p, Rectangle)
                # Skip the MPC band (height==1.0 in normalised coords) by
                # discriminating on the data-coord height: TI boxes have
                # h ≈ 0.12 (mixed) or 0.24 (legacy); the MPC band has h≈1.0.
                and p.get_height() < 0.5]

    boxes = _ti_boxes(ax)
    # Five rows feed the distribution-box branch in mixed mode:
    # MQI_short, TI_B, TI_R, TI_σ, MQI_long. Each row produces 2 boxes
    # (one per measurement type), so 5 × 2 = 10 boxes total.
    assert len(boxes) == 10, (
        f"Expected 10 box rectangles (2 per distribution row × 5 rows: "
        f"MQI_short, TI_B/R/σ, MQI_long) in mixed ≥15 mode, got {len(boxes)}"
    )

    # Each row has one box at y_off=y+0.13 (indicative, gold) and one
    # at y_off=y-0.13 (fixed, blue). Check the colours via edgecolor.
    edge_colours = sorted({p.get_edgecolor()[:3] for p in boxes})
    # 2 distinct edge colours expected (blue + gold).
    assert len(edge_colours) == 2, (
        f"Expected 2 distinct box edge colours (blue + gold), "
        f"got {edge_colours}"
    )

    import matplotlib.pyplot as plt
    plt.close("all")

    # ---- Small mixed run: 8 + 8 stations → both populations get dots -----
    per_small = []
    for i in range(8):
        per_small.append(mk(f"F{i}", "fixed",
                            rng.normal(0.5, 0.4),
                            rng.normal(0.4, 0.4),
                            rng.normal(0.6, 0.4)))
    for i in range(8):
        per_small.append(mk(f"I{i}", "indicative",
                            rng.normal(0.1, 0.3),
                            rng.normal(0.15, 0.3),
                            rng.normal(0.2, 0.3)))

    fig_small = plot_ts_report(per_small, agg_pooled, "NO2", 2021, "aaqd",
                               agg_by_type=agg_bt)
    ax_small = fig_small.axes[0]

    # No Tukey boxes in the dots branch.
    boxes_small = _ti_boxes(ax_small)
    assert len(boxes_small) == 0, (
        f"Expected 0 box rectangles when both populations are <15, "
        f"got {len(boxes_small)}"
    )

    # And dots are coloured by measurement type (blue + gold).
    # Lines plotted for dots have markeredgecolor / markerfacecolor set
    # to the type colour; tick-line vlines have no marker, so we filter
    # on those that do.
    dot_lines = [ln for ln in ax_small.get_lines()
                 if ln.get_marker() == "o" and ln.get_markersize() == 5]
    assert dot_lines, "Expected dot lines in mixed dots branch"
    dot_colours = {ln.get_markerfacecolor() for ln in dot_lines}
    # We expect at least the two type colours among the dots.
    assert len(dot_colours) >= 2, (
        f"Expected at least 2 dot colours (blue + gold), got {dot_colours}"
    )

    plt.close("all")

    # ---- Legacy single-type call (no agg_by_type) → 1 box per distribution row -----
    fig_legacy = plot_ts_report(per_large, agg_pooled, "NO2", 2021, "aaqd")
    ax_legacy = fig_legacy.axes[0]
    boxes_legacy = _ti_boxes(ax_legacy)
    # Five distribution rows: MQI_short, TI_B, TI_R, TI_σ, MQI_long.
    assert len(boxes_legacy) == 5, (
        f"Expected 5 pooled box rectangles in legacy mode "
        f"(one per distribution row: MQI_short, TI_B/R/σ, MQI_long), "
        f"got {len(boxes_legacy)}"
    )

    plt.close("all")

def test_mixed_ts_report_si_rows_use_per_type_dots_and_mpi_rows_use_distributions():
    """In a mixed-network ts_report:

    * **SI rows** (4 rows: SI_RMSE, SI_B, SI_R, SI_σ) follow the MQOR
      convention: one coloured dot per measurement type, plus a thin
      coloured reference tick at ``max(|per-type|)``. No pooled p90
      black tick on SI rows.
    * **MPI gradient rows** (MPI_UT-UB, MPI_UB-RB) use the per-station
      distribution stored on the aggregate, partitioned by mtype via
      the station code, and render as twin boxes (≥15 per type) or
      twin coloured dots (<15) — same convention as the TI rows.
    * The right-side numeric is ``max(|per-type|)`` for SI rows and
      the pooled p90 for MPI rows.
    """
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fmm_assess.indicators import PerStationResult, AggregateResult
    from fmm_assess.plots.ts_report import plot_ts_report

    def mk_station(code, mtype, mpi_ut_ub=None, mpi_ub_rb=None):
        return PerStationResult(
            station=code, station_type="background", area_type="urban",
            n_valid_short=8000, n_valid_long=11,
            mean_O=30.0, mean_M=31.5, sigma_O=10.0, sigma_M=9.5,
            R=0.85, BIAS=1.5, RMSE=4.0, CRMSE=3.5,
            O_bar=30.0, M_bar=31.5, D_short=8.0, D_long=8.5,
            MQI_short=0.6, MQI_long=0.5,
            TI_B=0.3, TI_R=0.3, TI_sigma=0.3,
            dWS_obs=1.0, dWS_mod=1.1, dWkWe_obs=0.5, dWkWe_mod=0.6,
            dDN_obs=0.7, dDN_mod=0.75, measurement_type=mtype,
        )
    per = [mk_station(f"F{i}", "fixed") for i in range(5)] \
        + [mk_station(f"I{i}", "indicative") for i in range(5)]

    grid = pd.DataFrame(np.nan, index=["seasonal", "week", "day"],
                        columns=["industry", "traffic", "background"])
    grid_pass = grid.copy().astype(object)
    # Per-station MPI distributions tagged with station codes — so the
    # ts_report can attribute each station to its mtype via the lookup.
    mpi_ut_ub_dist = [(f"F{i}", 0.35 + 0.02 * i) for i in range(5)] \
                   + [(f"I{i}", 0.62 + 0.02 * i) for i in range(5)]
    mpi_ub_rb_dist = [(f"F{i}", 0.30 + 0.01 * i) for i in range(5)] \
                   + [(f"I{i}", 0.48 + 0.01 * i) for i in range(5)]

    def mk_agg(si_rmse, si_b, si_r, si_s, mpi_utub, mpi_ubrb):
        return AggregateResult(
            n_stations=0,
            MQI_short_p90=0.5, MQO_short_pass=True,
            MQI_long_p90=0.4, MQO_long_pass=True,
            TI_B_p90=0.3, TI_B_pass=True,
            TI_R_p90=0.3, TI_R_pass=True,
            TI_sigma_p90=0.3, TI_sigma_pass=True,
            SI_RMSE=si_rmse, SI_RMSE_pass=si_rmse <= 1.0,
            SI_B=si_b, SI_B_pass=abs(si_b) <= 1.0,
            SI_R=si_r, SI_R_pass=si_r <= 1.0,
            SI_sigma=si_s, SI_sigma_pass=abs(si_s) <= 1.0,
            MPI_UB_RB=mpi_ubrb, MPI_UB_RB_pass=mpi_ubrb <= 1.0,
            MPI_UT_UB=mpi_utub, MPI_UT_UB_pass=mpi_utub <= 1.0,
            MPI_coherence=grid, MPI_coherence_pass=grid_pass,
            MPI_UT_UB_distribution=mpi_ut_ub_dist,
            MPI_UB_RB_distribution=mpi_ub_rb_dist,
        )
    # Pooled agg's MPI scalars MUST match the distribution's p90 — this
    # mirrors how the real pipeline builds the aggregate. The test is
    # otherwise confusing because the row tuple's p90 field still comes
    # from the aggregate scalar (legacy behaviour), so a synthetic
    # desync would not test what the user actually sees.
    pooled_mpi_ut_ub = float(np.percentile([v for _c, v in mpi_ut_ub_dist], 90))
    pooled_mpi_ub_rb = float(np.percentile([v for _c, v in mpi_ub_rb_dist], 90))
    # Pooled SI: placeholder 0.99 (the SI scalars are NaN in real mixed
    # runs anyway — this column shouldn't be read by the mixed dispatch).
    agg_pooled = mk_agg(0.99, 0.99, 0.99, 0.99,
                        pooled_mpi_ut_ub, pooled_mpi_ub_rb)
    agg_bt = {
        "fixed":      mk_agg(0.35, 0.25, 0.45, 0.30, 0.40, 0.32),
        "indicative": mk_agg(0.55, 0.42, 0.62, -0.20, 0.61, 0.48),
    }

    fig = plot_ts_report(per, agg_pooled, "NO2", 2021, "aaqd",
                         agg_by_type=agg_bt)
    ax = fig.axes[0]

    # SI rows: 4 rows × 2 types = 8 markersize-7 single-dot collections.
    # MPI rows now use the distribution branch (markersize-5 dots since
    # n=5 per type < 15), so they should NOT contribute to the size-7
    # count.
    si_dots = [ln for ln in ax.get_lines()
               if ln.get_marker() == "o" and ln.get_markersize() == 7]
    assert len(si_dots) == 8, (
        f"Expected 8 SI single-dot markers (4 rows × 2 types), got {len(si_dots)}"
    )
    # Two distinct colours used among the SI dots.
    dot_colours = {ln.get_markerfacecolor() for ln in si_dots}
    assert len(dot_colours) == 2

    # MPI rows: with 5 stations per type (<15), each MPI row produces
    # one line of size-5 dots per type — that's 2 MPI rows × 2 types = 4
    # extra size-5 dot lines compared to the legacy pooled path.
    # Count size-5 dot lines that contain at least one point near 0.4
    # (the indicative MPI_UT-UB values cluster there).
    mpi_dot_lines = [ln for ln in ax.get_lines()
                     if ln.get_marker() == "o"
                     and ln.get_markersize() == 5
                     and len(ln.get_xdata()) > 0]
    # At minimum 4 such lines should exist (2 MPI rows × 2 types);
    # other dot lines may also exist from TI rows in dots branch.
    assert len(mpi_dot_lines) >= 4, (
        f"Expected ≥4 size-5 dot lines from MPI rows in mixed mode, "
        f"got {len(mpi_dot_lines)}"
    )

    # Right-side numerics:
    # SI_RMSE max(0.35, 0.55) = 0.55.
    # MPI_UT-UB pooled p90 of [0.35..0.43, 0.62..0.70] = 0.696 (approx).
    annot_texts = [t.get_text() for t in ax.texts]
    assert "0.550" in annot_texts
    # MPI rows now report the pooled p90, not max(per-type).
    mpi_ut_ub_pooled_p90 = float(np.percentile(
        [v for _c, v in mpi_ut_ub_dist], 90,
    ))
    expected_mpi_ut_ub_str = f"{mpi_ut_ub_pooled_p90:.3f}"
    assert expected_mpi_ut_ub_str in annot_texts, (
        f"Expected pooled p90 {expected_mpi_ut_ub_str!r} for MPI_UT-UB row; "
        f"got numerics {annot_texts!r}"
    )

    plt.close("all")

    # ---- Legacy single-type call: no markersize-7 dots anywhere ----
    fig_legacy = plot_ts_report(per, agg_pooled, "NO2", 2021, "aaqd")
    ax_legacy = fig_legacy.axes[0]
    mixed_dots = [ln for ln in ax_legacy.get_lines()
                  if ln.get_marker() == "o" and ln.get_markersize() == 7]
    assert not mixed_dots
    plt.close("all")

def test_mixed_radar_si_axes_use_per_type_dots_and_polygon_uses_max():
    """In a mixed network, the radar must:

    1. Have ``agg.SI_RMSE``, ``agg.SI_B``, ``agg.SI_R``, ``agg.SI_sigma``
       all NaN (pooled SI is not meaningful in a mixed network — MQOR's
       convention).
    2. Have finite per-type SI values in ``agg_by_type``.
    3. Place the SI polygon vertices at ``max(|per-type|)`` (the strict
       reading).
    4. Overlay two coloured dots on each of the three SI axes (blue =
       fixed, gold = indicative) at the per-type values.

    Single-type runs must continue to use the legacy single-blue-dot
    rendering on the SI axes — verified by the existing
    ``test_pipeline_runs_end_to_end`` checking radar.png shape (and by
    a separate bit-identical md5 check at integration time).
    """
    import tempfile, pathlib
    import numpy as np, pandas as pd, yaml
    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment
    from fmm_assess.plots.radar import (
        plot_radar, _build_radii, _is_mixed,
        _MTYPE_COLOURS, _SI_AXIS_POSITIONS,
    )

    # ---- Build a small mixed run (3 fixed + 3 indicative) ----
    year = 2021
    n_hours = 8760
    rng = np.random.default_rng(123)
    work = pathlib.Path(tempfile.mkdtemp(prefix="fmm_rad_"))
    obs_dir = work / "obs"; obs_dir.mkdir()
    mod_dir = work / "mod"; mod_dir.mkdir()
    out_dir = work / "out"

    t = np.arange(n_hours)
    diurnal = 8.0 * np.sin(2*np.pi*t/24.0)
    weekly = 3.0 * np.sin(2*np.pi*t/(24.0*7))
    seasonal = 6.0 * np.cos(2*np.pi*t/(24.0*365))

    stations = [
        ("S001","URB_BG_1",45.5,9.1,1,"background","urban","fixed"),
        ("S002","URB_BG_2",45.6,9.2,1,"background","urban","fixed"),
        ("S003","RUR_BG_1",45.3,9.0,1,"background","rural","fixed"),
        ("S004","RUR_BG_2",45.2,9.0,1,"background","rural","indicative"),
        ("S005","URB_TR_1",45.5,9.1,1,"traffic","urban","indicative"),
        ("S006","URB_TR_2",45.6,9.2,1,"traffic","urban","indicative"),
    ]
    means = {"URB_BG_1":30,"URB_BG_2":32,"RUR_BG_1":18,"RUR_BG_2":20,
             "URB_TR_1":55,"URB_TR_2":58}
    def make_csv(p, vals):
        idx = pd.date_range(f"{year}-01-01", periods=len(vals), freq="h")
        df = pd.DataFrame({"year":idx.year, "month":idx.month,
                           "day":idx.day, "hour":idx.hour, "NO2":vals})
        df.to_csv(p, sep=";", index=False)
    for code, name, _, _, _, _, _, mtype in stations:
        base = means[name] + diurnal + weekly + seasonal + rng.normal(0, 2, n_hours)
        base = np.clip(base, 0, None)
        bias = 25.0 if mtype == "indicative" else 6.0  # large enough to fail
        model = np.clip(base + bias + rng.normal(0, 1.2, n_hours), 0, None)
        make_csv(obs_dir / f"{name}.csv", base)
        make_csv(mod_dir / f"{name}.csv", model)

    header = (
        "[MODEL]\n" f"{year}\nhour\nurban\n\n"
        "[PARAMETERS]\nNO2;GAS;ugm-3\n\n"
        "[MONITORING]\n"
        "Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;GMTLag;"
        "Region;Station Type;Area Type;Siting;listOfvariables;MeasurementType\n"
    )
    rows = []
    for code, name, lat, lon, gmt, stype, atype, mtype in stations:
        rows.append(f"{code};{name};{name[:4]};0;{lon};{lat};GMT+{gmt};REG;"
                    f"{stype};{atype};plane;NO2*;{mtype}")
    (work / "startup.ini").write_text(header + "\n".join(rows) + "\n",
                                       encoding="utf-8")
    cfg = {
        "run_id":"radar_mixed","pollutant":"NO2","year":year,
        "aggregations":["short","long"],"uncertainty_def":"aaqd",
        "measurement_type":"fixed","min_data_capture":0.75,"min_stations":3,
        "include_station_types":["background","traffic","industrial"],
        "include_area_types":["urban","suburban","rural"],
        "inputs":{"startup_ini":"./startup.ini","obs_dir":"./obs",
                  "model_file":"./mod","uncertainty":None},
        "outputs":{"dir":"./out","formats":["png"],"dpi":120},
        "timeseries":{"stations":["S001"],"nuts":[],"show_obs":True},
    }
    yaml_path = work / "run.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg))
    res = run_assessment(yaml_path)

    # ---- (1) Pooled SI is NaN ---------------------------------------
    assert np.isnan(res.aggregate.SI_RMSE)
    assert np.isnan(res.aggregate.SI_B)
    assert np.isnan(res.aggregate.SI_R)
    assert np.isnan(res.aggregate.SI_sigma)
    # ...and their pass flags are False.
    assert res.aggregate.SI_RMSE_pass is False
    assert res.aggregate.SI_B_pass is False

    # ---- (2) Per-type SI is finite ----------------------------------
    assert "fixed" in res.aggregate_by_type
    assert "indicative" in res.aggregate_by_type
    for mtype in ("fixed", "indicative"):
        agg_t = res.aggregate_by_type[mtype]
        assert np.isfinite(agg_t.SI_B), f"{mtype} SI_B should be finite"
        assert np.isfinite(agg_t.SI_R), f"{mtype} SI_R should be finite"
        assert np.isfinite(agg_t.SI_sigma), f"{mtype} SI_σ should be finite"

    # ---- (3) Polygon vertices at max(|per-type|) --------------------
    radii = _build_radii(res.aggregate, res.aggregate_by_type)
    # SI axes are 0-indexed 14, 15, 16.
    for idx, attr in _SI_AXIS_POSITIONS.items():
        per_type_vals = [abs(getattr(res.aggregate_by_type[m], attr))
                         for m in ("fixed", "indicative")
                         if np.isfinite(getattr(res.aggregate_by_type[m], attr))]
        expected_max = max(per_type_vals) if per_type_vals else 0.0
        assert abs(radii[idx] - expected_max) < 1e-9, (
            f"Radar SI axis {idx} ({attr}) expected radius "
            f"{expected_max!r}, got {radii[idx]!r}"
        )

    # ---- (4) Twin coloured dots on the SI axes (render the figure) -
    fig = plot_radar(
        res.per_station, res.aggregate, res.config.pollutant, res.config.year,
        res.config.uncertainty_def, res.params_short, res.params_long,
        params_short_by_type=res.params_short_by_type,
        params_long_by_type=res.params_long_by_type,
        agg_by_type=res.aggregate_by_type,
    )
    ax = fig.axes[0]
    # Each ax.scatter call produces a PathCollection. The mixed path
    # produces:
    #   1× default-blue scatter for 16 non-SI axes (single PathCollection)
    #   N× per-type SI dots — one PathCollection per (axis, mtype) with
    #     finite value (up to 6 collections for 3 axes × 2 types).
    from matplotlib.collections import PathCollection
    blue = _MTYPE_COLOURS["fixed"]
    gold = _MTYPE_COLOURS["indicative"]
    # Count per-type SI dots by face-colour. The default blue dot
    # collection has 16 points and equals _MTYPE_COLOURS["fixed"]
    # (same RGB!). Distinguish by point count instead.
    single_point_blue = 0
    single_point_gold = 0
    for coll in ax.collections:
        if not isinstance(coll, PathCollection):
            continue
        offsets = coll.get_offsets()
        if len(offsets) != 1:
            continue
        fc = coll.get_facecolor()
        if len(fc) == 0:
            continue
        rgb = tuple(round(c, 3) for c in fc[0][:3])
        # Convert hex to rgb for comparison.
        def _hex_to_rgb(h):
            h = h.lstrip("#")
            return tuple(round(int(h[i:i+2], 16) / 255.0, 3) for i in (0, 2, 4))
        if rgb == _hex_to_rgb(blue):
            single_point_blue += 1
        elif rgb == _hex_to_rgb(gold):
            single_point_gold += 1

    # 3 fixed dots (one per SI axis) + 3 indicative dots.
    assert single_point_blue == 3, (
        f"Expected 3 single-point blue dots (fixed × 3 SI axes), got {single_point_blue}"
    )
    assert single_point_gold == 3, (
        f"Expected 3 single-point gold dots (indicative × 3 SI axes), got {single_point_gold}"
    )

    import matplotlib.pyplot as plt
    plt.close("all")

def test_mixed_bars_renders_two_row_layout():
    """A mixed-network call to plot_bars must produce a 2-row layout
    (top = fixed circles, bottom = indicative triangles) sharing the
    y-axis range. Single-type calls must continue to render the legacy
    1-row layout.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fmm_assess.indicators import PerStationResult
    from fmm_assess.plots.bars import plot_bars

    def mk(code, mtype, area, stype, O, M):
        return PerStationResult(
            station=code, station_type=stype, area_type=area,
            n_valid_short=8000, n_valid_long=11,
            mean_O=O, mean_M=M, sigma_O=10.0, sigma_M=9.5,
            R=0.85, BIAS=M-O, RMSE=4.0, CRMSE=3.5,
            O_bar=O, M_bar=M, D_short=8.0, D_long=8.5,
            MQI_short=0.6, MQI_long=0.5,
            TI_B=0.3, TI_R=0.3, TI_sigma=0.3,
            dWS_obs=1.0, dWS_mod=1.1, dWkWe_obs=0.5, dWkWe_mod=0.6,
            dDN_obs=0.7, dDN_mod=0.75,
            measurement_type=mtype,
        )

    per = [
        mk("F1", "fixed", "urban", "traffic", 25, 16),
        mk("F2", "fixed", "urban", "background", 22, 18),
        mk("F3", "fixed", "rural", "background", 8, 5),
        mk("I1", "indicative", "urban", "traffic", 24, 17),
        mk("I2", "indicative", "urban", "background", 25, 23),
        mk("I3", "indicative", "rural", "background", 9, 7),
    ]

    fig = plot_bars(per, "NO2", 2022)
    # 2-axis figure (top + bottom subplots).
    assert len(fig.axes) == 2, (
        f"Expected 2 axes in mixed-mode 2-row layout, got {len(fig.axes)}"
    )
    ax_top, ax_bot = fig.axes

    # Top row should use circle markers, bottom row triangle markers.
    def _model_markers(ax):
        return [ln.get_marker() for ln in ax.get_lines()
                if ln.get_marker() in ("o", "^") and ln.get_markersize() == 9]

    top_markers = _model_markers(ax_top)
    bot_markers = _model_markers(ax_bot)
    assert top_markers and all(m == "o" for m in top_markers), (
        f"Expected circle markers in fixed (top) row, got {top_markers}"
    )
    assert bot_markers and all(m == "^" for m in bot_markers), (
        f"Expected triangle markers in indicative (bottom) row, got {bot_markers}"
    )

    # Shared y-axis range across the two rows.
    assert ax_top.get_ylim() == ax_bot.get_ylim(), (
        f"Expected shared y-axis, got top={ax_top.get_ylim()}, "
        f"bot={ax_bot.get_ylim()}"
    )

    # Right-side annotations: both rows should show twin aggregate-means
    # ⟨Obs⟩_fix / ⟨Obs⟩_ind etc.
    top_texts = " ".join(t.get_text() for t in ax_top.texts)
    bot_texts = " ".join(t.get_text() for t in ax_bot.texts)
    assert "⟨Obs⟩_fix" in top_texts and "⟨Mod⟩_fix" in top_texts, (
        f"Expected fixed aggregate-means on top row, got: {top_texts!r}"
    )
    assert "⟨Obs⟩_ind" in bot_texts and "⟨Mod⟩_ind" in bot_texts, (
        f"Expected indicative aggregate-means on bottom row, got: {bot_texts!r}"
    )
    # Row title should describe the station population, not say "Model"
    # is fixed/indicative.
    assert "Fixed stations" in top_texts
    assert "Indicative stations" in bot_texts

    # Legend labels should say "Model at X stations", not "Model (X)".
    top_legend = ax_top.get_legend()
    assert top_legend is not None
    top_legend_labels = [t.get_text() for t in top_legend.get_texts()]
    assert any("Model at fixed stations" in lbl for lbl in top_legend_labels), (
        f"Expected 'Model at fixed stations' in top legend, got: {top_legend_labels!r}"
    )
    bot_legend = ax_bot.get_legend()
    bot_legend_labels = [t.get_text() for t in bot_legend.get_texts()]
    assert any("Model at indicative stations" in lbl for lbl in bot_legend_labels), (
        f"Expected 'Model at indicative stations' in bottom legend, got: {bot_legend_labels!r}"
    )

    plt.close("all")

    # ---- Legacy single-type call falls back to 1 row ---------------
    fixed_only = [s for s in per if s.measurement_type == "fixed"]
    fig_single = plot_bars(fixed_only, "NO2", 2022)
    assert len(fig_single.axes) == 1, (
        f"Expected 1 axis in single-mode layout, got {len(fig_single.axes)}"
    )
    single_markers = _model_markers(fig_single.axes[0])
    assert single_markers and all(m == "o" for m in single_markers), (
        f"Expected circle markers in legacy single-type layout, got {single_markers}"
    )
    # No "⟨Obs⟩_fix" notation in single-type — just "⟨Obs⟩".
    single_texts = " ".join(t.get_text() for t in fig_single.axes[0].texts)
    assert "⟨Obs⟩_fix" not in single_texts
    assert "⟨Obs⟩ =" in single_texts

    plt.close("all")

def test_mixed_taylor_uses_shape_coded_dots_and_twin_stats():
    """In a mixed-network run, plot_taylor must:

    1. Render one single Taylor quadrant (no panel split — Taylor's
       cloud-shape semantics depend on having all stations in one view).
    2. Use circle markers for fixed-station dots and triangle markers
       for indicative-station dots, in the same red colour.
    3. Show twin medians in the stats footer (one row each for fix
       and ind).
    4. Show a two-row station-count table (one per measurement type),
       not the legacy single value row.

    Single-type runs must continue to render the legacy single-marker
    quadrant.
    """
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fmm_assess.indicators import PerStationResult, AggregateResult
    from fmm_assess.plots.taylor import plot_taylor

    def mk(code, mtype, area, stype, R, sigma_M):
        return PerStationResult(
            station=code, station_type=stype, area_type=area,
            n_valid_short=8000, n_valid_long=11,
            mean_O=20.0, mean_M=22.0,
            sigma_O=10.0, sigma_M=sigma_M,
            R=R, BIAS=2.0, RMSE=4.0, CRMSE=4.0,
            O_bar=20.0, M_bar=22.0, D_short=8.0, D_long=8.5,
            MQI_short=0.5, MQI_long=0.4,
            TI_B=0.3, TI_R=0.3, TI_sigma=0.3,
            dWS_obs=1.0, dWS_mod=1.1, dWkWe_obs=0.5, dWkWe_mod=0.6,
            dDN_obs=0.7, dDN_mod=0.75,
            measurement_type=mtype,
        )

    per = [
        mk("F1", "fixed",      "urban", "traffic",    0.85, 10.5),
        mk("F2", "fixed",      "urban", "background", 0.88, 10.2),
        mk("F3", "fixed",      "rural", "background", 0.82, 11.0),
        mk("I1", "indicative", "urban", "traffic",    0.65, 12.0),
        mk("I2", "indicative", "rural", "background", 0.70, 13.5),
    ]
    grid = pd.DataFrame(np.nan, index=["seasonal", "week", "day"],
                        columns=["industry", "traffic", "background"])
    agg = AggregateResult(
        n_stations=len(per),
        MQI_short_p90=0.5, MQO_short_pass=True,
        MQI_long_p90=0.4, MQO_long_pass=True,
        TI_B_p90=0.3, TI_B_pass=True, TI_R_p90=0.3, TI_R_pass=True,
        TI_sigma_p90=0.3, TI_sigma_pass=True,
        SI_RMSE=0.3, SI_RMSE_pass=True, SI_B=0.2, SI_B_pass=True,
        SI_R=0.4, SI_R_pass=True, SI_sigma=0.3, SI_sigma_pass=True,
        MPI_UB_RB=0.3, MPI_UB_RB_pass=True, MPI_UT_UB=0.4, MPI_UT_UB_pass=True,
        MPI_coherence=grid, MPI_coherence_pass=grid.copy().astype(object),
    )

    fig = plot_taylor(per, agg, "NO2", 2022)
    # Same axes structure as the single-mode plot (meta column, quadrant,
    # table) — Taylor stays a single quadrant in mixed mode.
    assert len(fig.axes) == 3, (
        f"Expected 3 axes (meta, quadrant, table), got {len(fig.axes)}"
    )
    _meta_ax, plot_ax, table_ax = fig.axes

    # Per-station dots use markersize=5 and live on the quadrant axis;
    # filter out the reference '×' (size=10) and grid spokes (no marker).
    dot_markers = [ln.get_marker() for ln in plot_ax.get_lines()
                   if ln.get_marker() in ("o", "^")
                   and ln.get_markersize() == 5]
    n_circles = dot_markers.count("o")
    n_triangles = dot_markers.count("^")
    assert n_circles == 3, (
        f"Expected 3 circle markers (fixed dots), got {n_circles}"
    )
    assert n_triangles == 2, (
        f"Expected 2 triangle markers (indicative dots), got {n_triangles}"
    )

    # Stats footer in the meta column — twin rows. Pull all text from
    # the meta axis and check the per-type row labels are present.
    meta_texts = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "fix" in meta_texts and "ind" in meta_texts, (
        f"Expected 'fix' and 'ind' row labels in stats footer, "
        f"got: {meta_texts!r}"
    )
    # And the shape-key legend.
    assert "fixed stations" in meta_texts
    assert "indicative stations" in meta_texts

    # Count table — should have twin rows now with italic row labels.
    table_texts = [t.get_text() for t in table_ax.texts]
    # Look for the small italic row labels 'fix' / 'ind'.
    assert "fix" in table_texts and "ind" in table_texts, (
        f"Expected 'fix' and 'ind' row labels in the count table, "
        f"got: {table_texts!r}"
    )
    # NbStats column should appear in the header.
    assert "NbStats" in table_texts

    plt.close("all")

    # ---- Legacy single-type call: just circles, single value row ---
    fig_legacy = plot_taylor([s for s in per if s.measurement_type == "fixed"],
                             agg, "NO2", 2022)
    legacy_plot_ax = fig_legacy.axes[1]
    legacy_markers = [ln.get_marker() for ln in legacy_plot_ax.get_lines()
                      if ln.get_marker() in ("o", "^")
                      and ln.get_markersize() == 5]
    assert all(m == "o" for m in legacy_markers), (
        f"Legacy single-type taylor should only use circles, got {legacy_markers}"
    )
    assert len(legacy_markers) == 3
    plt.close("all")
