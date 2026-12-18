"""End-to-end smoke test: build synthetic data on disk, run the pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


def _make_station_csv(path: Path, year: int, hourly_values: np.ndarray, pollutant: str = "NO2"):
    """Write a station CSV with the year/month/day/hour/<poll> layout."""
    idx = pd.date_range(f"{year}-01-01", periods=len(hourly_values), freq="h")
    df = pd.DataFrame({
        "year": idx.year, "month": idx.month, "day": idx.day, "hour": idx.hour,
        pollutant: hourly_values,
    })
    df.to_csv(path, sep=";", index=False)


def _write_startup_ini(path: Path, year: int, stations_meta):
    """stations_meta: list of (code, name, lat, lon, gmt_lag, stype, atype)."""
    header = (
        "[MODEL]\n"
        f"{year}\nhour\nurban\n\n"
        "[PARAMETERS]\nNO2;GAS;ugm-3\n\n"
        "[MONITORING]\n"
        "Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;GMTLag;Region;Station Type;Area Type;Siting;listOfvariables\n"
    )
    rows = []
    for code, name, lat, lon, gmt, stype, atype in stations_meta:
        rows.append(
            f"{code};{name};{name[:4]};0;{lon};{lat};GMT+{gmt};REG;{stype};{atype};plane;NO2*"
        )
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def synthetic_run_dir(tmp_path: Path):
    """Create a synthetic run setup with 6 stations across all 3 types."""
    year = 2021
    n_hours = 8760
    rng = np.random.default_rng(123)

    work = tmp_path / "run_synth"
    work.mkdir()
    obs_dir = work / "obs"
    obs_dir.mkdir()
    mod_dir = work / "mod"
    mod_dir.mkdir()
    out_dir = work / "out"

    # Build a base diurnal+seasonal signal.
    t = np.arange(n_hours)
    diurnal = 8.0 * np.sin(2 * np.pi * t / 24.0)
    weekly = 3.0 * np.sin(2 * np.pi * t / (24.0 * 7))
    seasonal = 6.0 * np.cos(2 * np.pi * t / (24.0 * 365))

    stations_meta = [
        # code, name, lat, lon, gmt, stype, atype
        ("S001", "URB_BG_1",  45.5, 9.1,  1, "background", "urban"),
        ("S002", "URB_BG_2",  45.6, 9.2,  1, "background", "urban"),
        ("S003", "RUR_BG_1",  45.3, 9.0,  1, "background", "rural"),
        ("S004", "RUR_BG_2",  45.2, 9.0,  1, "background", "rural"),
        ("S005", "URB_TR_1",  45.5, 9.1,  1, "traffic",    "urban"),
        ("S006", "URB_TR_2",  45.6, 9.2,  1, "traffic",    "urban"),
    ]

    # Mean levels by class to give the spatial-gradient MPIs something to chew on.
    means = {
        "URB_BG_1": 30, "URB_BG_2": 32,
        "RUR_BG_1": 18, "RUR_BG_2": 20,
        "URB_TR_1": 55, "URB_TR_2": 58,
    }

    for code, name, _, _, _, _, _ in stations_meta:
        base = means[name] + diurnal + weekly + seasonal + rng.normal(0, 2, n_hours)
        base = np.clip(base, 0, None)
        # Model: small positive bias plus its own noise.
        model = base + 1.5 + rng.normal(0, 1.2, n_hours)
        model = np.clip(model, 0, None)

        _make_station_csv(obs_dir / f"{name}.csv", year, base)
        _make_station_csv(mod_dir / f"{name}.csv", year, model)

    _write_startup_ini(work / "startup.ini", year, stations_meta)

    # Build run.yaml.
    cfg = {
        "run_id": "synth_no2_2021",
        "pollutant": "NO2",
        "year": year,
        "aggregations": ["short", "long"],
        "uncertainty_def": "aaqd",
        "measurement_type": "fixed",
        "min_data_capture": 0.75,
        "min_stations": 3,
        "include_station_types": ["background", "traffic", "industrial"],
        "include_area_types": ["urban", "suburban", "rural"],
        "inputs": {
            "startup_ini": "./startup.ini",
            "obs_dir": "./obs",
            "model_file": "./mod",
            "uncertainty": None,
        },
        "outputs": {
            "dir": "./out",
            "formats": ["png"],
            "dpi": 120,
        },
        "timeseries": {
            "stations": ["S001"],
            "nuts": [],
            "show_obs": True,
        },
    }
    yaml_path = work / "run.yaml"
    with yaml_path.open("w") as f:
        yaml.safe_dump(cfg, f)

    return yaml_path, out_dir


def test_pipeline_runs_end_to_end(synthetic_run_dir):
    yaml_path, out_dir = synthetic_run_dir
    # Force a non-interactive backend.
    import matplotlib
    matplotlib.use("Agg")

    from fmm_assess.pipeline import run_assessment

    res = run_assessment(yaml_path)

    # Basic sanity.
    assert res.aggregate.n_stations == 6
    assert np.isfinite(res.aggregate.MQI_short_p90)
    assert np.isfinite(res.aggregate.MQI_long_p90)
    # With this small bias and noise the run should pass.
    assert res.aggregate.MQO_short_pass
    assert res.aggregate.MQO_long_pass

    # Spatial gradient MPIs should be finite (we have 2+ stations per class).
    assert np.isfinite(res.aggregate.MPI_UB_RB)
    assert np.isfinite(res.aggregate.MPI_UT_UB)

    # Coherence grid: industry column is all NaN (no industry stations);
    # traffic and background columns should have finite cells.
    grid = res.aggregate.MPI_coherence
    assert grid.shape == (3, 3)
    for cls in ("traffic", "background"):
        for contrast in ("seasonal", "week", "day"):
            v = grid.loc[contrast, cls]
            assert np.isfinite(v), f"expected finite {contrast}-{cls}, got {v}"
    # Industry column all NaN.
    assert grid["industry"].isna().all()

    # Files written.
    # CSVs and run.log live at the top of out_dir; figures are routed under
    # mplotl/ (matplotlib backend) and pltly/ (plotly backend), mirroring the
    # FORECAST tool convention.
    top_level_files = [
        "per_station_synth_no2_2021.csv",
        "summary_synth_no2_2021.csv",
        "summary_temporal_coherence_synth_no2_2021.csv",
        "run.log",
    ]
    figure_names = [
        "radar", "target", "ts_report",
        "scatter", "taylor", "scatter_dyneval", "bars",
        "timeseries_S001",
    ]
    for f in top_level_files:
        assert (out_dir / f).exists(), f"missing output: {f}"
        assert (out_dir / f).stat().st_size > 0, f"empty output: {f}"
    # matplotlib PNGs
    for name in figure_names:
        p = out_dir / "mplotl" / f"{name}.png"
        assert p.exists(), f"missing output: mplotl/{name}.png"
        assert p.stat().st_size > 0, f"empty output: mplotl/{name}.png"
    # plotly HTML — present iff plotly is installed (it's an optional dep)
    try:
        import plotly  # noqa: F401
        plotly_available = True
    except ImportError:
        plotly_available = False
    if plotly_available:
        for name in figure_names:
            p = out_dir / "pltly" / f"{name}.html"
            assert p.exists(), f"missing output: pltly/{name}.html"
            assert p.stat().st_size > 0, f"empty output: pltly/{name}.html"


def test_pipeline_fails_with_huge_bias(tmp_path: Path):
    """Sanity check: a +50 µg/m³ bias should make the MQO fail."""
    year = 2021
    n_hours = 8760
    rng = np.random.default_rng(0)

    work = tmp_path / "run_huge_bias"
    work.mkdir()
    obs_dir = work / "obs"; obs_dir.mkdir()
    mod_dir = work / "mod"; mod_dir.mkdir()
    out_dir = work / "out"

    stations_meta = [
        ("S001", "U_BG_1",  45.5, 9.1, 1, "background", "urban"),
        ("S002", "U_BG_2",  45.6, 9.2, 1, "background", "urban"),
        ("S003", "U_BG_3",  45.6, 9.2, 1, "background", "urban"),
    ]
    for code, name, *_ in stations_meta:
        obs_values = 30.0 + rng.normal(0, 2, n_hours)
        mod_values = obs_values + 50.0   # huge bias
        _make_station_csv(obs_dir / f"{name}.csv", year, np.clip(obs_values, 0, None))
        _make_station_csv(mod_dir / f"{name}.csv", year, np.clip(mod_values, 0, None))
    _write_startup_ini(work / "startup.ini", year, stations_meta)

    cfg = {
        "run_id": "huge_bias",
        "pollutant": "NO2", "year": year,
        "aggregations": ["short", "long"],
        "uncertainty_def": "aaqd", "measurement_type": "fixed",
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

    import matplotlib
    matplotlib.use("Agg")
    from fmm_assess.pipeline import run_assessment

    res = run_assessment(yaml_path)
    assert not res.aggregate.MQO_short_pass
    assert not res.aggregate.MQO_long_pass
