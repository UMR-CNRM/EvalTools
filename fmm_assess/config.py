"""
Configuration loader and validator for fmm_assess.

Reads a YAML run config (see Tech Spec §4.4) and returns a typed object
the rest of the pipeline can rely on.

Pydantic v2 is used; YAML is loaded with PyYAML.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


Pollutant = Literal[
    "NO2", "O3", "PM10", "PM25",       # normative MQI pollutants
    "SO2", "CO", "benzene",            # additional gas / VOC pollutants
    "lead", "arsenic", "cadmium",      # heavy metals
    "nickel", "bap",                   # heavy metal + PAH marker
]
UncertaintyDef = Literal["aaqd", "cen"]
MeasurementType = Literal["fixed", "indicative"]
Aggregation = Literal["short", "long"]
StationType = Literal["background", "traffic", "industrial"]
AreaType = Literal["urban", "suburban", "rural"]


class InputsConfig(BaseModel):
    startup_ini: Path
    obs_dir: Path
    model_file: Path
    uncertainty: Optional[Path] = None


class OutputsConfig(BaseModel):
    dir: Path
    formats: List[Literal["png", "pdf"]] = Field(default_factory=lambda: ["png", "pdf"])
    dpi: int = 200


class TimeseriesConfig(BaseModel):
    stations: List[str] = Field(default_factory=list)
    nuts: List[str] = Field(default_factory=list)
    show_obs: bool = True


class RunConfig(BaseModel):
    run_id: str
    pollutant: Pollutant
    year: int
    aggregations: List[Aggregation] = Field(default_factory=lambda: ["short", "long"])

    uncertainty_def: UncertaintyDef = "aaqd"
    measurement_type: MeasurementType = "fixed"
    # Optional disambiguators for pollutants whose 'short' or 'long' term
    # in the mqor schema maps to more than one 'time' row (e.g. SO2 short
    # has both 'hourly' and 'daily'; CO short has 'daily' and 'max daily
    # 8hr mean'). When omitted, the normative row is preferred; if there
    # is none, the user must set these.
    resolution_short: Optional[str] = None
    resolution_long: Optional[str] = None

    min_data_capture: float = 0.75
    min_stations: int = 10
    include_station_types: List[StationType] = Field(
        default_factory=lambda: ["background", "traffic", "industrial"]
    )
    include_area_types: List[AreaType] = Field(
        default_factory=lambda: ["urban", "suburban", "rural"]
    )

    inputs: InputsConfig
    outputs: OutputsConfig
    timeseries: TimeseriesConfig = Field(default_factory=TimeseriesConfig)

    @field_validator("aggregations")
    @classmethod
    def _aggs_nonempty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("aggregations must contain at least one of 'short', 'long'")
        return v

    @field_validator("min_data_capture")
    @classmethod
    def _capture_in_range(cls, v: float) -> float:
        if not (0.0 < v <= 1.0):
            raise ValueError("min_data_capture must be in (0, 1]")
        return v


def load_run_yaml(path: str | Path) -> RunConfig:
    """Load and validate a run.yaml. All relative paths are resolved
    against the YAML's parent directory so configs stay portable."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = RunConfig.model_validate(raw)
    base = p.parent.resolve()
    cfg.inputs.startup_ini = (base / cfg.inputs.startup_ini).resolve()
    cfg.inputs.obs_dir = (base / cfg.inputs.obs_dir).resolve()
    cfg.inputs.model_file = (base / cfg.inputs.model_file).resolve()
    if cfg.inputs.uncertainty is not None:
        cfg.inputs.uncertainty = (base / cfg.inputs.uncertainty).resolve()
    cfg.outputs.dir = (base / cfg.outputs.dir).resolve()
    return cfg
