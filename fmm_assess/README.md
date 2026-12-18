# fmm_assess

**FAIRMODE Modelling-Assessment Evaluation Tool** — Python port of the
DeltaToolLight assessment workflow and code.

Computes every indicator in §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3 of the
FAIRMODE Guidance Document v4.0 (JRC146736) and renders eight diagnostic
diagrams in two backends (matplotlib + plotly).

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 70](https://img.shields.io/badge/tests-70%20passing-brightgreen.svg)](#testing)
[![License: EUPL-1.2](https://img.shields.io/badge/license-EUPL--1.2-blue.svg)](LICENSE)

---

## Contents

- [Quickstart](#quickstart)
- [Demo dataset](#demo-dataset)
- [Installation](#installation)
- [Configuration](#configuration)
- [Inputs and outputs](#inputs-and-outputs)
- [Testing](#testing)
- [Documentation](#documentation)
- [How to cite](#how-to-cite)
- [Acknowledgements](#acknowledgements)
- [License and contact](#license-and-contact)

---

## Quickstart

```python
from fmm_assess.pipeline import run_assessment

res = run_assessment("./run.yaml")
print(f"MQI_short p90 = {res.aggregate.MQI_short_p90:.3f}  "
      f"({'PASS' if res.aggregate.MQO_short_pass else 'FAIL'})")
```

That's the whole pipeline. The YAML points at your obs and model files;
the function returns a `Results` object with every indicator and writes
CSVs and figures under `outputs.dir`. For Spyder users: open
[`fmm_assess/cli.py`](fmm_assess/cli.py), set `CONFIG_PATH`, press **F5**.

A worked example with the bundled demo dataset:

```bash
python -m fmm_assess.cli  # uses the path pinned in cli.py
```

---

## Demo dataset

A ready-to-run example is provided in the [`sample_data/`](sample_data/)
directory. It contains hourly observations and model forecasts for
**50 European stations, NO₂/O₃/PM₂.₅/PM₁₀, year 2021**, together with
a pre-configured `startup50_FINAL.ini` and `run_ModCsv_assessment.yaml`.
No setup beyond installation is needed.

```bash
cd sample_data
python -c "
from fmm_assess.pipeline import run_assessment
run_assessment('run_ModCsv_assessment.yaml')
"
```

Outputs are written to `sample_data/out_no2_aaqd_final/`. See
[`fmm_assess/docs/SAMPLE_DATA.md`](fmm_assess/docs/SAMPLE_DATA.md) for a
step-by-step walkthrough of the dataset layout, configuration fields,
and expected outputs.

---

## Installation

```bash
pip install -e .
# or, without cloning:
pip install numpy pandas scipy matplotlib netCDF4 xarray PyYAML pydantic plotly
```

Optional: `pip install kaleido` to export plotly figures as static
PNG/PDF/SVG (Chrome required at runtime). Without it, plotly still
writes interactive HTML.

Python ≥ 3.10. Tested with `numpy 2.x`, `pandas 2.x`, `pydantic 2.x`,
`plotly 6.x`.

---

## Configuration

Every run is driven by a `run.yaml`. The minimum looks like:

```yaml
run_id:      my_assessment
pollutant:   NO2
year:        2022
uncertainty_def: aaqd

inputs:
  startup_ini: ./startup.ini
  obs_dir:     ./obs                 # directory of CSVs OR a NetCDF file
  model_file:  ./MODEL_TIME.cdf      # same — auto-detected

outputs:
  dir: ./out
```

Full field reference, including `resolution_short` / `resolution_long`
for non-default time aggregations, mixed-network options, and the
station-filtering controls: see
[`fmm_assess/docs/TECH_SPEC_fmm_assess.md`](fmm_assess/docs/TECH_SPEC_fmm_assess.md).

---

## Inputs and outputs

**Inputs** — both **observations and model** can be loaded as either
**CSV** or **CDF** (NetCDF). Specifically, each input can be either:

- a **directory of per-station CSVs** (`<StationCode>.csv`,
  columns `year;month;day;hour;<pollutant>;…`, `-999` for missing), or
- a **single DeltaTool NetCDF** (`.cdf` / `.nc` / `.nc4`, one variable per
  station).

Auto-detected from the path. Any combination is valid (CSV obs + NetCDF
model, NetCDF obs + CSV model, both CSV, both NetCDF); results are
bit-identical across formats.

**Outputs** under `out/`:

```
out/
├── per_station_<run>.csv          one row per station
├── summary_<run>.csv              pooled network-level scalars
├── summary_by_type_<run>.csv      fixed / indicative split (AAQD Annex VI)
├── summary_temporal_coherence_<run>.csv  3×3 temporal-coherence grid
├── run.log
├── mplotl/                        matplotlib PNGs
└── pltly/                         plotly HTMLs (interactive)
```

The two backends produce **bit-identical numerical content** — same
indicators, same dot positions, same pass/fail colouring; the
difference is interactivity, not data.

---

## Testing

```bash
python -m pytest fmm_assess/tests -v
```

70 tests covering: AAQD uncertainty curves, paired statistics and the
Pythagoras identity, Eq. 5 90th-percentile interpolation, aggregations
(NO2 hourly, PM10 daily 75 % rule, O3 8h-max, O3 seasonal), mixed-network
dispatch, the IDL-aligned spatial-gradient and temporal-coherence MPIs,
an end-to-end pipeline run on a synthetic NO2 fixture, and a cross-check
against the `mqor` R reference on `mqor::demo_longterm` /
`demo_shortterm` (PM10, 15 stations, 5+ decimal places).

---

## Documentation

The README is intentionally short. Detailed documentation lives in
`fmm_assess/docs/`:

| Topic | File | What's in it |
|---|---|---|
| **Demo dataset** | [`fmm_assess/docs/SAMPLE_DATA.md`](fmm_assess/docs/SAMPLE_DATA.md) | Step-by-step walkthrough of the `sample_data/` directory: dataset layout, startup file, YAML fields, and expected outputs |
| **Indicator definitions** | [`fmm_assess/docs/INDICATORS.md`](fmm_assess/docs/INDICATORS.md) | Formulas for MQI, TI, SI, MPI; AAQD uncertainty curve; reading guides per indicator; cross-walks to MQOR and IDL DTL with numerical-verification summaries |
| **Plot reading guide** | [`fmm_assess/docs/PLOTS.md`](fmm_assess/docs/PLOTS.md) | What each of the eight diagrams shows and how to read it; triage workflow for MQO failures; mixed-network rendering details per plot |
| **Conventions cheat-sheet** | [`fmm_assess/docs/CONVENTIONS.md`](fmm_assess/docs/CONVENTIONS.md) | β usage matrix, σ ddof, sign rules, percentile rule, MPC/MQO criteria, time conventions, reference-implementation alignment |
| **Full specification** | [`fmm_assess/docs/TECH_SPEC_fmm_assess.md`](fmm_assess/docs/TECH_SPEC_fmm_assess.md) | Run-config reference, mqor mapping, every decision and why |

If you're new to the package:

1. Read this README → run the quickstart.
2. Browse `PLOTS.md` to understand what each output diagram shows.
3. Reach for `INDICATORS.md` and `CONVENTIONS.md` when verifying a
   specific number or formula.

---

## How to cite

If you use `fmm_assess` in a publication, please cite both the
FAIRMODE Guidance Document and this tool:

```bibtex
@techreport{thunis2026fairmode,
  title  = {FAIRMODE Guidance Document on Modelling Quality Objectives
            and Benchmarking},
  author = {Thunis, P. and Tarrason, L. and Pisoni, E. and Janssen, S.},
  year   = {2026},
  number = {JRC146736},
  institution = {European Commission, Joint Research Centre}
}

@software{fmm_assess,
  title  = {fmm_assess: FAIRMODE Modelling-Assessment Evaluation Tool},
  author = {Pisoni E., Marioni M., Thunis P., Cuvelier K, De Marchi D., and contributors},
  year   = {2026},
  url    = {https://code.europa.eu/jrcairqualitymodelling/deltatool-assessment}
}
```

---

## Acknowledgements

Parts of this codebase (implementation, refactoring, and documentation)
were prepared with the assistance of AI coding tools (large language
models). All AI-assisted contributions were reviewed by the authors and
validated through the test suite and against the reference
implementations (IDL DeltaToolLight and the `mqor` R package).

---

## License and contact

Licensed under the **EUPL-1.2** — see [`LICENSE`](LICENSE).

- Source repository:
  [code.europa.eu/jrcairqualitymodelling/deltatool-assessment](https://code.europa.eu/jrcairqualitymodelling/deltatool-assessment)
- Issues and feature requests: open a ticket in the project tracker.
- Direct contact: JRC FAIRMODE —
  [JRC-FAIRMODE@ec.europa.eu](mailto:JRC-FAIRMODE@ec.europa.eu).
- Related tools: the forecast-evaluation workflow is in the separate
  `fmf_eval` package.

---

*fmm_assess is a Python port of the FAIRMODE DeltaToolLight (IDL)
assessment workflow. Where IDL DTL and the `mqor` R package disagree on
a formula, `mqor` wins — except for the §3.7.3 temporal-coherence MPIs
and the §3.7.2 spatial-gradient MPIs, which follow the IDL DTL
convention faithfully (these indicators don't exist in `mqor`). See
[CONVENTIONS](fmm_assess/docs/CONVENTIONS.md#reference-implementation-alignment)
for the full decision matrix and numerical-verification summaries.*
