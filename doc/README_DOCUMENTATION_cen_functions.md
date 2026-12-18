# `evaltools/cen.py` — functions and outputs

Pure delegation module: the CEN uses the same functions and package (`fmm_assess` of DeltaTool Assessment of JRC https://code.europa.eu/jrcairqualitymodelling/deltatool-assessment) as fairmode.py, with another uncertainty table
(Annexe 1 + Table 6: `uncertainty_cen.csv`, quadratic uncertainty in α,
normative/informative status). `cen.py` exposes the same functions as
`fairmode.py` with `definition='cen'`.

```python
from . import fairmode as _fm
DEFINITION = 'cen'

def _delegate(name, *args, **kwargs):
    kwargs.setdefault('definition', DEFINITION)
    return getattr(_fm, name)(*args, **kwargs)
```

No formula, no coefficient is copied here: the plots are those of
`fmm_assess.plots`, called from `evaltools.fairmode`. All functions are
attached to `Evaluator` at import (`setattr(Evaluator, _name, ...)`).

## 1. Methods added to `Evaluator`

### Data and indicators

| Function | Output |
|---|---|
| `cen_inputs(self, availability_ratio=.75, forecast_day=0, **kwargs)` | **No figure.** Same as `fmm_inputs` with the CEN coefficients (`definition='cen'` is forced, not defaulted). |
| `cen_indicators(self, availability_ratio=.75, forecast_day=0, **kwargs)` | **20-row table** `indicator / value / pass` (MQI_short, TI_B, TI_R, TI_sigma, MQI_long, SI_RMSE, SI_B, SI_R, SI_sigma, MPI_UT-UB, MPI_UB-RB + 9 coherence cells), computed with the CEN table. Content of the CEN indicators `.txt`. |
| `cen_stations(self, availability_ratio=.75, forecast_day=0, **kwargs)` | **Per-station table, 33 columns** (same columns as the JRC `per_station_<run>.csv`), CEN coefficients — `D_short`, `D_long`, `MQI_*` and everything that depends on U(O) differ from AAQD. Content of the CEN `fairmode_scores_<model>.csv`. |

### Figures (7 per-model figures)

Same `output_file=`, `file_formats=`, `annotation=`, `title=`, `definition=`
and `fmm_inputs` arguments as the `fairmode` functions they wrap.

| Function | Delegates to | `fmm_assess` figure | Topeval script file | What it shows |
|---|---|---|---|---|
| `cen_report(...)` | `plot_fairmode_summary` | `ts_report` | `summary_report` | Temporal–spatial report (20 rows: TI per-station dots/boxes with p90 mark, SI/MPI dots, 3×3 coherence grid, green \|x\| ≤ 1 zone; per-type in mixed mode) with CEN parameters. |
| `cen_target(...)` | `plot_target_diagram` | `target` | `target_plot` | Short-term target (y = BIAS/D_short, x = ±CRMSE/D_short, unit disc) with the CEN α and β. |
| `cen_scatter(...)` | `plot_scatter_diagram` | `scatter` | `yearly_scatter_plot` | Long-term scatter (Ō vs M̄, corridor `O ± √(1+β²)·U(O)`) with CEN coefficients. |
| `cen_taylor(...)` | `plot_taylor_diagram` | `taylor` | `taylor_plot` | Taylor diagram (σ, R, CRMSE) — coefficients-independent, byte-identical to AAQD. |
| `cen_radar(...)` | `plot_radar_diagram` | `radar` | `radar_plot` | 19-axis radar (MQI_HD, MQI_YR, TI_B/R/σ, W-S/Wk-We/D-N × T/I/B, SI_B/R/σ, UT-UB, UB-RB) with CEN parameters. |
| `cen_bars(...)` | `plot_bars_diagram` | `bars` | `bars_plot` | Bars per station×area class (observed bars, model dots) — coefficients-independent, identical to AAQD. |
| `cen_dynamic_evaluation(...)` | `plot_dynamic_evaluation` | `scatter_dyneval` | `dyneval_plot` | Dynamic evaluation (winter−summer, weekday−weekend, day−night Δ model vs obs) — coefficients-independent, identical to AAQD. |

### Eighth figure (per station)

| Function | Delegates to | `fmm_assess` figure | Topeval file | What it shows |
|---|---|---|---|---|
| `cen_timeseries(self, station, availability_ratio=.75, forecast_day=0, **kwargs)` | `plot_station_timeseries` | `timeseries` | `timeseries_<station>` | Hourly observed / modelled series of the station (no coefficients involved). |

### Chain post-processing

| Function | Output |
|---|---|
| `cen_benchmark(self, **kwargs)` | Same as `fmm_benchmark` with `definition='cen'` forced: target + report + per-station CSV (`output_csv=`) + indicators file (`output_indicators=`, `{model}` format). No figure of its own. |

### Interactive (HTML)

No `cen_plotly` alias: use `ev.fmm_plotly(output_file, kind=..., definition='cen', station=...)`
for the 8 kinds (`target`, `scatter`, `ts_report`, `taylor`, `radar`,
`dyneval`, `bars`, `timeseries`).

## 2. What changes between AAQD and CEN

| | AAQD (2024/2881) | CEN (TC/264/WG43) |
|---|---|---|
| Table | `uncertainty_aaqd.csv` | `uncertainty_cen.csv` (Annexe 1 + Table 6) |
| α | linear term in U(O) | quadratic in α |
| Status | normative | normative / informative |
| Aggregations, formulas, indicators, figures | identical engine | identical engine |

Only the coefficients change — so the figures that do not read U(O) (`taylor`,
`bars`, `dyneval`) are byte-identical between AAQD and CEN; the others differ
(target, scatter, radar, ts_report, indicators, scores). Measured on the
NO2 2021 sample: AAQD vs CEN differ (e.g. MQI_short 1,0828 vs 0,9320 on the
15-station dump, 1,0688 vs 0,8877 on sample_data).

Because `_delegate` uses `kwargs.setdefault`, an explicit
`definition='aaqd'` passed to a `cen_*` function is honoured: the CEN script
with `DEFINITION='aaqd'` reproduces the AAQD outputs exactly (same CSV/TXT
md5, same PNG md5, HTML equal except the plotly UUID).
