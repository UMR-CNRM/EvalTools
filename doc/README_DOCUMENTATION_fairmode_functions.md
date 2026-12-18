# `evaltools/fairmode.py` — functions and outputs

Adapter between the evaltools `Evaluator` and the JRC reference package
`fmm_assess` of DeltaTool Assessment (https://code.europa.eu/jrcairqualitymodelling/deltatool-assessment). Every computation, formula, coefficient and plot comes from
`fmm_assess`; this module only converts the object, calls the reference and
saves the files. The definition is selected with `definition='aaqd'` (default)
or `definition='cen'` — same functions, same figures.

## 1. Methods added to `Evaluator` (`@_add_method`)

### Data and indicators

| Function | Output |
|---|---|
| `fmm_inputs(self, availability_ratio=.75, forecast_day=0, definition='aaqd', ...)` | **No figure.** Converts the `Evaluator` into `fmm_assess` inputs: `per_station` (list of `PerStationResult`), `agg` (network aggregate), `agg_by_type` (one aggregate per measurement category), `params_short` / `params_long` (+ `*_by_type`), `species`, `year`, `is_short_hourly`, `stations_used` / `stations_dropped`. Applies the reference filters (station type, area type, capture rule on paired steps). |
| `fmm_indicators(self, availability_ratio=.75, forecast_day=0, definition='aaqd', ...)` | **20-row table** `indicator / value / pass`: `MQI_short`, `TI_B`, `TI_R`, `TI_sigma`, `MQI_long`, `SI_RMSE`, `SI_B`, `SI_R`, `SI_sigma`, `MPI_UT-UB`, `MPI_UB-RB`, then the 9 coherence cells `seasonal\|week\|day (industry\|traffic\|background)`. This is the content of the indicators `.txt` file. |
| `fmm_stations(self, availability_ratio=.75, forecast_day=0, definition='aaqd', ...)` | **Per-station table, 33 columns** — same columns and order as the JRC `per_station_<run>.csv`: station attributes (`station_type`, `area_type`, `measurement_type`), `n_valid_short/long`, `mean_O/M`, `sigma_O/M`, `R`, `BIAS`, `RMSE`, `CRMSE`, `O_bar`, `M_bar`, `D_short`, `D_long`, `MQI_short`, `MQI_long`, `TI_B`, `TI_R`, `TI_sigma`, `dWS_*`, `dWkWe_*`, `dDN_*`, `coh_seasonal/week/day`, `MPI_UT_UB`, `MPI_UB_RB`. This is `fairmode_scores_<model>.csv`. |

### Figures (7 per-model figures)

Each function accepts `output_file=` (+ `file_formats=('png',...)`),
`annotation=` (model name in the corner), `title=`, `definition=`, and the
`fmm_inputs` arguments. The `_fmm_plot` decorator saves with
`fig.savefig(output_file + '.' + ext, dpi=dpi, bbox_inches='tight')` and
returns `(fig, ax)` as evaltools expects.

| Function | `fmm_assess` figure | Topeval script file | What it shows (indicators) |
|---|---|---|---|
| `plot_fairmode_summary(...)` | `ts_report` | `summary_report` | Temporal–spatial report: one row per indicator — TI_B/TI_R/TI_σ as per-station dots (Tukey box if ≥ 15 stations) with a p90 mark, SI/MPI as single dots, 3×3 coherence grid, green zone \|x\| ≤ 1 (compliance); in a mixed network TI rows are split by measurement type (fixed blue / indicative gold). |
| `plot_target_diagram(...)` | `target` | `target_plot` | Short-term target: **y = BIAS / D_short** (signed TI_B), **x = ±CRMSE / D_short** (sign from TI_R ≥ TI_SD → left, else right); grey unit disc marks the MQO compliance zone (\|TI\| ≤ 1); parameter panel (per type if mixed). `output_csv=` writes the per-station table (space-separated) alongside. |
| `plot_scatter_diagram(...)` | `scatter` | `yearly_scatter_plot` | Long-term scatter: **x = annual observed mean Ō**, **y = annual modelled mean M̄**, 1:1 line, acceptance corridor `O ± √(1+β²)·U(O)` (stations inside ⇔ MQI_long ≤ 1); side panel: MQI_long, long-term uncertainty parameters, SI_RMSE/B/R/SD. Requires a long-term MQO (raises `EvaltoolsError` otherwise, e.g. O3). `output_csv=` same as above. |
| `plot_taylor_diagram(...)` | `taylor` | `taylor_plot` | Taylor diagram (standard deviation, correlation `R`, CRMSE) of the stations. |
| `plot_radar_diagram(...)` | `radar` | `radar_plot` | Radar with **19 axes** (MQI_HD, MQI_YR, TI_B, TI_R, TI_σ, W-S / Wk-We / D-N × T/I/B, SI_B, SI_R, SI_σ, UT-UB, UB-RB). |
| `plot_bars_diagram(...)` | `bars` | `bars_plot` | Bars per station-type × area-type class (UT, UI, UB, RT, RI, RB, ST, SI, SB): observed means as bars, model means as dots; weighted means on the right. In a mixed network: two stacked subplots fixed / indicative. |
| `plot_dynamic_evaluation(...)` | `scatter_dyneval` | `dyneval_plot` | Dynamic evaluation in 3 panels (model Δ vs observed Δ: winter−summer `dWS_*`, weekday−weekend `dWkWe_*`, day−night `dDN_*`, the last only when the short-term aggregation is hourly), 1:1 line, Pearson R per panel. In a mixed network: indicative row (triangles) / fixed row (circles). |

### Eighth figure (per station)

| Function | `fmm_assess` figure | Topeval file | What it shows |
|---|---|---|---|
| `plot_station_timeseries(self, station, ...)` | `timeseries` | `timeseries_<station>` | **Hourly** observed / modelled series of the station (day and month bounds). Does not call `fmm_inputs`: uses neither indicators nor coefficients. Raises `EvaltoolsError` if the station is missing. |

### Interactive versions

| Function | Output |
|---|---|
| `fmm_plotly(self, output_file, kind='target', availability_ratio=.75, forecast_day=0, definition='aaqd', station=None, ...)` | Writes `output_file + '.html'` (plotly, `include_plotlyjs='cdn'`). `kind` ∈ `target`, `scatter`, `ts_report`, `taylor`, `radar`, `dyneval`, `bars`, `timeseries` (with `station=`) — same content as the matching static figure. `EvaltoolsError` if `kind` is unknown or plotly is missing. |

### Chain post-processing

| Function | Output |
|---|---|
| `fmm_benchmark(self, target_file=None, summary_file=None, output_csv=None, output_indicators=None, ...)` | Chains `plot_target_diagram(output_file=target_file)` + `plot_fairmode_summary(output_file=summary_file)` + optional writes of the per-station table (`output_csv`) and the 20 indicators (`output_indicators`, `{model}` format). No figure of its own: it is the minimal chain recipe (target + report + CSV + indicators). |

## 2. Indicator → figure mapping

| Indicator (20-row table) | Where to read it |
|---|---|
| `MQI_short` | target (parameter panel), radar (MQI_HD), report (`MQI_short`) |
| `MQI_long` | scatter (corridor / panel), radar (MQI_YR), report (`MQI_long`) |
| `TI_B`, `TI_R`, `TI_sigma` | target (axes), radar (axes 3-5), report |
| `SI_RMSE`, `SI_B`, `SI_R`, `SI_sigma` | report; `SI_B`/`SI_R`/`SI_sigma` also on the radar (axes 15-17), `SI_RMSE` report only |
| `MPI_UT-UB`, `MPI_UB-RB` | report (rows 10-11), radar (UT-UB, UB-RB); per station in `MPI_UT_UB` / `MPI_UB_RB` (only one of the two columns filled depending on the station class) |
| 9 cells `seasonal/week/day (industry/traffic/background)` | report (rows 12-20), radar (W-S, Wk-We, D-N axes); per station `coh_seasonal/week/day` |
| `dWS_*`, `dWkWe_*`, `dDN_*` | `dyneval_plot` (scatter_dyneval), and per station in `fairmode_scores` |
| `D_short`, `D_long` | per station in `fairmode_scores` (MQI denominators) |
| `RMSE`, `BIAS`, `CRMSE`, `R`, `sigma_O`, `sigma_M`, `O_bar`, `M_bar` | per station in `fairmode_scores`; scatter / Taylor / bars depending on the figure |

## 3. Private functions (internal)

| Function | Role |
|---|---|
| `_fmm()` | lazy import of `fmm_assess` (indicators, filters, aggregations, `uncertainty`, `Station`, `plots.*`), explicit error if missing. |
| `_add_method(cls)` | attaches the function as an `Evaluator` method (decorator). |
| `species_code(species)` | species name expected by `fmm_assess` (e.g. `NO2`, `PM25`). |
| `_meta(row, name, default)` | reads a station metadata with default (`station_type`, `area_type`...). |
| `_make_station(Station, code, row, measurement_type, species='')` | builds an `fmm_assess.io_startup.Station` from a row of `ev.stations`. |
| `_wide_frame(data)` | wide-format series (columns = stations, naive UTC index). |
| `_hourly_frames(self, forecast_day)` | returns `(hourly_obs, hourly_sim)` for the timeseries figure (without going through `fmm_inputs`). |
| `_rows(agg)` | the 20 report rows (name, value, `pass`) from the aggregate. |
| `_stations_frame(per_station, agg)` | builds the per-station table (33 columns) from the `PerStationResult`s and the aggregate distributions. |
| `_fig_ax(fig)` | `(fig, ax)` as evaltools expects, from a matplotlib `Figure`. |
| `_fmm_plot(func)` | decorator: `plt.rc_context` (autolayout disabled), `bbox_inches='tight'` save without extra margin, annotation, figure close. |

## 4. What the module does not do

- No formula, no coefficient, no table: everything lives in `fmm_assess`
  (`uncertainty_aaqd.csv`, `uncertainty_cen.csv`, `indicators.py`, `plots/`).
- No time-series computation (it reads the hourly series from the object).
- `cen.py` is only an alias of `fairmode.py` with `definition='cen'`
  (`cen_indicators`, `cen_report`, `cen_benchmark`, `cen_target`, `cen_scatter`,
  `cen_radar`, `cen_taylor`, `cen_bars`, `cen_dynamic_evaluation`,
  `cen_timeseries`).
