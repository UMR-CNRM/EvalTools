"""
F5-runnable entry point for Spyder.

Edit ``CONFIG_PATH`` below to point at your run.yaml and press F5.
Figures appear in the Plots pane and on disk under ``outputs.dir``.

From the IPython console:

    from fmm_assess.pipeline import run_assessment
    res = run_assessment("./run.yaml")
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from fmm_assess.pipeline import run_assessment

CONFIG_PATH = Path("../../other_stuff/sample_data_50stations/run_ModCsv_assessment.yaml")    # ← edit this path

def main(config_path: Path = CONFIG_PATH) -> int:
    # Also log to stdout while running interactively.
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logging.getLogger("fmm_assess").addHandler(sh)
    logging.getLogger("fmm_assess").setLevel(logging.INFO)

    results = run_assessment(config_path)
    a = results.aggregate
    print()
    print(f"=== {results.config.run_id} ({results.config.pollutant} {results.config.year}, "
          f"uncertainty={results.config.uncertainty_def}) ===")
    print(f"N stations               = {a.n_stations}")
    print(f"MQI_short(90th-pctl)     = {a.MQI_short_p90:.3f}   "
          f"({'PASS' if a.MQO_short_pass else 'FAIL'})")
    print(f"MQI_long (90th-pctl)     = {a.MQI_long_p90:.3f}   "
          f"({'PASS' if a.MQO_long_pass  else 'FAIL'})")
    print(f"TI_B  (90th)             = {a.TI_B_p90:.3f}   "
          f"({'PASS' if a.TI_B_pass else 'FAIL'})")
    print(f"TI_R  (90th)             = {a.TI_R_p90:.3f}   "
          f"({'PASS' if a.TI_R_pass else 'FAIL'})")
    print(f"TI_σ  (90th)             = {a.TI_sigma_p90:.3f}   "
          f"({'PASS' if a.TI_sigma_pass else 'FAIL'})")
    print(f"SI_RMSE                  = {a.SI_RMSE:.3f}   "
          f"({'PASS' if a.SI_RMSE_pass else 'FAIL'})")
    print(f"SI_B                     = {a.SI_B:.3f}   "
          f"({'PASS' if a.SI_B_pass else 'FAIL'})")
    print(f"SI_R                     = {a.SI_R:.3f}   "
          f"({'PASS' if a.SI_R_pass else 'FAIL'})")
    print(f"SI_σ                     = {a.SI_sigma:.3f}   "
          f"({'PASS' if a.SI_sigma_pass else 'FAIL'})")
    print(f"MPI_UB-RB                = {a.MPI_UB_RB:.3f}   "
          f"({'PASS' if a.MPI_UB_RB_pass else 'FAIL'})")
    print(f"MPI_UT-UB                = {a.MPI_UT_UB:.3f}   "
          f"({'PASS' if a.MPI_UT_UB_pass else 'FAIL'})")
    print()
    print("Temporal coherence MPIs (rows: seasonal/week/day, cols: industry/traffic/background):")
    print(a.MPI_coherence.round(3).to_string())
    print()
    print(f"Outputs written to: {results.config.outputs.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
