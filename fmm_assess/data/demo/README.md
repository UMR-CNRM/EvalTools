# mqor demo dataset

Verbatim copies of the demo files used in the `mqor` R package
(`mqor::demo_longterm`, `mqor::demo_shortterm`).

Source:
https://code.europa.eu/jrcairqualitymodelling/mqor/-/tree/main/data-raw

Used by `fmm_assess/tests/test_mqor_demo.py` to cross-check that this
Python implementation produces the same numerical indicators as the
mqor R reference on this fixed dataset.

## Files

- `demo_longterm.csv`  — 15 stations, PM10, one annual mean per station
  (columns: `site,obs,mod`).
- `demo_shortterm.csv` — 15 stations × 5 daily values for PM10
  (columns: `site,obs,mod`; rows in mqor are tagged with a `date`
  running 2025-01-01..2025-01-05).

Both correspond to PM10 fixed measurements (`type = "fixed"` in mqor),
year 2025 (matching the technical-specification appendices the mqor
authors cite as the source of these numbers).
