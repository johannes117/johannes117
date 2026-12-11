# Bay Area: where to live (data analysis)

ZIP-level scoring of Bay Area neighborhoods for renting (short term) and owning (long term).

Pipeline: `build_panel.py DATA_DIR out` → `analyze.py DATA_DIR out` → `report.py` (writes `out/report.html`).

Inputs: Zillow ZORI/ZHVI by ZIP, Census ACS 2024 5-year summary files + ZCTA gazetteer/boundaries,
BART GTFS, SFPD incident reports (data.sf.gov), CA DOJ OpenJustice crimes 2024, CAASPP 2025 results.

Household incomes and the work location are read from a local `household.json` (git-ignored):
`{"income_1": ..., "income_2": ..., "base_1": ..., "work_lat": ..., "work_lon": ..., "work_label": "...", "work_desc": "..."}`
