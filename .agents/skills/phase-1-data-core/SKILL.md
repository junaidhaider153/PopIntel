---
name: phase-1-data-core
description: "Phase 1 of PopIntel: DuckDB store, UN WPP adapter, Pandera contracts, committed 15-country sample bundle, demographic accounting and the Typer CLI. UN data only; World Bank comes in Phase 3. Use for tickets T1.1 to T1.4 and T1.6 to T1.8."
---
# /phase-1-data-core — Data Core & Accounting, UN only (tickets T1.1–T1.4, T1.6–T1.8, 12–16 h)

Read: `docs/DEVELOPMENT_PLAN.md` (Phase 1), `docs/DATABASE_SCHEMA.md`, `docs/DATA_GOVERNANCE_AND_LINEAGE.md` (§3–§4), `docs/TDD.md` (§3.0–§3.2), `docs/TRD.md` (§2–§3.1), `configs/sources.yaml`.

Work ticket by ticket; present a file-by-file plan first and run `make gate` after each ticket.

1. `config.py` typed loader (T1.1). 2. `db/store.py` + `schema_meta`, read-only serving mode, `fetch_ml_panel` guard raising `ProjectedDataForbiddenError` for cutoff > 2023 (T1.2). 3. `data/contracts.py` with `import pandera.pandas as pa` (T1.3).
4. `data/adapters/un_wpp.py` (T1.4): DuckDB `read_csv` on `*.csv.gz` with **explicit `names=[...]`** (life-table `lx` and `Lx` collide), `LocTypeName = 'Country/Area'` pushdown, thousands to persons, Jan-1 stocks, year tagging (`<=2023` estimated, `>=2024` projected, drop `>2100`), Togo overlay on count tables only, header assertions from `un_indicator_map`, life-table identity checks (`Tx(x)-Tx(x+1)==Lx(x)`, `ex(0)==Tx(0)/lx(0)`, 1e-6) and stock ratios `S(x)=Lx(x+1)/Lx(x)` with the `Tx(100)/Tx(99)` closure (ADR-023), SHA-256 manifests. **Measure and record peak RAM and wall time** (`NFR-08`). Never load a whole UN file into pandas.
5. (T1.5 is unused: the World Bank adapter moved to Phase 3 as T4.0, because the Demo 1 screens are UN-only.)
6. `sample_builder.py` + `popintel build-sample` + `--sample` loader + synthetic fixtures (T1.6). `data/sample/` is empty until you run `popintel build-sample` after the first successful full UN ingest; commit the result (<= 15 MB). `ingest --sample` only works after this ticket.
7. `analytics/accounting.py`, `comparisons.py` (T1.7): identity checked for years <= 2022, growth, dependency ratios, % vs absolute change.
8. CLI `ingest`, `quality-report`, `compare`, `build-sample` and `reports/data_quality.json` (T1.8).

Rules: no business logic outside `src/popintel/`; no zero-imputation; ISO3 joins only. Do not download data without asking; the user runs `scripts/download_un_wpp.py` (`--check` first).

Exit gate: `make gate` green, after T1.6, `popintel ingest --sample` builds the DB in < 60 s offline, `popintel compare PAK JPN --start 2000 --end 2023` prints % and absolute change, data quality report written.
