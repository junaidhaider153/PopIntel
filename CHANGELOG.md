# Changelog

All notable changes to **PopIntel (AI-Powered Country Population Intelligence System)** are documented in this file.

## [1.3.1-docs] - 2026-12-14
### Fixed
- **Survival convention (ADR-023):** Jan-1 stocks are person-years `L_x`, so ageing now uses stock ratios `L(x+1)/L(x)` with a `T100/T99` closure. The v1.3.0 `l`-ratio form made a stationary population drift (reproduced: 65+ share +0.4 pp, age 80 +1.9% after 30 years). Added a synthetic life-table fixture and an executable stationary-population spec test.
- **Sealed holdout:** `fold_3_holdout` is evaluated once; tuning, model choice and the SHAP model use folds 1–2 only (`model_selection_policy`).
- **Solo project:** removed every trainer/assignment dependency; `T0.3` is now a self-set decision (tier, finish date, LLM choice).
- **Docs honesty:** `ingest --sample` only works after T1.6 builds the (currently empty) `data/sample/`.
### Added
- UN download locations in `configs/sources.yaml` and `scripts/download_un_wpp.py` (resumable, `--check` HEAD mode, Togo update extraction); URL pattern marked unverified until you run `--check`.
- COVID-19, Ukraine refugee and Gulf migration shocks in `evaluation.known_shocks`, with a sensitivity row and model-card wording.
### Changed
- World Bank adapter moved from Phase 1 to Phase 3 (ticket `T4.0`); Demo 1 is UN-only. Phase 1 is 12–16 h, Phase 3 is 23–30 h; Demo 1 37–49 h, v0.1.0 94–127 h.
- Checker: sealed-holdout policy, download block and shock list validated; pytest `pythonpath` set.

## [1.3.0-docs] - 2026-12-11
### Fixed
- **Backtest validity:** origin 2015 + 10 years reached projected 2025; origins are now 2000/2005/2010/2013.
- **Conformal calibration:** defined a three-way fit/calibration/eval fold structure with inner and outer embargo.
- **Licence:** replaced AGPL PyMuPDF with `pypdf`; added `NFR-09` and a checker ban.
- **v1.2 error corrected:** the UN update zip does contain `WPP2024_Fertility_by_Age1_Medium_Update.csv` (not overlaid; rates unchanged).
- **Tooling:** shipped lint gate failed (E501, format); fixed and verified green; pytest-asyncio loop scope set.
- **Naming:** "MASE" replaced by `rel_mae_vs_persistence` (with bootstrap CI).
### Added
- `docs/DEVELOPMENT_PLAN.md` (tickets, hour ranges, tiers A-D), `docs/ANTIGRAVITY_GUIDE.md`, `docs/UI_SPEC.md`, `docs/PROJECT_REVIEW_v1.3.md`, `docs/templates/` model and data cards.
- 12 Antigravity skills in `.agents/skills/` (workflows were retired 1 Nov 2026); validated rules/skills in the checker.
- UN indicator map, derived indicators, country filters, committed sample-bundle spec, UN reference variants in `configs/sources.yaml`.
- Simulator specification: migration age schedule, mortality hazard-scale shift, country-specific replacement TFR, exact 3-run momentum decomposition, dividend window, oracle/frozen backtest modes.
- Evidence-bound claim auditor (`evidence_ref`) with precision-aware matching; `AGENT-05`, `DATA-08`, `FORE-06`, `NFR-08`, `NFR-09`; SRS traceability matrix.
- ADR-015 to ADR-022; schema `schema_meta`; executable schema tests and config-invariant evals.
### Changed
- Dependencies split into extras (base 32 packages); MLflow dropped; pandas 3.
- Shared `services/` layer; screens ship with their endpoints; FR-09, standalone classifiers deferred to v0.2.0.
- CI now runs integration and eval suites; consistency checker rewritten (fold arithmetic, requirement traceability, cross-references, version sync).

## [1.2.0-docs] - 2026-12-06
### Fixed
- **Legal/License fix:** Corrected `ihme_gbd_2021` license from `CC BY 4.0` to **IHME Free-of-Charge Non-Commercial User Agreement** (non-commercial only; redistribution prohibited) across `configs/sources.yaml`, `README.md`, and `docs/DATA_GOVERNANCE_AND_LINEAGE.md`.
- **Phantom UN update file removed:** Removed nonexistent `WPP2024_Fertility_by_Age1_Medium_Update.csv` from `configs/sources.yaml` (verified via UN `WPP2024_Release-Note-rev1.pdf` that fertility and mortality rates are unchanged in the Jan 2026 Togo update).
- **Missing SQL view added:** Added `CREATE OR REPLACE VIEW v_ml_observed_panel` to `sql/schema.sql` to match `docs/DATABASE_SCHEMA.md`.
- **Cross-doc drift eliminated:** Fixed dangling `§2.5` reference in `docs/TRD.md`, stale `FastMCP 2.x` in `docs/TDD.md`, `FR-01`–`FR-12` and `OPS` mismatches in `README.md`, `ADR-001`–`ADR-012` in `docs/ROADMAP.md`, and synced `.agents/rules/` with v1.2 APIs.
### Added
- Open-access **Wittgenstein Centre / IIASA WIC 2023 v3.3 (`wcde_v3`, Zenodo `doi:10.5281/zenodo.20447835`)** as default Phase 6 multi-agency forecast comparator (`ADR-014`).
- Verified FastMCP 4.x `combine_lifespans` pattern (`from fastmcp.utilities.lifespan import combine_lifespans`), DuckDB 2.0 exact FTS syntax (`INSTALL AND LOAD fts`, `PRAGMA create_fts_index`, `match_bm25`), FastEmbed `0.9.1` verification, and dual World Bank aggregate filter (`region.id != "NA"` and `region.value != "Aggregates"`).
- Expanded `scripts/check_consistency.py` guards for `v_ml_observed_panel`, IHME license compliance, rate-file update overlays, stale `FastMCP 2.x` / `§2.5` strings, and README-vs-PRD FR alignment.

## [1.1.0-docs] - 2026-12-06
### Fixed
- `pyproject.toml` TOML syntax error that broke `make check`, installs and CI.
- Corrupted LaTeX (control characters) in TRD, AI Agent Architecture, Database Schema and Testing Strategy docs.
- Stale dependency windows (`duckdb<2`, `fastmcp<3`); re-pinned to versions verified in a clean environment.
- PydanticAI `result_type` -> `output_type`; FastMCP mount path (`http_app(path="/")` at `/mcp`).
- Data sources: gzipped file names, Complete (single-year) life tables, Togo interim-update overlay files.
- Contradictory latency budgets reconciled (5 ms design / 20 ms SLO / 50 ms CI guard).
### Added
- `docs/MVP_FAST_TRACK.md` (vertical-slice build order, Day-1 checklist), `docs/RESEARCH_AND_VERIFICATION.md`, ADR-013, Slice 2 prompt.
- Consistency checker rules: control characters, banned stale APIs, abridged life tables, gz file names.
### Changed
- ML benchmark explicitly requires `--full` data; `sklearn.cluster.HDBSCAN` replaces the separate `hdbscan` package; claim auditor ledger includes tool inputs; conformal exchangeability caveat added.

## [1.0.0-docs] - 2026-12-06
### Added
- Complete development-ready documentation suite: PRD, TRD, TDD, SRS, ROADMAP, ARCHITECTURE, AI_AGENT_ARCHITECTURE, DATABASE_SCHEMA, API_DOCUMENTATION, TESTING_STRATEGY, DATA_GOVERNANCE_AND_LINEAGE, and ADR Decision Log (ADR-001 to ADR-012).
- AI coding agent governance: `AGENTS.md`, `.agents/rules/` (4 scoped rule modules), and `ANTIGRAVITY_MASTER_PROMPT.md` (Phase 1-6 execution prompts).
- Executable single-source-of-truth configs (`configs/sources.yaml`, `configs/modeling.yaml`, `configs/agent.yaml`), DuckDB/Postgres-portable DDL (`sql/schema.sql`), `pyproject.toml`, `Makefile`, CI workflow, and `scripts/check_consistency.py`.
- Key scientific upgrades over initial research draft: hard `<=2023` UN WPP 2024 historical cutoff, mandatory 5-year embargo gap in rolling-origin splits, DuckDB + Parquet zero-daemon analytical engine, NumPy Leslie-matrix cohort-component simulator, MAPIE conformal prediction intervals, HDBSCAN/GMM + Demographic Twin trajectory clustering, PydanticAI + FastMCP dual interface, and deterministic numeric claim auditing.
