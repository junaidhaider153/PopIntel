# Project Review v1.3 — Findings and Resolutions

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Method:** read every document, config, SQL and script; executed the scaffold gates; resolved the dependency set with `uv`; ran library API checks in a clean environment; verified Antigravity and UN WPP facts against their official pages (details: `docs/RESEARCH_AND_VERIFICATION.md`).

## 1. Verdict
The v1.2 package was unusually strong on governance, leakage discipline and grounding. It was **not yet development-ready** for one person shipping fast: it contained several specification holes that would have caused rework in Phases 1–3, one scientific error (a backtest reaching projected years), one licence conflict, and a scope plan that was optimistic and back-loaded. All items below are resolved in v1.3 unless marked deferred.

## 2. Findings
| ID | Sev | Area | Finding | Resolution |
| :-: | :-: | :--- | :--- | :--- |
| F-01 | High | Science | Simulator backtest origin 2015 + 10 years ends in 2025, a UN **projection** year | Origins `2000/2005/2010/2013`; checker asserts `origin + horizon <= 2023` (ADR-018) |
| F-02 | High | Science | Conformal calibration undefined; "preceding fold" does not exist for fold 1 | Three-way folds: fit / 5-origin calibration / eval with inner and outer embargo; checker-enforced (ADR-017) |
| F-03 | High | Data | `--sample` must work offline, yet datasets may not be committed and the sample was "extracted" from data that would not exist | Committed `data/sample/` parquet (<= 15 MB) built once from the first full ingest; synthetic fixtures for tests (ADR-016) |
| F-04 | High | Data | No UN column to indicator mapping; `tfr`, `median_age`, `srb`, `nrr`, etc. had no declared source | `un_indicator_map` + `derived_indicators` in `configs/sources.yaml`; header assertions at ingest |
| F-05 | High | Legal | PyMuPDF is AGPL-3.0 inside an MIT project (hosted API / Docker image obligations) | `pypdf` (BSD-3); banned by the checker; `NFR-09` (ADR-021) |
| F-06 | High | Data | v1.2's "phantom file" correction was itself wrong: the UN update zip **does** list `WPP2024_Fertility_by_Age1_Medium_Update.csv` (revised Togo birth counts) | Corrected; still not overlaid because only ASFR rates are used and they are unchanged |
| F-07 | High | Tooling | Shipped `make lint` failed (3 x E501, format drift) so CI was red on day one; pytest-asyncio loop-scope warning | Scripts rewritten lint-clean; `asyncio_default_fixture_loop_scope` set; gates verified green |
| F-08 | High | Simulator | WPP publishes **no migration by age**; the cohort table assumed it | Configured piecewise age schedule applied to UN total net migrants; echoed as an assumption (ADR-018) |
| F-09 | High | AI | Number-bag auditing accepts the right number for the wrong country/year; flat 1.5% tolerance accepts wrong large values | Evidence-bound `key_figures` + precision-aware matching; honest limits documented (ADR-020) |
| F-10 | Med | Data | Units (UN thousands) and stock timing (Jan-1 vs mid-year) unspecified; accounting identity only exact for Jan-1 stocks | Conventions section; `DATA-08`; persons and Jan-1 everywhere (ADR-017) |
| F-11 | Med | Science | "MASE" was a misnomer (ratio to persistence MAE of the same eval set) | Renamed `rel_mae_vs_persistence`; banned term in checker |
| F-12 | Med | Simulator | `life_expectancy_delta_years` had no mechanism | Hazard-scale shift solved by bisection (TRD §4.5) |
| F-13 | Med | Simulator | Momentum decomposition not additive; replacement TFR fixed at 2.1 | Exact three-run telescoping decomposition; replacement TFR from `NRR` |
| F-14 | Med | Data | DuckDB silently renames `Lx` to `Lx_1` (case-insensitive); whole-file pandas loads risk OOM on 25 M-row ASFR | DuckDB-native reads with explicit `names=[...]`; `NFR-08` |
| F-15 | Med | Data | `ISO2_code == "NA"` (Namibia) is NA-coerced by naive readers | Join on ISO3; documented pitfall |
| F-16 | Med | Data | `is_sovereign_entity` had no derivation | Rule + `country_filters` (list + population floor) |
| F-17 | Med | Architecture | Agent tools, MCP wrappers and REST handlers implied three implementations; "service functions" had no module | Shared `services/` + `models.py` (ADR-019) |
| F-18 | Med | Packaging | Base install pulled all ML libraries (~380 packages incl. unused MLflow, full `pydantic-ai`) so early slices were slow to install | Extras per slice; base 32 packages, all 145; MLflow dropped (ADR-015) |
| F-19 | Med | CI | CI ran unit tests only while the Definition of Done required integration and evals | CI runs consistency, lint, types, unit, integration, evals |
| F-20 | Med | AI | 45 s timeout and default 7B local model unrealistic on CPU; no output-mode fallback | Per-provider timeouts; `tool`/`prompted` modes; Phase 4 spike gate |
| F-21 | Med | ML | SHAP undefined when Ridge wins | Explain best tree model; show grouped Ridge coefficients |
| F-22 | Med | Simulator | Dividend-window definition ambiguous | Precise set definition with config constants |
| F-23 | Med | API | Global Overview screen had no endpoint; missing `input_out_of_bounds`/`not_ready` codes | Added indicator snapshot endpoint and codes; UI spec |
| F-24 | Med | Plan | Hours optimistic for one person; 7-screen UI back-loaded; deferrable items not decided | Tiers A–D, honest ranges, screens ship with endpoints, FR-09 deferred (ADR-015) |
| F-25 | Med | Antigravity | Workflows retired 1 Nov 2026; prompts were one giant paste | 12 skills; rules validated; guide (ADR-022) |
| F-26 | Low | Docs | README promised SRS "traceability" that did not exist | Matrix added; checker enforces ID coverage in SRS and plan |
| F-27 | Low | Science | Vintage (revision) leakage not stated | Caveat in TRD, config, templates, rules |
| F-28 | Low | Retrieval | DuckDB FTS needs network on first install (failed offline) | In-process BM25 default; FTS optional |
| F-29 | Low | Tooling | pandas is 3.x (string dtype, copy-on-write) | `pandas>=3.0`; documented in rules and tests |
| F-30 | Low | Simulator | Sex ratio at birth fixed at 1.05 although UN publishes `SRB` per country-year | `use_country_srb` |
| F-31 | Low | Docs | Illustrative examples (e.g. a named twin pair) could be mistaken for results | Marked illustrative |
| F-32 | Low | Data | WCDE record versions drift; DOI not re-verified | `pin_required`; DOI marked "confirm"; deferred to v0.2.0 |
| F-33 | Low | DX | `make` absent on Windows | Documented WSL2 and direct commands |
| F-34 | Low | Security | No auth, retrieved text can carry prompt injection | Localhost binding, untrusted-retrieval rule, ADR-011 trigger kept |
| F-35 | Low | ML | Twin finder could return the country itself | `twin_exclude_same_country` |
| F-36 | Low | ML | No uncertainty on "model beats persistence" | Paired country-block bootstrap CI |

## 2b. Follow-Up Findings (v1.3.1, 2026-12-14)
| ID | Sev | Finding | Resolution |
| :-: | :-: | :--- | :--- |
| F-37 | Med | Download URLs absent from config | `download` block + `scripts/download_un_wpp.py` (`--check`); pattern unverified from the sandbox |
| F-38 | Med | Survival convention mixed `l`-ratio ageing with stock-based births; stationary populations drift (reproduced) | Stock ratios `L(x+1)/L(x)` + `T100/T99` closure; life-table stationary test; ADR-023 |
| F-39 | Med | Fold 3 not sealed: SHAP model chosen on it; no tuning policy | `model_selection_policy`; fold 3 evaluated once |
| F-40 | Low | World Bank adapter on the Demo 1 path | Moved to Phase 3 (T4.0); Phase 1 now 12–16 h |
| F-41 | Low | COVID-19 absent from known shocks | `known_shocks` + sensitivity row + model-card wording |
| F-42 | Low | README quickstart implied `--sample` works from a fresh clone | Documented: works only after T1.6 builds `data/sample/` |
| F-43 | Low | Trainer-brief dependency (solo project) | Removed; T0.3 is a self-set decision |

## 3. Deliberately Left Unchanged (Already Good)
The 2023 cutoff rule and `observation_type` model; DuckDB-only zero-daemon core; precedence order (AGENTS → configs → SQL/TRD → SRS → roadmap); persistence + momentum baselines; single PydanticAI orchestrator with fail-closed abstention; API-only UI (ADR-012) and thin-API-early build order (ADR-013); World Bank aggregate exclusion and lineage disclosure; IHME legal boundary; MAPIE v1 and `output_type` usage (re-executed and confirmed).

## 4. Open Items for the Developer
1. First full ingest validates the `un_indicator_map` column names and the life-table identity checks (Phase 1).
2. The oracle-mode tripwire (2.0%) is provisional; record the measured value and adjust with an ADR note.
3. Pick your target tier and finish date (`T0.3`).
4. World Bank API behaviour was not re-verifiable from the review sandbox; the Phase 1 live probe closes it.
