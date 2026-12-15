# Software Requirements Specification (SRS) — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Owner:** Junaid Haider  
**Priority Legend:** **M** = Mandatory MVP (v0.1.0) · **E** = Stretch inside v0.1.0 (build only if the core is green) · **X** = Deferred to `v0.2+` (ADR-015)  
**Verification Legend:** **T** = Automated Test · **I** = Artifact/Report Inspection · **D** = Live Demo · **A** = Statistical Analysis  
**Binding Language:** *"shall"* denotes a binding requirement. Executable constants live in `configs/*.yaml` and override prose if any drift occurs.

---

## 1. Functional Requirements

### 1.1 Data Ingestion, Provenance & Governance (`DATA`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `DATA-01` | The system shall ingest UN WPP 2024 gzipped (`*.csv.gz`) demographic indicators, single-year Jan-1 age-sex cohorts (`0..100+`), single-age ASFR and complete (single-year) life tables via explicit column names (DuckDB-native CSV reader; `lx`/`Lx` collide case-insensitively), applying the Togo interim-update overlay to count tables only, tagging `year <= 2023` as `estimated` and `year >= 2024` as `projected`. | M | T, I |
| `DATA-02` | The system shall ingest configured World Bank WDI indicators via Indicators API v2 and reject all regional/income aggregates where `region.id == "NA"` or `region.value == "Aggregates"`. | M | T |
| `DATA-03` | The system shall provide a deterministic offline `--sample` bundle covering the 15 configured countries: a committed parquet (`data/sample/`, `<= 15 MB`, SHA-256 manifest) built once by `popintel build-sample` from a full ingest, plus synthetic fixtures for unit tests, so fresh clones and CI run without network calls or API keys. The sample supports API, UI, simulator and test workflows only; the ML benchmark (`MODEL-*`) requires `popintel ingest --full`. | M | T, D |
| `DATA-04` | The system shall validate every ingested table against Pandera schemas (`contracts.py`), rejecting negative populations, invalid ISO-3 codes, duplicate composite keys, or silent zero-imputation of missing values. | M | T |
| `DATA-05` | The system shall record SHA-256 checksums, publisher, license, release version, and retrieval timestamp in `data_sources` and `data/manifests/`, and track upstream shared provenance in `indicator_lineage`. | M | T, I |
| `DATA-06` | The system shall generate a reproducible `reports/data_quality.json` summarizing country coverage, year spans, and missingness rates per indicator. | M | I |
| `DATA-07` | The system shall support an open-access Wittgenstein Centre WIC 2023 v3.3 adapter (`source_id = 'wcde_v3'`) and an optional non-commercial local-file IHME GBD 2021 adapter (`source_id = 'ihme_gbd_2021'`, never redistributing IHME files). Deferred to `v0.2.0`. | X | T, D |
| `DATA-08` | Every adapter shall normalise units and conventions before storage: UN thousands to persons, `Time` to `year`, population stocks as Jan-1 values (`TPopulation1Jan`), flows as calendar-year values, ISO3 as the join key (never NA-coerced ISO2), and shall assert the published column names on every run. | M | T |

### 1.2 Demographic Accounting & Feature Engineering (`FEAT`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `FEAT-01` | The system shall compute exact demographic accounting components ($B$, $D$, $NM$, $A$), annual growth rate, annualized 5-year growth, absolute change, and youth/old-age/total dependency ratios. | M | T |
| `FEAT-02` | Every country comparison output shall report both percentage growth rate and absolute population change over identical year windows, flagging age-structure caveats on crude death/birth rates. | M | T, D |
| `FEAT-03` | The feature builder shall compute lags (`1, 5, 10` years) and rolling statistics (`5, 10` years) using strictly `<= origin_year` values and shall raise an error if any `projected` or `year > 2023` observation enters the ML panel. | M | T |
| `FEAT-04` | The feature pipeline shall execute a VIF collinearity audit on training features and log flagged pairs (`VIF > 10.0`). | M | I, A |

### 1.3 Cohort-Component Simulation & Momentum (`FORE`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `FORE-01` | The system shall implement a vectorized NumPy single-year (`0..100+`) age-sex Leslie cohort-component simulator supporting configurable TFR convergence target, annual net migration shocks, and mortality shifts. | M | T, D |
| `FORE-02` | The simulator shall compute an exact additive **Demographic Momentum Decomposition** from three runs (baseline B, baseline without migration B0, instant-replacement-without-migration M, where replacement TFR is country-specific from `NRR = 1`): momentum = `P_M - P0`, fertility-above-replacement = `P_B0 - P_M`, migration = `P_B - P_B0`; terms sum to `P_B - P0`. | M | T, D |
| `FORE-03` | The simulator shall calculate the **Demographic Dividend Window** (peak working-age `15–64` share year and favorable dependency-ratio span). | M | T |
| `FORE-04` | The system shall backtest the cohort simulator over a 10-year horizon from origins `2000`, `2005`, `2010`, `2013` (every `origin + 10 <= 2023`) in two modes, `oracle_rates` (engine validity) and `frozen_rates` (the momentum baseline), against observed UN WPP Jan-1 cohorts and persist metrics to `reports/simulator_backtest.json`. | M | T, A |
| `FORE-05` | The system shall provide a Multi-Agency Forecast Disagreement endpoint comparing UN WPP 2024 Medium vs. Wittgenstein Centre WIC 2023 v3.3 (SSP2) and optional user-supplied IHME GBD 2021 projections. Deferred to `v0.2.0`. | X | T, D |
| `FORE-06` | The system shall cross-check simulator scenarios against the official UN variants `Instant replacement zero migration` and `Momentum` (2024-2100, reference only, never ML ground truth) and report total-population and age-structure deviations. | E | T, A |

### 1.4 Machine Learning, Conformal Intervals, Clustering & XAI (`MODEL` / `XAI`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `MODEL-01` | The splitter shall enforce a mandatory 5-year embargo gap across rolling-origin folds (`2008`, `2013`, `2018`) with a three-way structure per fold (fit origins `<= fit_origin_end`, a 5-origin calibration window, inner embargo between them, outer bound `eval - 5`) and execute a separate 5-fold country `GroupKFold` audit reported as non-temporal. | M | T |
| `MODEL-02` | Every ML benchmark shall evaluate `persistence_baseline` and `demographic_momentum_baseline` alongside Ridge, Random Forest, LightGBM, and XGBoost on annualized 5-year growth and growth acceleration targets, report `rel_mae_vs_persistence` with a paired country-block bootstrap CI, and print the worst-error country-years; hyperparameters and model choice are fixed on folds 1–2 and the final fold is evaluated once. | M | T, A |
| `MODEL-03` | The selected regression model shall be wrapped with `MAPIE` v1 split-conformal intervals (80% / 90%) calibrated on the fold's calibration window, reporting empirical coverage and width on the evaluation origin and never describing coverage as guaranteed. | M | T, A |
| `MODEL-04` | Growth classes (`negative`, `low`, `moderate`, `high`) shall be derived from the regression output using the thresholds in `configs/modeling.yaml`, reporting Macro F1, per-class recall, confusion matrix and Brier score against the majority and persistence-class baselines. Standalone classifier models are deferred to `v0.2.0`. | M | T, A |
| `MODEL-05` | The clustering module shall apply Yeo-Johnson + `RobustScaler` preprocessing, benchmark HDBSCAN, GMM, and K-Means, and implement the 20-year **Demographic Twin Trajectory Finder**. | M | T, D |
| `MODEL-06` | All trained model bundles shall be registered in `model_registry` with SHA-256 checksums, feature schemas, metrics, and `trained_cutoff_year <= 2023`. | M | T, I |
| `XAI-01` | The explainability module shall compute local and global TreeSHAP attributions aggregated into the 5 configured orthogonal domain groups, paired with raw feature values and explicit non-causal disclaimers. | M | T, D |

### 1.5 AI Agent, Hybrid RAG & Claim Auditor (`AGENT`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `AGENT-01` | The RAG subsystem shall index methodology PDFs via `pypdf` and execute hybrid retrieval: in-process BM25 (DuckDB FTS optional) + dense vectors (`FastEmbed` `BAAI/bge-small-en-v1.5`) fused by Reciprocal Rank Fusion, treating retrieved text as untrusted data. | M | T |
| `AGENT-02` | The PydanticAI orchestrator shall answer demographic queries strictly by invoking deterministic DuckDB/Python tools and methodology RAG, returning a validated `GroundedAnswer` schema. | M | T, D |
| `AGENT-03` | The deterministic **Numeric Claim Auditor** shall verify 100% of numeric tokens in generated answers: Stage A binds every `key_figures` entry to a ledger value via `evidence_ref`; Stage B matches prose numbers to verified figures at their printed precision (tolerance only after an approximate qualifier); it shall block forbidden causal phrases and fail closed (`audit_status = "abstained"`) after at most 1 repair pass. | M | T |
| `AGENT-04` | The AI agent shall support local Ollama models by default (zero paid API keys) while allowing drop-in Gemini, OpenAI, or Anthropic providers via environment configuration. | M | T, D |
| `AGENT-05` | Tool functions shall return pre-computed derived values (differences, ratios, shares) and typed payloads with stable JSON paths, so the model never needs in-token arithmetic and every figure is addressable by `evidence_ref`. | M | T |

### 1.6 API, MCP Server & User Interface (`API` / `UI`)
| ID | Requirement | Pri | Ver |
| :--- | :--- | :---: | :---: |
| `API-01` | FastAPI shall expose all documented `/v1/...` endpoints with Pydantic v2 validation, provenance metadata envelopes (`source_ids`, `year_range`, `observation_types`), typed error codes (including `input_out_of_bounds` and `not_ready`), and shared service-layer calls (no logic in routers). | M | T, D |
| `API-02` | FastMCP shall expose 7 purpose-built analytical/simulation tools and 2 read-only resources mounted at `/mcp` inside FastAPI and runnable standalone via `popintel mcp` (`stdio`). | M | T, D |
| `UI-01` | The Streamlit + Plotly MVP dashboard shall provide 7 analytical screens (each added in the same slice as its endpoint, see `docs/UI_SPEC.md`) communicating exclusively with FastAPI over HTTP (zero DuckDB/ML imports in `src/popintel/ui/`). | M | T, D |
| `UI-02` | Every chart and forecast display shall visually distinguish `estimated (<=2023)` from `projected (>=2024)` values and display source attribution, assumptions, and uncertainty bands. | M | D, I |

---

## 2. Non-Functional Requirements (`NFR`)

| ID | Category | Requirement | Target |
| :--- | :--- | :--- | :--- |
| `NFR-01` | Performance | Single-country 50-year Leslie cohort simulation latency on CPU | `< 20 ms` (p95) |
| `NFR-02` | Performance | Standard REST analytical endpoints (`/v1/countries/*`, `/v1/compare`) | `< 200 ms` (p95) |
| `NFR-03` | Reliability | Unverified numeric claims leaking past `NumericClaimAuditor` | `0` (100% fail-closed) |
| `NFR-04` | Portability | Full local test suite + `--sample` workflow without external DB servers or paid API keys | 100% pass on Linux CI (Python 3.12); macOS/Windows supported best-effort |
| `NFR-05` | Code Quality | Static type checking (`mypy --strict src`), linter (`ruff`), and consistency script (`make check`) | 0 errors in CI |
| `NFR-06` | Security | Parameterized DuckDB queries only; secrets never logged or committed; strict CORS & input bounds | 100% enforced |
| `NFR-07` | Maintainability | Automated test coverage across core domain modules (`data`, `analytics`, `simulation`, `ml`, `agent/auditor`) | `>= 80%` line coverage |
| `NFR-08` | Resource budget | Full ingest and DB build on an 8 GB laptop using DuckDB-native CSV reads (no whole-file pandas loads); targets to be measured in Phase 1 and recorded | RAM `< 4 GB` peak; build `< 15 min` (provisional) |
| `NFR-09` | Licensing | Default install contains only permissive-licensed runtime dependencies (MIT/BSD/Apache); no AGPL/GPL packages | 0 violations (`check_consistency.py`) |

---

## 3. Traceability Matrix

Every requirement maps to a module, a verifying test and the ticket(s) in `docs/DEVELOPMENT_PLAN.md`. `check_consistency.py` fails if an ID is missing here or from the plan.

| ID | FR | Primary module(s) | Verifying test / artifact | Ticket |
| :--- | :---: | :--- | :--- | :---: |
| `DATA-01` | FR-01 | `data/adapters/un_wpp.py` | `test_data_contracts.py`, `data_quality.json` | T1.4 |
| `DATA-02` | FR-01 | `data/adapters/world_bank.py` | aggregate-rejection test | T4.0 |
| `DATA-03` | FR-01 | `data/adapters/sample_builder.py`, `cli.py` | sample-size + ingest-sample test | T1.6 |
| `DATA-04` | FR-01 | `data/contracts.py` | Pandera contract tests | T1.3 |
| `DATA-05` | FR-01 | `data/base.py`, `db/store.py` | manifest + lineage tests | T1.2, T1.4 |
| `DATA-06` | FR-01 | `cli.py quality-report` | `reports/data_quality.json` | T1.8 |
| `DATA-07` | FR-09 | `data/adapters/wcde.py`, `ihme.py` | deferred (v0.2.0) | T8.1 |
| `DATA-08` | FR-01 | all adapters | unit-conversion + header-assert tests | T1.4 |
| `FEAT-01` | FR-02 | `analytics/accounting.py` | `test_accounting.py` | T1.7 |
| `FEAT-02` | FR-02 | `analytics/comparisons.py` | comparison tests, demo | T1.7 |
| `FEAT-03` | FR-04 | `features/builder.py` | origin-safe lag test | T4.1 |
| `FEAT-04` | FR-05 | `features/builder.py` | `feature_collinearity.json` | T4.1 |
| `FORE-01` | FR-03 | `simulation/leslie.py` | `test_leslie.py` invariants | T2.1, T2.2 |
| `FORE-02` | FR-03 | `simulation/momentum.py` | decomposition-sums test | T2.3 |
| `FORE-03` | FR-03 | `simulation/momentum.py` | dividend-window tests | T2.3 |
| `FORE-04` | FR-03 | `simulation/backtest.py` | `simulator_backtest.json` | T2.4 |
| `FORE-05` | FR-09 | `services/forecast.py` | deferred (v0.2.0) | T8.1 |
| `FORE-06` | FR-03 | `simulation/backtest.py` | UN-variant cross-check report | T2.6 |
| `MODEL-01` | FR-04 | `ml/splits.py` | embargo + calibration assertions | T4.2 |
| `MODEL-02` | FR-04 | `ml/baselines.py`, `ml/train.py` | `ml_benchmark.md` | T4.3, T4.4 |
| `MODEL-03` | FR-04 | `ml/train.py` | conformal coverage test | T4.5 |
| `MODEL-04` | FR-04 | `ml/train.py` | class-metric tests | T4.5 |
| `MODEL-05` | FR-06 | `ml/clustering.py` | twin + cluster tests | T4.7 |
| `MODEL-06` | FR-04 | `ml/train.py`, `db/store.py` | registry checksum test | T4.4 |
| `XAI-01` | FR-05 | `ml/explain.py` | grouped-SHAP additivity | T4.6 |
| `AGENT-01` | FR-07 | `rag/` | retrieval tests (stub embedder) | T5.5 |
| `AGENT-02` | FR-07 | `agent/orchestrator.py` | integration + demo | T5.4 |
| `AGENT-03` | FR-07 | `agent/auditor.py` | `test_claim_auditor.py` (30+ cases) | T5.2 |
| `AGENT-04` | FR-07 | `agent/orchestrator.py` | provider spike + needs_llm tests | T5.3 |
| `AGENT-05` | FR-07 | `services/`, `agent/tools.py` | ledger-path tests | T5.1 |
| `API-01` | FR-08 | `api/`, `services/` | `test_api_and_mcp.py` | T3.1, T3.2 |
| `API-02` | FR-08 | `mcp/server.py` | in-memory MCP client tests | T6.1 |
| `UI-01` | FR-08 | `ui/` | `test_ui_decoupling.py`, demo | T3.3, T6.3 |
| `UI-02` | FR-08 | `ui/` | visual inspection, `docs/UI_SPEC.md` | T3.3, T6.3 |
| `NFR-01` | - | `simulation/leslie.py` | latency test | T2.5 |
| `NFR-02` | - | `api/` | latency test | T6.4 |
| `NFR-03` | - | `agent/auditor.py` | eval suite | T5.2 |
| `NFR-04` | - | CI | clean-room run | T7.3 |
| `NFR-05` | - | repo | `make gate` | T0.1 |
| `NFR-06` | - | `db/`, `api/` | parameterization + bounds tests | T6.4 |
| `NFR-07` | - | repo | `make cov` | T6.4 |
| `NFR-08` | - | adapters | measured in Phase 1 | T1.4 |
| `NFR-09` | - | `pyproject.toml` | `check_consistency.py` | T0.1 |

