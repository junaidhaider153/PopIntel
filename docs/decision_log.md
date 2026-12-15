# Architecture & Modeling Decision Log — PopIntel

Every ADR records **Evidence**, **Alternatives Considered**, **Decision**, **Consequence**, and **Reconsideration Trigger**. Status begins as `Proposed` during blueprint handoff and moves to `Accepted` once verified during Phase 1–6 execution.

---

## ADR-001: Brand as PopIntel with Library-First Two-Layer Architecture
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 1
- **Evidence:** Internship repos built as monolithic Streamlit scripts fail code reuse and die after demo day. Packaging core analytics as an installable Python library (`src/popintel/`) decouples domain math from transport layers.
- **Alternatives Considered:** (1) Single Streamlit app with inline SQL/ML; (2) Multi-repo microservices.
- **Decision:** Build a modular monolith (`popintel` package) exposing shared services to CLI, FastAPI, FastMCP, and thin Streamlit UI.
- **Consequence:** Slight upfront packaging setup (`pyproject.toml`), dramatically higher testability and open-source adoption.
- **Empirical Note (v0.1.0):** Verified across `67` strict-typed modules (`mypy --strict src` green) with all CLI, REST, MCP, Agent, and UI adapters delegating to `src/popintel/services/`.
- **Reconsideration Trigger:** Only split into separate services if independent horizontal scaling of inference workers is measured as a bottleneck.

## ADR-002: Embedded DuckDB + Parquet Over PostgreSQL + ChromaDB + MLflow Server
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 1
- **Evidence:** Total global country-year + single-age cohort dataset is `< 250 MB`. Running three separate database/tracking daemons creates heavy onboarding friction for open-source contributors.
- **Alternatives Considered:** PostgreSQL + pgvector + ChromaDB + MLflow server.
- **Decision:** Use embedded DuckDB (native cosine similarity + in-process BM25 per ADR-021) + versioned Parquet + file-backed experiment logs (`reports/experiments.csv` + `model_registry` per ADR-015). Keep `sql/schema.sql` PostgreSQL-portable.
- **Consequence:** Zero-daemon `< 60s` quickstart; fast SQL window functions; single-writer limitation during ingestion (acceptable since ingestion is batch CLI, serving is read-only).
- **Empirical Note (v0.1.0):** Full DB (`237` locations, `7.23M` cohort rows) serves all `12` deterministic REST endpoints under `< 200 ms` warm p95 (`reports/api_latency.json`); `docker-compose.yml` requires zero external database containers.
- **Reconsideration Trigger:** Multi-user concurrent write workloads in a hosted SaaS deployment (`v0.2+`).

## ADR-003: Hard `<= 2023` UN WPP 2024 Observation Cutoff for ML
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 1
- **Evidence:** UN WPP 2024 historical estimates end in 2023; years `2024–2100` are modeled projections (UN confirmed Jan 2026 that next revision is postponed until July 2027). Training ML on `>= 2024` leaks UN's Bayesian model into target labels.
- **Alternatives Considered:** Treat `2024–2026` WPP figures as observed ground truth.
- **Decision:** Enforce `observation_type IN ('observed', 'estimated') AND year <= 2023` via DB constraints and Python assertions in `fetch_ml_panel()`.
- **Consequence:** Maximum valid 5-year target origin is `2018` (`2018 -> 2023`), eliminating synthetic target leakage completely.
- **Empirical Note (v0.1.0):** Enforced across SQL views/constraints (`sql/schema.sql`), Pandera contracts, `fetch_ml_panel()`, `builder.py`, `splits.py`, and API HTTP `422 projected_data_forbidden` guards; verified by unit & integration tests.
- **Reconsideration Trigger:** Public release of UN WPP 2027 (scheduled July 11, 2027).

## ADR-004: Mandatory 5-Year Embargo Gap in Rolling-Origin Validation
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 3
- **Evidence:** Predicting `P(t+5)/P(t)` means a training row at `t=2015` uses `P(2020)` as its target, leaking 4 years into an evaluation fold starting at `t=2016`.
- **Alternatives Considered:** (1) Random row split; (2) Contiguous split with zero gap.
- **Decision:** Enforce `train_origin_max + 5 <= eval_origin_min` across folds (`2008`, `2013`, `2018`) plus a separate 5-fold country `GroupKFold`.
- **Consequence:** Slightly fewer training origins per fold, 100% honest out-of-time generalization estimates.
- **Empirical Note (v0.1.0):** Both inner (`fit_max + 5 <= cal_min`) and outer (`cal_max + 5 <= eval_origin`) 5-year embargoes enforced by `check_consistency.py` and `src/popintel/ml/splits.py` across `fold_1` (`2008`), `fold_2` (`2013`), and sealed `fold_3_holdout` (`2018`).
- **Reconsideration Trigger:** Adjust embargo gap dynamically if alternative horizons (`h != 5`) are added.

## ADR-005: Vectorized NumPy Leslie Cohort-Component Engine Over Aggregate SARIMAX
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 2
- **Evidence:** National population is an age-structured stock driven by cohort waves; univariate ARIMA/SARIMAX ignores population momentum and cannot answer fertility/migration what-if questions.
- **Alternatives Considered:** Statsmodels ARIMA/SARIMAX on aggregate totals; R `bayesPop` subprocess wrapper.
- **Decision:** Implement a pure vectorized NumPy single-year (`0..100+`) sex-stratified Leslie simulator (`< 20 ms` runtime) and backtest it against `2000/2005/2010/2013` historical cohorts (per ADR-018).
- **Consequence:** Unlocks interactive pyramids, Demographic Momentum Decomposition, and Dividend Window analytics in pure Python.
- **Empirical Note (v0.1.0):** Active 50-year scenario runs at `p50 = 18.48 ms` / `p95 = 18.97 ms` (`< 20 ms` NFR-01 SLO); oracle historical backtest achieved `0.4848%` MAPE across `800` sovereign country-origins (`0` skipped).
- **Reconsideration Trigger:** Add stochastic Monte Carlo fertility/mortality paths (`v0.2+`) for probabilistic fan charts.

## ADR-006: Continuous Regression + MAPIE Conformal Intervals as Primary ML Target
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 3
- **Evidence:** Discretizing 5-year growth into 4 operational bins loses ordinal information and introduces cliff effects (`0.99%` vs `1.01%`).
- **Alternatives Considered:** Standalone multiclass classification as sole predictor.
- **Decision:** Prioritize continuous 5-year annualized growth & growth acceleration regression wrapped in MAPIE 80%/90% split-conformal intervals, with growth classes derived from the regression output (standalone classifiers deferred to v0.2.0 by ADR-015).
- **Consequence:** Statistically calibrated uncertainty intervals alongside transparent baseline comparisons (`Persistence` & `Demographic Momentum`).
- **Empirical Note (v0.1.0):** On sealed `fold_3_holdout` (`N = 158`), frozen headline `ridge_regression` achieved `0.3141 pp` MAE with `80.4%` (`0.82 pp` width) / `91.1%` (`1.37 pp` width) empirical conformal coverage and `77.22%` derived 4-class accuracy (`0.3243` Brier vs. `0.4937` persistence).
- **Reconsideration Trigger:** Re-evaluate conformal method (e.g., adaptive conformal inference) if temporal distribution shift degrades empirical coverage below `0.80` on `fold_3_holdout`.

## ADR-007: Collinearity-Aware Domain-Grouped SHAP
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 3
- **Evidence:** TFR, crude birth rate, median age, and age `0–14` share correlate above `r = 0.85`, causing raw TreeSHAP to split credit arbitrarily across proxies.
- **Alternatives Considered:** Raw feature-level SHAP plots only.
- **Decision:** Run a VIF audit and aggregate additive TreeSHAP values into orthogonal domain groups (`fertility`, `mortality_health`, `age_structure`, `migration`, `socioeconomic`, plus `other_dynamics` for cross-domain population dynamics) with explicit non-causal framing.
- **Consequence:** Human-interpretable, statistically honest explanations immune to proxy-splitting illusions.
- **Empirical Note (v0.1.0):** Pre-holdout VIF audit (`reports/feature_collinearity.json`) confirmed `11` exact-collinear and `61` `VIF > 10.0` features out of `78`; Grouped TreeSHAP (`xgboost_regressor`, max additivity error `2.42e-06`) and Grouped Linear (`ridge_regression`, max error `8.88e-16`) are stored cleanly in `reports/shap_summary.json` and `model_predictions`.
- **Reconsideration Trigger:** Expose conditional/causal Shapley variants only if a formal causal module is built in `v0.2+`.

## ADR-008: HDBSCAN + GMM + Demographic Twin Trajectory Finder Over Raw K-Means
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 3
- **Evidence:** Global socioeconomic variables are skewed and microstates/Gulf migration hubs (`QAT`, `MCO`) distort K-Means centroids.
- **Alternatives Considered:** Standard-scaled K-Means only.
- **Decision:** Apply Yeo-Johnson + `RobustScaler`, benchmark HDBSCAN (isolates outliers as `-1`), GMM, and K-Means, and add a 20-year **Demographic Twin Trajectory Finder**.
- **Consequence:** Cleaner demographic profiles and uniquely valuable historical trajectory analogies.
- **Empirical Note (v0.1.0):** On `158` observed 2023 sovereign countries (`reports/clustering_summary.json`), HDBSCAN achieved Silhouette `0.4514` (`3` clusters, `68` `-1` outliers) vs. K-Means `0.3893` (`k=4`) and GMM `0.2181` (`k=6`, BIC `1344.29`). Vectorized `POST /v1/ml/twins` runs in `39.16 ms` warm p50 (`PAK` 2023 twins: `KGZ 1973–1992`, `PHL 1984–2003`, `MYS 1971–1990`).
- **Reconsideration Trigger:** Evaluate Dynamic Time Warping (DTW) if variable-speed transition matching improves qualitative twin relevance.

## ADR-009: PydanticAI Single Orchestrator + FastEmbed Hybrid RAG Over Multi-Agent LangGraph
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 4
- **Evidence:** Demographic Q&A is a bounded tool-calling + verification workflow. Multi-agent graphs add latency, token burn, and failure modes without improving numeric accuracy.
- **Alternatives Considered:** LangGraph multi-agent graph; LangChain + ChromaDB + OpenAI embeddings.
- **Decision:** Use PydanticAI (`output_type=GroundedAnswer`) + in-process BM25 / DuckDB cosine Hybrid RRF + local CPU-only FastEmbed (`BAAI/bge-small-en-v1.5`), defaulting to local Ollama with optional cloud providers.
- **Consequence:** Zero PyTorch dependency, zero mandatory API costs, strict runtime schema guarantees.
- **Empirical Note (v0.1.0):** Live 10-prompt spike (`reports/provider_spike.json`) on Google Gemini pivoted from `gemini-3.8-flash` (`504` timeouts) to `gemini-3.5-flash-lite` in `tool` mode (`9/10` = `90%` overall, `9/9` = `100%` evaluable, `p50 = 8.63 s`); `67` methodology chunks indexed locally with `BAAI/bge-small-en-v1.5`.
- **Reconsideration Trigger:** Adopt stateful graph checkpointing only if long-running human-in-the-loop report workflows are added later.

## ADR-010: Zero-Tolerance Deterministic Numeric Claim Auditor
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 4
- **Evidence:** Even frontier LLMs occasionally misstate rounded digits or slip into causal language when summarizing complex demographic tables.
- **Alternatives Considered:** Prompt-only instructions ("do not hallucinate").
- **Decision:** Implement `NumericClaimAuditor` enforcing `max_unverified_numeric_claims: 0` against the turn's `ToolEvidenceLedger`, with 1 repair retry and fail-closed abstention.
- **Consequence:** Eliminates silent numeric hallucinations; tested offline via deterministic adversarial evals.
- **Empirical Note (v0.1.0):** Verified across `47` deterministic evals (`tests/evals/test_claim_auditor.py`): **`27/27` (100%)** adversarial catch rate and **`0/15` (0%)** false abstentions on valid rounded answers; confirmed live fail-closed abstention and first-pass verified turns on Gemini.
- **Reconsideration Trigger:** Tune tolerance thresholds only if empirical false-abstention rate exceeds 5% on valid rounding.

## ADR-011: Dual FastAPI REST + Purpose-Built FastMCP Server
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 5
- **Evidence:** In 2026, major open data platforms (Google Data Commons, World Bank Data360) ship native MCP servers so AI agents can call verified tools directly.
- **Alternatives Considered:** REST API only; naive auto-conversion of all REST routes to MCP.
- **Decision:** Build 7 purpose-built FastMCP tools + 2 resources sharing PopIntel's core service layer, mounted at `/mcp` inside FastAPI and runnable via `popintel mcp` (`stdio`).
- **Consequence:** Instant interoperability with Claude Desktop, Cursor, and Gemini CLI with zero duplicated business logic.
- **Empirical Note (v0.1.0):** Verified 1:1 payload parity across all `7` MCP tools and `2` resources (`tests/integration/test_mcp_and_rest_parity.py`), live Streamable HTTP `/mcp` mount via `combine_lifespans`, and live `popintel mcp` stdio JSON-RPC handshake on `data/processed/popintel.duckdb`.
- **Reconsideration Trigger:** Add OAuth2/bearer auth middleware on `/mcp` before exposing any public multi-tenant hosted instance.

## ADR-012: Thin API-Only Streamlit MVP (Clean Path to V2 Next.js)
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 5
- **Evidence:** Building a React/Next.js frontend during Weeks 1–5 delays shipping the analytical & AI core; conversely, putting DuckDB/ML code inside Streamlit creates an unmaintainable tangle.
- **Alternatives Considered:** Next.js frontend from Day 1; monolithic Streamlit with direct DB calls.
- **Decision:** Ship a 7-screen Streamlit + Plotly MVP communicating strictly via `httpx` to FastAPI, enforced by `test_ui_decoupling.py` AST check.
- **Consequence:** Fast MVP delivery + zero backend rewrite if a Next.js + ECharts UI is built in `v0.2.0`.
- **Empirical Note (v0.1.0):** All `7` Streamlit views (`src/popintel/ui/views/*.py`) pass AST decoupling (`tests/integration/test_ui_decoupling.py`), `docker-compose.yml` mounts zero DB volumes onto `ui`, and headless `popintel demo` smoke checks pass cleanly.
- **Reconsideration Trigger:** Start `web/` Next.js client once Phases 1–6 exit gates are green and OpenAPI contracts are frozen.

## ADR-013: Early Vertical Slice (Thin API + UI at End of Week 2) Before ML and Agent Work
- **Date:** 2026-12-06 | **Status:** Accepted | **Phase:** 2
- **Evidence:** The v1.0 plan delivered the first runnable API/UI in Week 5, leaving a long period with only a CLI to show and late discovery of contract problems between engine and presentation layers.
- **Alternatives Considered:** Keep strict bottom-up phases; build UI last; build the full API before any UI.
- **Decision:** After the Phase 2 gate, build a thin API (4 endpoints) and 3 Streamlit screens before starting Phase 3. Scope, requirement IDs, gates and scientific rules are unchanged; only the order moves (see `docs/MVP_FAST_TRACK.md`).
- **Consequence:** A demoable product exists early; later phases extend an already-working API instead of creating it. Small cost: the API grows incrementally across slices.
- **Empirical Note (v0.1.0):** Slice 2 / Demo 1 delivered working REST + Streamlit screens immediately after Phase 2, catching DuckDB read-only thread-locking and Streamlit routing details before Phases 3–5.
- **Reconsideration Trigger:** If you decide ML results must exist before any UI, run Phase 3 first.

## ADR-014: Open-Access Wittgenstein Centre WIC 2023 v3.3 (`wcde_v3`) as Primary Multi-Agency Comparator; IHME GBD 2021 Non-Commercial Opt-In Only
- **Date:** 2026-12-06 | **Status:** Accepted (implementation deferred to v0.2.0 per ADR-015) | **Phase:** 6
- **Evidence:** Direct verification of `ghdx.healthdata.org` and `healthdata.org` confirmed that IHME GBD 2021 fertility and population forecast datasets are governed by the **IHME Free-of-Charge Non-Commercial User Agreement** (prohibiting commercial use and third-party redistribution), NOT CC BY 4.0. Meanwhile, the Wittgenstein Centre / IIASA WIC 2023 v3.3 / Zenodo WIC3.005 projections (`doi:10.5281/zenodo.20447835`, 200 countries, 2020–2100 across SSP1–5) are open access and widely used as an independent education-stratified demographic benchmark.
- **Alternatives Considered:** (1) Keep IHME mislabeled as CC BY 4.0 (legal violation for an MIT project); (2) Drop multi-agency disagreement altogether.
- **Decision:** Make `wcde_v3` (SSP2 medium & SSP scenarios) the default open-access comparator for `/v1/forecast/disagreement/{iso3}`. Keep `ihme_gbd_2021` strictly as an optional local-CSV adapter for non-commercial users who download files directly from GHDx under IHME's terms, displaying IHME's mandatory attribution and never committing/redistributing IHME files.
- **Consequence:** Preserves clean MIT open-source licensing while delivering a richer multi-agency benchmark (UN WPP vs. IIASA SSPs vs. optional IHME).
- **Empirical Note (v0.1.0):** Licence metadata and exclusion policy verified in `configs/sources.yaml`, `scripts/check_consistency.py`, and `docs/DATA_CARD.md`; `T8.1` implementation remains scheduled for `v0.2.0`.
- **Reconsideration Trigger:** If IHME re-licenses GBD forecast tables under a permissive open license in a future release.

## ADR-015: Tiered Solo-Developer Delivery and Scope Reductions
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** all
- **Evidence:** One developer, deadline pressure, honest estimate of 94–127 h for v0.1.0. The v1.2 plan bundled a 7-screen UI into the last phase, a six-model classifier zoo, an unused experiment-tracking server and a multi-agency explorer that was already first on the cut list.
- **Alternatives Considered:** Keep full v1.2 scope; cut only at the deadline.
- **Decision:** (1) Deliver in tiers A/B/C/D (`docs/DEVELOPMENT_PLAN.md`), each a valid stopping point. (2) Defer `FR-09` (WCDE/IHME disagreement, `DATA-07`, `FORE-05`) to v0.2.0. (3) Derive growth classes from regression output; standalone classifiers to v0.2.0. (4) Drop the experiment-tracking server; use `reports/experiments.csv` + `model_registry`. (5) Split dependencies into extras (`ml`, `api`, `agent`, `ui`): base is 32 packages, all extras 148 (was about 380). (6) Build each screen in the slice that creates its endpoint. (7, v1.3.1) Move the World Bank adapter to Phase 3: Demo 1 is UN-only.
- **Consequence:** Demo 1 delivered early; lower install friction; two requirement IDs priority `X`.
- **Empirical Note (v0.1.0):** All Tiers A–D shipped cleanly with `148` total installed distributions (`0` licence violations), `reports/experiments.csv` + `model_registry` tracking, and derived 4-class growth probabilities.
- **Reconsideration Trigger:** You decide multi-agency comparison or standalone classifier benchmarks are needed for your own goals.

## ADR-016: Data Ingestion Strategy: DuckDB-Native Reads, Explicit Columns, Committed Sample Bundle
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 1
- **Evidence:** UN files are 0.6 GB gzipped (ASFR 25.2 M rows, life tables 4.1 M rows each); executed check: DuckDB silently renames the life-table `Lx` column to `Lx_1` because `lx` and `Lx` collide case-insensitively; `ISO2_code == "NA"` is Namibia. v1.2 required `--sample` to work offline while forbidding committed data, and built the sample "by extraction" with no source for it.
- **Alternatives Considered:** pandas full-file loads; downloading a sample at runtime; extracting rows from raw files during `--sample`.
- **Decision:** Read with DuckDB `read_csv` (explicit `names`, projection, `LocTypeName` pushdown). Commit a `<= 15 MB` parquet + manifest in `data/sample/`, built once by `popintel build-sample`; unit tests use synthetic fixtures. UN and World Bank licences permit redistribution with attribution.
- **Consequence:** Fresh clones run offline; CI needs no UN data; the first full ingest is a Phase 1 step.
- **Empirical Note (v0.1.0):** Full UN WPP 2024 ingest completed in `112.99 s` (`2,883.8 MB` peak RAM, `0` Namibia coercion errors); committed `data/sample/popintel_sample_v1.parquet` is `3.91 MiB` (`15` countries, `29` indicators, `2` lineage rows) and loads offline in `< 5 s`.
- **Reconsideration Trigger:** Sample exceeds the size cap or a source licence changes.

## ADR-017: Jan-1 Stock Convention, Unit Normalisation and Embargoed Conformal Calibration
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 1, 3
- **Evidence:** The accounting identity is exact only for Jan-1 stocks with calendar-year flows; UN publishes thousands. v1.2 left conformal calibration undefined ("the preceding fold" does not exist for fold 1) and called a ratio to persistence MAE "MASE" (MASE scales by an in-sample naive error). Features and targets share one data vintage.
- **Alternatives Considered:** July-1 stocks; calibrating on training rows; calibrating on future origins.
- **Decision:** Use Jan-1 stocks and persons; each fold has fit origins, a 5-origin calibration window and inner/outer embargoes (`configs/modeling.yaml`, checker-enforced); report `rel_mae_vs_persistence` with a paired country-block bootstrap; document pseudo-out-of-sample (vintage) limits. **Sealed holdout (v1.3.1):** `fold_3_holdout` is evaluated once; tuning and all model selection (incl. the SHAP model) use folds 1–2 only.
- **Consequence:** Slightly less training data per fold; coverage and accuracy describe one model; honest naming.
- **Empirical Note (v0.1.0):** Sealed `fold_3_holdout` evaluated exactly once (`holdout_reuse=False` in `reports/sealed_holdout_results.json`); frozen `ridge_regression` achieved `0.3141 pp` MAE (RelMAE `0.6037`, 95% CI `[0.519, 0.726]`) with `80.4%` / `91.1%` empirical coverage; single-vintage caveat disclosed in `docs/MODEL_CARD.md`.
- **Reconsideration Trigger:** Archived WPP vintages are added (v0.2.0) for real-time evaluation.

## ADR-018: Simulator Specification: Migration Schedule, Mortality Shift, Replacement TFR, Exact Decomposition, Valid Backtest
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 2
- **Evidence:** WPP has no migration by age; the `life_expectancy_delta_years` input had no defined mechanism; replacement TFR is not a constant 2.1 (UN publishes `NRR`); the v1.2 momentum decomposition was not additive; backtest origin 2015 plus 10 years ends in 2025, a projected year; UN publishes official `Instant replacement zero migration` and `Momentum` variants.
- **Alternatives Considered:** Residual-method migration by age; Brass logit mortality shift; constant TFR 2.1.
- **Decision:** Configured piecewise migration schedule (assumption echoed in outputs); hazard-scale mortality shift solved by bisection; replacement TFR = `TFR0 / NRR0`; three-run telescoping decomposition; backtest origins 2000/2005/2010/2013 in `oracle_rates` and `frozen_rates` modes; UN variants as reference-only cross-check.
- **Consequence:** Every simulator behaviour is specified, testable and checker-guarded.
- **Empirical Note (v0.1.0):** 3-run additive decomposition reconciles to `< 1e-6` persons; 800-pair historical backtest (`reports/simulator_backtest.json`) measured `0.4848%` oracle MAPE (`< 2.0%` tripwire) and `4.6176%` frozen-rate MAPE (`0` skipped).
- **Reconsideration Trigger:** Oracle backtest error shows the migration schedule dominates; then switch to residual-method migration.

## ADR-019: Single Shared Service Layer for CLI, REST, MCP and Agent
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 2–5
- **Evidence:** v1.2 described agent tools, MCP wrappers and REST handlers as separate callers of "service functions" that had no home in the module tree.
- **Alternatives Considered:** Tools calling routers; duplicating logic per adapter.
- **Decision:** `services/` + `models.py`: pure functions over a `Store` returning provenance-carrying Pydantic models; adapters stay thin.
- **Consequence:** One implementation, one test target, stable JSON paths for `evidence_ref`.
- **Empirical Note (v0.1.0):** `src/popintel/services/` (`catalog`, `profiles`, `compare`, `simulate`, `ml_analytics`, `qa`) powers CLI, FastAPI, FastMCP, and PydanticAI tools identically, verified by `tests/integration/test_mcp_and_rest_parity.py`.
- **Reconsideration Trigger:** A service needs per-transport behaviour that cannot be parameterised.

## ADR-020: Evidence-Bound Claim Auditor with Precision-Aware Matching
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 4
- **Evidence:** A bag-of-numbers match accepts a correct number attached to the wrong country/year; a flat 1.5% tolerance accepts wrong large values (`243M` vs `240.49M`).
- **Alternatives Considered:** Flat tolerance only; NLI-based claim checking.
- **Decision:** Stage A binds each `key_figure` to a ledger value via `evidence_ref`; Stage B matches prose at printed precision (dual `ROUND_HALF_UP` / `ROUND_HALF_EVEN` with clause-bounded negative-direction cues), tolerance only after approximate qualifiers; documented limits (rankings, trend words).
- **Consequence:** Stricter, explainable verification; `47` deterministic evals incl. evidence-binding and clause-boundary cases.
- **Empirical Note (v0.1.0):** `90%` unit coverage on `src/popintel/agent/auditor.py`, `27/27` adversarial catch rate, `0/15` false abstentions.
- **Reconsideration Trigger:** Empirical false-abstention rate above 5% on valid rounded answers.

## ADR-021: pypdf and In-Process BM25 Instead of PyMuPDF and DuckDB FTS
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** 4
- **Evidence:** PyPI metadata: PyMuPDF is dual-licensed AGPL-3.0 / commercial, which would impose AGPL obligations on a hosted API or Docker image of an MIT project; pypdf is BSD-3. `INSTALL fts` failed offline in the verification sandbox.
- **Alternatives Considered:** Keep PyMuPDF; commit pre-extracted text.
- **Decision:** `pypdf` for extraction; in-process BM25 by default (DuckDB FTS optional); `check_consistency.py` and `check_licenses.py` ban the dependency (`NFR-09`).
- **Consequence:** Clean licensing, offline CI; slightly lower PDF extraction fidelity on complex layouts.
- **Empirical Note (v0.1.0):** Verified offline with real text-bearing multi-page PDF unit tests (`tests/unit/test_rag.py`) and live indexing of `5` curated methodology docs (`67` chunks); `148` installed distributions pass `NFR-09` with `0` violations.
- **Reconsideration Trigger:** Extraction quality on the methodology report is inadequate (then pre-extract once and commit the chunks, attributed).

## ADR-022: Antigravity-Native Agent Configuration: Skills Over Workflows, Lean Always-On Rules
- **Date:** 2026-12-11 | **Status:** Accepted | **Phase:** all
- **Evidence:** Antigravity docs (checked 2026-12-11): `AGENTS.md` is always-on with no frontmatter; `.agents/rules/*.md` are flat files requiring a valid `trigger`; per-file limit 24 KB and a 20,000-token always-on budget; workflows were retired on 1 Nov 2026 in favour of skills invoked as `/<name>`; do not git-ignore `.agents/`.
- **Alternatives Considered:** One giant paste-in master prompt; `.agents/workflows/`.
- **Decision:** Keep `AGENTS.md` lean; four scoped rules; phase prompts become skills (`/phase-1-data-core`, ...) plus guardrail skills; `check_consistency.py` validates rule/skill frontmatter and size limits.
- **Consequence:** Prompts load on demand, are versioned with the repo and cannot silently break.
- **Empirical Note (v0.1.0):** All `4` rules and `12` skills pass `scripts/check_consistency.py` frontmatter and size validation across Phases 1–6.
- **Reconsideration Trigger:** Antigravity changes its customisation format.

## ADR-023: Stock-to-Stock Survival Ratios (`L(x+1)/L(x)`) With a `T100/T99` Open-Group Closure
- **Date:** 2026-12-14 | **Status:** Accepted | **Phase:** 1–2
- **Evidence:** v1.3.0 aged Jan-1 stocks with the exact-age survival `l(x+1)/l(x)` while births used the stock-based `L0/l0`, mixing two conventions. Reproduced 2026-12-14 on a Gompertz-Makeham life table: a stationary population drifts (65+ share +0.4 pp, age 80 +1.9% after 30 years); with `L(x+1)/L(x)` and the combined closure `(N99+N100+)·T100/T99` it is exact to machine precision. The old toy "uniform survival" invariance test would not have caught this, and the provisional 2% oracle tripwire could have hidden it.
- **Alternatives Considered:** Keep `l`-ratios and accept the bias; mid-year stocks.
- **Decision:** A Jan-1 stock in age group `x` is `L_x`; ageing uses `S(x)=Lx(x+1)/Lx(x)` (x <= 98), ages 99 and 100+ use `Tx(100)/Tx(99)`; birth survival `L0/l0` (recovered algebraically via `e0 / C(S)` without schema change); mortality shifts act on the stock ratios. Add a life-table stationary test (synthetic fixture, `1e-9`) and hard ingest identities `Tx(x)-Tx(x+1)=Lx(x)`, `ex(0)=Tx(0)/lx(0)`.
- **Consequence:** The engine is exactly consistent with the life table; one more column (`Tx`) is read.
- **Empirical Note (v0.1.0):** Life-table ingest identities pass to `1.00e-8` relative error on both sexes (`data/manifests/un_wpp_2024_*.json`), stationary invariance passes to `1e-9` (`tests/unit/test_leslie.py`), and oracle 10-year backtest achieves `0.4848%` MAPE across `800` country-origins.
- **Reconsideration Trigger:** The real-table stationary test fails at `1e-6` for reasons traceable to UN table construction (then document the residual and tighten the oracle tripwire).
