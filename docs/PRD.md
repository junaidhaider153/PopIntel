# Product Requirements Document (PRD) — PopIntel

**Product Name:** PopIntel — AI-Powered Country Population Intelligence System  
**Document Version:** 1.3.1 | **Date:** 2026-12-14 | **Status:** Development-ready (solo developer, Antigravity)  
**Owner:** Junaid Haider (AI/ML Intern, InvoZone)  
**Companion Docs:** `docs/TRD.md`, `docs/TDD.md`, `docs/SRS.md`, `docs/ROADMAP.md`, `docs/DEVELOPMENT_PLAN.md`, `docs/AI_AGENT_ARCHITECTURE.md`

---

## 1. Executive Summary & Vision

Demographic dynamics—fertility decline, population aging, youth bulges, migration shocks, and demographic dividend windows—shape national labor markets, healthcare budgets, pension solvency, infrastructure demand, and macroeconomic growth. Yet authoritative demographic data remains siloed across bulk UN CSVs, World Bank indicator APIs, R-only academic packages (`bayesPop`), and static visualization sites (Our World in Data, PopulationPyramid.net).

**PopIntel** is a CPU-first, zero-daemon, open-source **Demographic Intelligence & Simulation Platform** architected in two clean layers:
1. **Layer 1 — Reusable Core Python Library (`src/popintel/`):** A config-driven package providing reproducible multi-source ingestion (UN WPP 2024 + World Bank WDI), deterministic demographic accounting, a vectorized NumPy **Leslie-Matrix Cohort-Component Simulator**, leakage-safe ML benchmarking with conformal uncertainty (`MAPIE`), trajectory-based country clustering, grouped SHAP explainability, and a deterministic **Numeric Claim Auditor**.
2. **Layer 2 — Dual Service & Interactive Product:** A FastAPI REST API + mounted **FastMCP** server (allowing AI agents like Claude Desktop, Cursor, and Gemini CLI to invoke PopIntel natively) paired with a thin, API-only Streamlit + Plotly analytical dashboard.

### 1.1 Key Strategic Upgrades Over Initial Research Draft
- **Strict `<=2023` Observation Ceiling:** UN WPP 2024 historical estimates end in 2023; years `2024–2100` are projections (next WPP revision postponed to July 2027). Sealing `year <= 2023` out of ML training/evaluation prevents reverse-engineering the UN's own projection model.
- **Zero-Daemon Local-First Architecture:** Replacing PostgreSQL + ChromaDB + an experiment-tracking server with embedded **DuckDB + Parquet + FastEmbed (ONNX)** cuts contributor onboarding from ~30 minutes of Docker/DB wrangling to `<60 seconds` with zero paid API keys.
- **First-Principles Cohort Simulation Before Black-Box Time Series:** Replacing fragile aggregate SARIMAX with a vectorized single-year age-sex **Leslie Matrix simulator** enables live "What-If" policy/fertility/migration sandboxes and **Demographic Momentum Decomposition**.
- **Deterministic AI Grounding:** Pairing **PydanticAI** structured tool calling with a zero-tolerance **Numeric Claim Auditor** ensures zero hallucinated demographic statistics.

---

## 2. Target Users & Personas

| Persona | Core Questions & Jobs-to-Be-Done | Key PopIntel Capabilities Used |
| :--- | :--- | :--- |
| **Policy & Urban Analyst** | *"When does Pakistan's demographic dividend window peak? How does a 0.4 drop in TFR shift dependency ratios by 2045?"* | Cohort-Component "What-If" Simulator, Demographic Momentum Decomposition, Country Comparisons |
| **Data Scientist / Demographer** | *"Do socioeconomic covariates genuinely beat a naive demographic persistence baseline on a 5-year horizon without leakage?"* | Embargoed ML Benchmark Suite, Conformal Intervals, Grouped SHAP, Data Lineage & Coverage Audits |
| **Data Journalist / Researcher** | *"Why did UN WPP 2024 and IHME GBD 2021 diverge on Nigeria's 2050 population? Which country in 1995 looked like Pakistan in 2023?"* | Multi-Agency Disagreement View, Demographic Twin Trajectory Finder, Claim-Audited Q&A |
| **AI Application / Agent Developer** | *"I want my coding/research agent to query verified country demographics and run cohort projections without hallucinating numbers."* | Native **FastMCP** server (`/mcp` & `stdio`), FastAPI REST OpenAPI contract, Python CLI |
| **Technical Evaluator / Reviewer** | *"Does this project prove engineering discipline, leakage prevention, honest baselines, and production readiness?"* | `make check`, Automated Anti-Leakage & Claim-Audit Tests, Model/Data Cards, Reproducible CLI |

---

## 3. Product Scope: MVP (v0.1.0) vs. Open-Source V1+

### 3.1 Tier 1 — Core MVP (Phases 1–5 | ~86–115 h | Ship Fast & Demo-Ready)
- **FR-01 — Reproducible Multi-Source Data Foundation:** UN WPP 2024 (including Jan 2026 rev.1 Togo interim update) bulk CSV ingestion + World Bank Indicators API v2 client + 15-country offline `--sample` quickstart bundle (committed parquet built once from a full ingest, plus synthetic test fixtures), stored in DuckDB + Parquet with Pandera validation, `observation_type` guards, World Bank aggregate exclusion (`region.id != "NA"`), and `indicator_lineage` tracking.
- **FR-02 — Demographic Accounting & Country Comparison Engine:** Exact decomposition of population change ($P(t) = P(t-1) + B - D + NM + A$), percentage growth vs. absolute additions, crude vs. age-standardized warnings, and multi-country comparative profiles.
- **FR-03 — Interactive Cohort-Component "What-If" Simulator (Leslie Matrix):** Real-time 1-year age-sex cohort projection (`0..100+`) with adjustable TFR convergence target, annual net migration shock, and mortality shift; computes animated age-sex pyramids, dependency ratios, **Demographic Momentum Decomposition**, and **Demographic Dividend Window**; validated via historical backtests (origins `2000`, `2005`, `2010`, `2013`; every origin + 10 years stays `<= 2023`) in `oracle_rates` and `frozen_rates` modes; momentum decomposition is exact and additive (three runs).
- **FR-04 — Leakage-Safe ML Benchmarking & Conformal Uncertainty:** 5-year embargoed rolling-origin benchmarks (`2008`, `2013`, `2018` origins, sealed at `2023`) + 5-fold country holdout comparing Persistence and Demographic Momentum baselines against Ridge, Random Forest, LightGBM, and XGBoost on annualized 5-year growth and growth acceleration targets; wrapped in **MAPIE** split-conformal intervals (80% & 90% coverage) plus growth classes (`Negative`, `Low`, `Moderate`, `High`) derived from the regression output; calibration uses an embargoed window; results include a paired bootstrap CI vs. persistence.
- **FR-05 — Grouped SHAP Explainability & Collinearity Audit:** VIF diagnostics + domain-grouped TreeSHAP (`Fertility`, `Mortality/Health`, `Age Structure`, `Migration`, `Socioeconomic`) paired with raw indicator values and explicit non-causal framing.
- **FR-06 — Demographic Clustering & "Demographic Twin" Trajectory Finder:** Yeo-Johnson + RobustScaler preprocessing benchmarking HDBSCAN, GMM, and K-Means, plus 20-year standardized trajectory matching to identify historical demographic twins across decades.
- **FR-07 — Evidence-Grounded AI Agent & Numeric Claim Auditor:** PydanticAI orchestrator + DuckDB hybrid (BM25 + FastEmbed RRF) methodology PDF RAG + deterministic **Numeric Claim Auditor** (`max_unverified_numeric_claims = 0`) with provider-agnostic local Ollama default and optional Gemini/OpenAI/Anthropic cloud keys.
- **FR-08 — FastAPI REST Service, Mounted FastMCP Server & Thin Streamlit UI:** Complete REST OpenAPI contract, purpose-built FastMCP tools/resources (`/mcp` & `stdio`), and a 7-screen thin Streamlit + Plotly dashboard calling the API strictly over HTTP.

### 3.2 Tier 2 — Release (Phase 6) and Deferred Extension
- **FR-09 — Multi-Agency Forecast Disagreement Explorer (deferred to v0.2.0, ADR-015):** Side-by-side reconciliation of UN WPP 2024 Medium vs. **Wittgenstein Centre WIC 2023 v3.3 (SSP2)** (open-access default) plus optional user-supplied non-commercial **IHME GBD 2021** forecasts, highlighting fertility/education divergence drivers.
- **FR-10 — Open-Source Release Hardening:** `MODEL_CARD.md`, `DATA_CARD.md`, `Dockerfile`, single-command `docker-compose.yml`, and reproducible `v0.1.0` PyPI-ready packaging.

### 3.3 Explicit Non-Goals (Out of Scope for v0.1.0)
- Causal inference modules (Difference-in-Differences, Instrumental Variables, panel fixed-effects causal identification) — deferred to a dedicated research module (`v0.2+`).
- Subnational (province/city/district) census ingestion — supported architecturally via `DataSourceAdapter` plugin contract, not bundled in v0.1.0.
- Deep sequence transformers / LSTM population models, GPU inference, Kubernetes, microservices, or multi-agent swarms.
- Paid API dependencies required for core operation.

---

## 4. Product Success Metrics & Release Gates

| Gate ID | Metric / Criterion | Target Threshold | Verification |
| :--- | :--- | :--- | :--- |
| **G1 — Data Integrity** | Zero leaked World Bank aggregates; zero `year >= 2024` rows in ML splits; 100% Pandera contract pass | `0` violations | Automated pytest (`test_data_contracts.py`) |
| **G2 — Simulator Validity** | 10-year historical Leslie backtest (`2000/2005/2010/2013` origins, oracle + frozen modes) documented honestly vs. UN WPP observed cohorts | Report generated & reproducible | `popintel backtest-sim` |
| **G3 — ML Scientific Honesty** | Full embargoed benchmark table (run on `--full` data, not the sample) comparing all candidates vs. Persistence & Momentum baselines (MAE, RMSE, RelMAE with bootstrap CI, Bias, 80%/90% empirical conformal coverage) | `0` leakage assertions failed; complete table logged | `test_ml_protocol.py` + `reports/ml_benchmark.md` |
| **G4 — AI Grounding Safety** | Adversarial claim-auditor eval suite (30+ cases incl. evidence-binding: hallucinated numbers, causal phrases, missing data) | `100%` catch rate on unverified numeric claims (`0` silent hallucinations) | `pytest tests/evals -m eval` |
| **G5 — Contributor Onboarding** | Fresh clone -> `make install` -> `popintel ingest --sample` -> live API + UI + MCP | `< 3 minutes` locally, zero paid API keys | Clean-room smoke test |

---

## 5. Delivery Constraints & Assumptions (Solo Developer)

- **One developer, AI-assisted (Google Antigravity).** Scope is organised in tiers (`docs/DEVELOPMENT_PLAN.md` §1): A Demo 1 (37–49 h), B Science MVP (60–79 h), C AI MVP (86–115 h), D Release (94–127 h). Each tier is a legitimate stopping point.
- **Zero paid services required.** Local Ollama is the default LLM; cloud providers are optional and safe because of the claim auditor.
- **Out of scope for v0.1.0 (deferred, ADR-015):** multi-agency disagreement (`FR-09`), standalone classifier zoo, Next.js UI, auth on `/mcp`, true real-time (vintage) evaluation.
- **Self-set decisions (`T0.3`, 5 minutes):** pick your target tier (A–D) and a finish date, and whether to use local Ollama or a cloud key in Phase 4. No external approvals are required.

