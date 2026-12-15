# API & MCP Interface Documentation — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Base URL:** `http://127.0.0.1:8000` | **OpenAPI UI:** `/docs` | **MCP HTTP Mount:** `/mcp`

---

## 1. Global Response Envelope & Provenance Contract

Every successful analytical response wraps domain data with a mandatory `provenance` block so downstream UIs and API consumers never lose source attribution or observation-type context:

```json
{
  "data": { "...": "..." },
  "provenance": {
    "source_ids": ["un_wpp_2024", "world_bank_wdi"],
    "dataset_version": "2026.12",
    "ingest_mode": "full",
    "year_range": [2000, 2023],
    "observation_types": ["estimated"],
    "lineage_warnings": [],
    "generated_at_utc": "2026-12-06T15:30:00Z"
  }
}
```

### Standard Typed Error Envelope
```json
{
  "error": {
    "code": "projected_data_forbidden",
    "message": "ML training/evaluation endpoints do not accept origin_year > 2018 (observed cutoff is 2023).",
    "details": { "requested_origin_year": 2022, "max_allowed_origin_year": 2018 }
  }
}
```

| Error Code | HTTP Status | Trigger Condition |
| :--- | :---: | :--- |
| `unknown_country_code` | `404` | ISO-3 code not present in `countries` table |
| `unknown_indicator` | `404` | Indicator ID not registered in `indicators` table |
| `invalid_year_range` | `422` | `start_year > end_year` or outside `[1950, 2100]` |
| `projected_data_forbidden` | `422` | Request attempts ML evaluation using `year > 2023` ground truth |
| `insufficient_data` | `422` | Country lacks required cohorts or non-null feature coverage |
| `model_artifact_invalid` | `500` | Registered artifact fails SHA-256 integrity check |
| `llm_unavailable` | `503` | Configured Ollama or cloud LLM endpoint unreachable |
| `input_out_of_bounds` | `422` | A scenario input violates `configs/modeling.yaml` `input_bounds` (e.g. `horizon_years > 75`, `tfr_target` outside `[0.5, 8.0]`) |
| `not_ready` | `503` | Database missing or empty: run `popintel ingest --sample` first |

FastAPI's default validation errors are converted to this envelope (`422`, `code = "invalid_request"`) by a global exception handler. **v0.1.0 has no authentication: bind to `127.0.0.1` only and do not expose `/mcp` publicly (ADR-011).**

---

## 2. REST API Endpoint Reference (`/v1/...`)

### 2.1 System & Catalog
- **`GET /health`**: Liveness + DuckDB readiness, `schema_version`, `dataset_version`, `ingest_mode` (`sample`|`full`), active model version (`200 OK`; `503 not_ready` if the DB is empty).
- **`GET /v1/countries`**: List sovereign countries (`?region=Asia&income_group=Lower+middle+income`). Excludes aggregates by default.
- **`GET /v1/indicators`**: (World Bank indicators appear only after Phase 3 / T4.0.) List canonical indicators with definitions, units, coverage %, and upstream `indicator_lineage` warnings.
- **`GET /v1/indicators/{indicator_id}/snapshot?year=2023`**: One value per sovereign country for a single indicator and year (feeds the Global Overview map/scatter; every row carries `observation_type`).

### 2.2 Country Profiles, Trends & Comparisons
- **`GET /v1/countries/{iso3}`**: Country demographic profile for latest observed year (`2023` default, optional `?year=2020`), including total population, TFR, median age, life expectancy, dependency ratios, and age-sex pyramid buckets.
- **`GET /v1/countries/{iso3}/trends`**: Time-series observations (`?indicators=population_total,tfr,median_age&start_year=1980&end_year=2050&include_projected=true`). Explicitly tags every data point with `observation_type` (`estimated` vs `projected`).
- **`POST /v1/compare`**: Side-by-side demographic accounting and comparison.
  - **Request:**
    ```json
    {
      "iso3_codes": ["PAK", "JPN"],
      "start_year": 2000,
      "end_year": 2023,
      "indicators": ["population_total", "tfr", "median_age", "net_migration_rate_per_1000"]
    }
    ```
  - **Response Highlights:** Annualized growth rate (%), absolute population change (persons), natural increase vs. net migration breakdown, and automatic crude-rate age-structure caveat notes.

### 2.3 Cohort-Component Simulator & Momentum
- **`POST /v1/simulate/cohort`**: Execute real-time vectorized NumPy Leslie-matrix projection.
  - **Request:**
    ```json
    {
      "iso3": "PAK",
      "origin_year": 2023,
      "horizon_years": 30,
      "tfr_target": 2.1,
      "tfr_convergence_years": 15,
      "annual_migration_shock": 0.0,
      "life_expectancy_delta_years": 2.0
    }
    ```
  - **Response Highlights:** Yearly trajectory (`total_population`, `births`, `deaths`, `net_migration`, `median_age`, `working_age_share`, `dependency_ratio`), age-sex pyramid snapshots (`origin`, `+15y`, `+30y`), **Demographic Momentum Decomposition** (`momentum_contribution`, `fertility_above_replacement_contribution`, `migration_contribution`, their shares, and `replacement_tfr_used`; terms sum exactly to the baseline change), **Demographic Dividend Window** (`first_year`, `last_year`, `duration_years`, `peak_year`, `peak_working_age_share`), and `assumptions[]` echoing every modelling assumption (frozen ASFR shape, migration age schedule, end-of-period migration timing). Inputs are bounded (`input_out_of_bounds`). Every projected year is `observation_type = "simulated"`.
- **`GET /v1/forecast/disagreement/{iso3}`** *(deferred to v0.2.0, ADR-015; not part of v0.1.0)*: Side-by-side comparison of UN WPP 2024 Medium vs. Wittgenstein Centre WIC 2023 v3.3 (`SSP2` default) — plus optional user-supplied non-commercial IHME GBD 2021 — through `2100` with peak-year and 2050/2100 divergence deltas.

### 2.4 ML Predictions, Benchmarks, Explainability & Demographic Twins
- **`GET /v1/ml/benchmarks`**: Returns the complete embargoed rolling-origin benchmark table (`fold_1`, `fold_2`, `fold_3_holdout`) comparing Persistence, Demographic Momentum, Ridge, Random Forest, LightGBM, and XGBoost (MAE, RMSE, RelMAE with bootstrap CI, Bias, 80%/90% empirical conformal coverage).
- **`POST /v1/ml/predict`**: Predict 5-year annualized growth rate + conformal intervals + growth class + domain-grouped SHAP explanation.
  - **Request:** `{"iso3": "PAK", "origin_year": 2018, "model_version": "active"}`
  - **Response Highlights:** `point_estimate_pct`, `pi80: [low, high]`, `pi90: [low, high]`, `persistence_baseline_pct`, `growth_class`, `shap_grouped: {"fertility": ..., "age_structure": ..., "migration": ..., "mortality_health": ..., "socioeconomic": ...}`, and mandatory `non_causal_disclaimer`.
- **`POST /v1/ml/twins`**: Find historical 20-year Demographic Twins.
  - **Request:** `{"iso3": "PAK", "reference_year": 2023, "top_k": 3}`
  - **Response Highlights:** Top-3 historical country-windows (format illustrated by `BGD 1983–2003`; real results come only from the executed finder), trajectory distance score, and observed 20-year post-match outcomes (how TFR, median age, working-age share, and GDP per capita evolved after the match window).
- **`GET /v1/ml/clusters`**: Exploratory HDBSCAN / GMM / K-Means cluster assignments with outlier flags (`cluster_id = -1` for HDBSCAN outliers such as `QAT`).

### 2.5 Evidence-Grounded AI Question Answering
- **`POST /v1/ask`**: Executes PydanticAI orchestrator + deterministic tools + hybrid RAG + Numeric Claim Auditor.
  - **Request:** `{"question": "Why did Pakistan grow faster than Japan from 2000 to 2023, and what happens if Pakistan reaches replacement fertility in 15 years?", "include_tool_trace": true}`
  - **Response:** Full `GroundedAnswer` JSON (`direct_answer`, `key_figures[]`, `methodology_citations[]`, `assumptions[]`, `limitations[]`, `audit_status`, `tool_trace_ids[]`).

---

## 3. FastMCP Server Reference (`/mcp` & `popintel mcp`)

| Primitive | Name | Purpose |
| :--- | :--- | :--- |
| Tool | `get_country_profile` | Fetch verified observed demographic profile for an ISO-3 country |
| Tool | `compare_countries` | Compute percentage & absolute demographic accounting comparison |
| Tool | `decompose_demographic_momentum` | Quantify locked-in age-structure momentum & dividend window |
| Tool | `run_cohort_simulation` | Run live Leslie-matrix fertility/migration/mortality what-if scenario |
| Tool | `predict_5y_growth` | Retrieve conformal 5-year ML growth forecast + grouped SHAP + baseline |
| Tool | `find_demographic_twins` | Match 20-year demographic trajectory against historical global twins |
| Tool | `search_methodology_docs` | Hybrid BM25 + FastEmbed RRF retrieval over UN/World Bank methodology docs |
| Resource | `popintel://catalog/countries` | Read-only sovereign country ISO-3 & coverage catalog |
| Resource | `popintel://catalog/indicators` | Read-only indicator definitions, units & upstream lineage map |
