# Technical Requirements Document (TRD) — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Python Runtime:** `>=3.12,<3.14` (Verified target: `3.12`)  
**Scope:** Exact stack specifications, conventions, mathematical formulations, leakage-prevention contracts, cohort-component equations, explainability protocol, and grounding rules. Executable constants live in `configs/*.yaml` and override prose on drift.

---

## 1. Verified Technology Stack & Rationale

Versions below were resolved together with `uv pip compile` on 2026-12-11 (see `docs/RESEARCH_AND_VERIFICATION.md`).

| Layer | Technology | Version Window | Architectural Justification |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `>=3.12,<3.14` | Modern typing, fast execution, full scientific & FastMCP compatibility |
| **Analytical Store** | DuckDB + PyArrow Parquet | `duckdb>=2.0,<3` | Zero-daemon embedded OLAP; window functions for lags/embargoes; DuckDB-native `read_csv` for the 0.6 GB UN files (no whole-file pandas loads); built-in `array_cosine_similarity` |
| **Data Frames** | pandas 3.x | `pandas>=3.0,<4` | Develop and test on 3.x semantics only (default `str` dtype, copy-on-write, no chained assignment); pass NumPy arrays to estimators |
| **Data Contracts** | Pandera + Pydantic v2 | `pandera>=0.24`, `pydantic>=2.10` | Declarative schemas at ingestion boundaries (`import pandera.pandas as pa`) + runtime API/agent validation |
| **Numeric & ML Core** | NumPy, scikit-learn, LightGBM, XGBoost (extra `ml`) | `numpy>=2.0`, `sklearn>=1.6`, `lightgbm>=4.5`, `xgboost>=2.1` | Fast CPU-only tabular benchmarking; the Leslie engine needs NumPy only |
| **Uncertainty** | MAPIE v1 | `mapie>=1.6,<2` | `SplitConformalRegressor(estimator, confidence_level=[0.8, 0.9], prefit=False)` -> `.fit()` -> `.conformalize(X_cal, y_cal)` -> `.predict_interval(X)` returning `(point, intervals[n, 2, n_levels])` (executed 2026-12-11). The pre-v1 `MapieRegressor` is NOT used |
| **Clustering** | `sklearn.cluster.HDBSCAN` + GMM/KMeans | bundled in scikit-learn | Non-spherical manifolds, outlier label `-1`; no separate compiled package |
| **Explainability** | SHAP | `shap>=0.46,<1` | Exact TreeSHAP aggregated into collinearity-aware domain groups |
| **AI Agent Orchestrator** | PydanticAI (slim + provider extras) | `pydantic-ai-slim>=2.0,<3` | `Agent(..., output_type=GroundedAnswer)` (`result_type` is rejected in 2.x); output modes `ToolOutput` / `PromptedOutput` / `NativeOutput`; install only the provider extras you use |
| **Embeddings & PDF** | FastEmbed (ONNX) + pypdf | `fastembed>=0.7`, `pypdf>=5` | CPU-only `BAAI/bge-small-en-v1.5` (384-dim); **pypdf is BSD-3**, PyMuPDF is AGPL-3.0 and excluded (ADR-021) |
| **API & Agent Protocol** | FastAPI + Uvicorn + FastMCP | `fastapi>=0.115`, `fastmcp>=4.2,<5` | Dual REST + MCP over one service layer and combined ASGI lifespan |
| **CLI & MVP Dashboard** | Typer + Rich + Streamlit + Plotly | `typer>=0.15`, `streamlit>=1.42`, `plotly>=6.0` | Developer CLI + thin API-only visualisation |
| **Quality & Tracking** | Pytest, Ruff, Mypy | `pytest>=8.3`, `ruff>=0.9`, `mypy>=1.14` | Experiment tracking is `reports/experiments.csv` + `model_registry` (MLflow dropped, ADR-015) |

---

## 2. Data Governance, Conventions & Provenance Contracts

Source definitions live in `configs/sources.yaml`:
1. **UN WPP 2024 Observation Cutoff:** Historical estimates cover `1950–2023` (`observation_type = 'estimated'`). `2024–2100` MUST be `'projected'`. The January 2026 interim update is an overlay for **count** tables only (`TGO`).
2. **Geographic Filtering:** UN: `LocTypeName == "Country/Area"` keyed on `ISO3_code`. World Bank: fetch `/v2/country?format=json&per_page=400` and drop every entity with `region.id == "NA"` or `region.value == "Aggregates"` (never filter by name substrings). `is_sovereign_entity` and the population floor follow `country_filters` in `configs/sources.yaml`.
3. **Lineage Deduplication:** Series republished or derived from an upstream dataset (World Bank `SP.POP.TOTL`, `SP.DYN.TFRT.IN`) MUST have an `indicator_lineage` row (`derived_from`).
4. **File Format & Volume:** UN standard files are gzipped CSV with a UTF-8 BOM (about 0.6 GB for the files used). Read with DuckDB `read_csv` (column projection + `LocTypeName` filter pushdown) and **explicit `names=[...]`**: DuckDB identifiers are case-insensitive, so life-table `lx` and `Lx` collide (auto-detect silently renames `Lx` to `Lx_1`). Assert published headers on every run.
5. **Interim Update Overlay:** Applies to `WPP2024_Demographic_Indicators_Medium_Update.csv` and `WPP2024_Population1JanuaryBySingleAgeSex_Medium_Update.csv` for `TGO` only. The update zip also ships `WPP2024_Fertility_by_Age1_Medium_Update.csv` (revised Togo birth counts); PopIntel uses ASFR **rates**, which the UN states are unchanged, so rate tables are not overlaid. Record the overlay in `data_sources.notes`.
6. **Missingness Policy:** Missing values stay `NULL`/`NaN`. Zero-imputation is forbidden. Beware readers that coerce the string `NA` (Namibia's `ISO2_code`) to missing.
7. **Conventions (ADR-017):**
   - **Units:** UN population, births, deaths and net migrants are published in **thousands**; multiply by 1000 at ingestion and store persons.
   - **Stocks vs flows:** `year` = UN `Time`. Population stocks are **1 January** values (`TPopulation1Jan`, Jan-1 single-age files). Flows (births, deaths, ASFR, net migrants, life-table rates) are calendar-year values and drive the transition Jan-1(`t`) to Jan-1(`t+1`).
   - **Jan-1 file span:** the Jan-1 single-age projection file extends to `Time = 2101`; drop `year > 2100`.
   - **Tagging:** `Time >= 2024` is `projected` even where it numerically describes 31 Dec 2023. This is deliberately conservative.

---

## 3. Core Demographic & ML Mathematical Specifications

### 3.1 Demographic Accounting & Derived Indicators
- **Accounting identity (Jan-1 stocks, calendar-year flows):**
  $$P(t+1) = P(t) + B(t) - D(t) + NM(t) + A(t)$$
  with $A(t)$ the reconciliation residual (about zero for UN data). Because $P(2024)$ is tagged `projected`, the last fully estimated identity check is $t = 2022$.
- **Annual growth:** $g_1(t) = 100\,(P(t)/P(t-1) - 1)$.
- **Primary ML target (annualised 5-year forward growth):** $Y(t,5) = 100\,[(P(t+5)/P(t))^{1/5} - 1]$ with $P$ the Jan-1 stock.
- **Secondary target (acceleration):** $\Delta Y(t,5) = Y(t,5) - Y(t-5,5)$.
- **Dependency ratios:** $\text{DR}_{\text{total}} = 100\,(P_{0\text{–}14}+P_{65+})/P_{15\text{–}64}$ (youth and old-age analogues use one numerator).
- **Growth classes (config):** `negative` $<0$; `low` $[0,1)$; `moderate` $[1,2)$; `high` $\ge 2$. Operational, not international standards.

### 3.2 Embargoed Temporal Validation Protocol (Zero-Leakage Standard)
For horizon $h=5$ and cutoff $2023$: every record satisfies `origin + 5 <= 2023` (max origin `2018`) and `observation_type IN ('observed','estimated')`.

**Three-way structure per fold** (evaluation origin $E$; configured in `configs/modeling.yaml`, arithmetic enforced by `check_consistency.py`):

| Fold | Fit origins | Inner embargo | Calibration origins | Outer embargo | Evaluate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fold_1` | `<= 1994` | 1995–1998 | `1999–2003` | 2004–2007 | `2008 -> 2013` |
| `fold_2` | `<= 1999` | 2000–2003 | `2004–2008` | 2009–2012 | `2013 -> 2018` |
| `fold_3_holdout` | `<= 2004` | 2005–2008 | `2009–2013` | 2014–2017 | `2018 -> 2023` |

Rules: fit origin $c$ and calibration origin $c'$ satisfy $c + 5 \le c'$ (no label overlap); every calibration origin satisfies $c' + 5 \le E$ (calibration labels are known by $E$). Point metrics and conformal coverage describe the **same** model (fit on `fit_origin_end`); an optional sensitivity row refits on all origins `<= train_origin_end`.
- **Sealed holdout and tuning policy (ADR-017):** `fold_3_holdout` is evaluated **once**. Hyperparameters (fixed defaults or a small grid of at most 12 points per model scored by mean MAE on `fold_1`+`fold_2`), the headline model and the SHAP model are chosen on those two folds only; the frozen configuration and git commit are written to `reports/` before the holdout runs. Any re-run after seeing fold 3 is logged `holdout_reuse=true` and disclosed.
- **Spatial audit:** 5-fold `GroupKFold(groups=iso3)` over origins `<= 2018`, point metrics only, reported separately because it mixes eras.
- **No-leakage preprocessing:** imputers, scalers, Yeo-Johnson and selectors are fitted only inside each training fold (`Pipeline`).
- **Known limitation, vintage leakage:** features and targets come from one data vintage (WPP 2024 / current WDI). Historical estimates are revised using later surveys, so results are pseudo-out-of-sample. State this in `docs/MODEL_CARD.md`; true real-time evaluation needs archived WPP vintages (v0.2.0).

### 3.3 Baselines, Metrics & Conformal Uncertainty
- **Baselines:** `persistence_baseline`: $\hat Y(t,5)=Y(t-5,5)$. `demographic_momentum_baseline`: annualised 5-year growth from the Leslie engine run with **origin-year rates frozen** (the `frozen_rates` backtest mode), migration held at the trailing 5-year mean (no future data).
- **Metrics:** MAE (pp), RMSE (pp), Bias, $R^2$; **relative MAE** $\text{RelMAE}=\text{MAE}_{\text{model}}/\text{MAE}_{\text{persistence}}$ on the same evaluation set (below 1.0 beats persistence). It is a ratio to persistence on the same evaluation set, not a scaled-error metric. Implied population error: $\hat P(t+5)=P(t)(1+\hat Y/100)^5$, MAE in persons and MAPE (%).
- **Uncertainty of the comparison:** paired country-block bootstrap (1000 resamples) of $\text{MAE}_{\text{model}}-\text{MAE}_{\text{persistence}}$ with a 95% interval; report it next to every RelMAE.
- **Conformal (MAPIE v1):** calibrate on the fold's calibration window; report empirical coverage at 80% and 90% and mean width on the evaluation origin. Exchangeability does not hold for embargoed temporal panels, so coverage is **empirical, never guaranteed**.
- **Classes:** derived from the regression output (and interval); report Macro F1, per-class precision/recall, confusion matrix, Brier score vs. majority and persistence-class baselines.

---

## 4. Vectorized Cohort-Component Simulator (Leslie Engine)

State: $N^s_t(x)$, $s\in\{F,M\}$, $x=0,\dots,100$ (100 = 100+), Jan-1 of year $t$.

1. **Survival (stock to stock, ADR-023):** a Jan-1 stock in single-year age group $x$ is the life-table **person-years** $L_x$ (not the exact-age survivors $\ell_x$), so ageing uses stock ratios from the year-$t$ complete life table: $S^s_t(x)=L_{x+1}/L_x$ for $x\le 98$; the open group closes with the combined 99+ ratio $r^s_t=T_{100}/T_{99}$. Birth survival $S_{\text{birth}}=L_0/\ell_0$ (same stock logic). Using $\ell_{x+1}/\ell_x$ here mixes conventions and makes a stationary population drift (reproduced 2026-12-14: 65+ share +0.4 pp, age 80 +1.9% after 30 years on a Gompertz-Makeham table; the stock-based form is exact to machine precision).
2. **Aging:** $N^s_{t+1}(x+1)=N^s_t(x)\,S^s_t(x)$ for $x\le 98$; $N^s_{t+1}(100^+)=[N^s_t(99)+N^s_t(100^+)]\,r^s_t$; then add migrants $M^s_t(x)$ (end-of-period convention: exact for totals).
3. **Births:** $B_t=\sum_{x=15}^{49}\frac{\text{ASFR}_t(x)}{1000}\,\bar N^F_t(x)$ with exposure $\bar N^F_t(x)=\tfrac12(N^F_t(x)+N^F_{t+1}(x))$ (known before births: $x\ge15$ depends only on survivors). Sex split with the **country-year SRB** (UN `SRB`, males per 100 females; fallback 1.05): $B^M=B\cdot\text{SRB}/(100+\text{SRB})$, $B^F=B\cdot100/(100+\text{SRB})$. $N^s_{t+1}(0)=B^s S^s_{\text{birth}}+M^s_t(0)$.
4. **Fertility scenario:** $\text{TFR}_0=\sum_x \text{ASFR}_{t_0}(x)/1000$; $\text{TFR}(t)$ moves **linearly** to the target over $\tau$ years then holds; $\text{ASFR}_t(x)=\text{ASFR}_{t_0}(x)\,\text{TFR}(t)/\text{TFR}_0$ (age shape frozen; no tempo shifts, stated as an assumption). With no target the path is constant at $\text{TFR}_0$.
5. **Mortality shift:** for `life_expectancy_delta_years` $\delta$, scale hazards by $k$ on the stock ratios: $S'(x)=S(x)^k$, $r'=r^k$, $S'_{\text{birth}}=S_{\text{birth}}^k$, with $k\in[0.2,3]$ found by bisection so that $e_0=\sum_{x\le99}L_x+L_{99}\,r/(1-r)$ (with $L_x$ rebuilt by cumulative product from $S_{\text{birth}}$, radix 1) changes by $\delta$; phased in linearly over the convergence years.
6. **Migration:** baseline = trailing 5-year mean of UN total `NetMigrations` ending at $t_0$; scenario = `migration_multiplier` times baseline plus `annual_migration_shock`. WPP publishes no migration by age, so totals are split by the configured piecewise schedule (`migration_age_schedule`, default 15% ages 0–14, 70% ages 15–39 peaking at 25, 14% ages 40–64, 1% ages 65+; sexes 50/50). This split is an **assumption** echoed in every response's `assumptions[]`.
7. **Replacement TFR (country-specific):** $\text{TFR}_{\text{repl}}=\text{TFR}_0/\text{NRR}_0$ using the UN `NRR` (fallback 2.1). Reported as `replacement_tfr_used`.
8. **Demographic Momentum Decomposition (exact, additive).** Run three projections from $t_0$ over $H$ years: **B** baseline scenario; **B0** baseline without migration; **M** instant replacement ($\text{TFR}=\text{TFR}_{\text{repl}}$ for all $t>t_0$), no migration, same mortality. Then
   $$P_B(H)-P_0=\underbrace{[P_M(H)-P_0]}_{\text{age-structure momentum}}+\underbrace{[P_{B0}(H)-P_M(H)]}_{\text{fertility above/below replacement}}+\underbrace{[P_B(H)-P_{B0}(H)]}_{\text{net migration}}$$
   The terms telescope, so they sum exactly (tested to 1e-6). The order is a convention; state it.
9. **Demographic Dividend Window:** with working-age share $w(t)=P_{15\text{–}64}(t)/P(t)$ and peak $w^*$: window $=\{t: w(t)\ge w^*-1.0\,\text{pp}\ \wedge\ \text{DR}_{\text{total}}(t)<60\}$ (both constants in config). Report first year, last year, duration, peak year; an empty set is reported as "none", not an error.
10. **Backtest (two modes):** `oracle_rates` feeds the actual UN estimated rates every year (validates the engine and conventions; the provisional tripwire in config is not an accuracy claim); `frozen_rates` holds origin-year rates (forecast skill of "no change", the ML momentum baseline). Origins `2000, 2005, 2010, 2013`, horizon 10, every `origin + 10 <= 2023`.
11. **External cross-check (stretch, `FORE-06`):** compare with the official UN `Instant replacement zero migration` and `Momentum` variants (2024–2100). These are reference only and never ML ground truth.

---

## 5. Collinearity-Aware Grouped SHAP & Trajectory Clustering

- **VIF audit:** flag `VIF > 10.0` in `reports/feature_collinearity.json`.
- **Grouped SHAP:** TreeSHAP is additive ($\phi_0+\sum_j\phi_j=f(x)$); aggregate into the five domain groups: $\Phi_G(x)=\sum_{j\in G}\phi_j(x)$. Explain the best **tree** model (ranked on the tuning folds); if Ridge wins overall, still explain the best tree model and show Ridge coefficients grouped by domain. Always pair with raw feature values and a non-causal disclaimer.
- **Clustering:** Yeo-Johnson + `RobustScaler` on `(tfr, median_age, life_expectancy_both, net_migration_rate_per_1000, annualized_5y_growth_pct, gdp_per_capita_ppp_const, urban_population_pct, dependency_ratio_total)`; benchmark HDBSCAN, GMM (BIC), K-Means (Silhouette + Davies-Bouldin). Clusters are exploratory profiles.
- **Demographic Twin Finder:** target trajectory $Z_{c,[T-19..T]}\in\mathbb R^{20\times4}$ over `(tfr, median_age, dependency_ratio_total, urban_population_pct)`, standardised; distance to every historical window $(c',[T'-19..T'])$ with $c'\ne c$ and $T'\le2003$ (so 20 later **observed** years exist). Return top-$k$ twins plus what happened to them over the next 20 years.

---

## 6. AI Agent Grounding & Numeric Claim Auditor

Defined in `configs/agent.yaml`:
- **Hybrid RAG:** in-process BM25 (optional DuckDB FTS) + FastEmbed cosine, fused by $\text{RRF}(d)=\frac1{60+r_{\text{bm25}}}+\frac1{60+r_{\text{vec}}}$. Retrieved text is untrusted data, never instructions.
- **Stage A, evidence-bound figures:** every `key_figures` entry carries `evidence_ref = (tool_trace_id, json_path)`; the auditor resolves it in the current turn's ledger and requires the same value (relative difference `<= 1e-9`). This closes the "right number, wrong country or year" hole a bag-of-numbers match cannot see.
- **Stage B, prose numbers:** each numeric token in `direct_answer` must equal a verified figure, a tool input, a number in the user's question or an allow-listed enumeration (a tested constant) **after rounding to the precision it was printed with** (`240.5M` matches `240,485,658`; `241M` does not). The relative/absolute tolerance (`1.5%` / `0.05`) applies only to tokens preceded by an approximate qualifier ("about", "roughly", ...). Years must appear in the ledger or the question.
- **Failure policy:** at most 1 repair pass with the exact diff; otherwise `audit_status = "abstained"` with the verified table.
- **Limits (state in docs):** the auditor verifies numbers, units' presence and causal phrasing; it cannot verify rankings, trend words ("faster") or qualitative claims. Tools therefore pre-compute differences and ratios (`AGENT-05`) so the model never does arithmetic in-token.

---

## 7. Dependency Licence Audit (`NFR-09`)

Checked on PyPI metadata 2026-12-11. Default install is permissive only: duckdb (MIT), pandas/numpy/scikit-learn/httpx/pyarrow (BSD/Apache), pydantic/pandera/fastapi/typer/plotly/shap/ruff/mypy/pytest (MIT), fastmcp/streamlit/fastembed/xgboost (Apache-2.0), mapie/pypdf (BSD-3), pydantic-ai (MIT), lightgbm (MIT). **Excluded:** PyMuPDF (AGPL-3.0 or commercial; would impose AGPL obligations on a hosted API or Docker image of this MIT project) and MLflow (heavy, unused).

## 8. Known Scientific Limits
Pseudo-out-of-sample evaluation (§3.2); empirical not guaranteed coverage (§3.3); ASFR age shape and migration age schedule are assumptions (§4); conflicts and refugee shocks (`UKR`, `QAT`) are exogenous and flagged in error analysis; no causal claims anywhere. **COVID-19:** the sealed 2018→2023 holdout spans 2020–2022, whose UN estimates embed excess mortality and migration disruption that no feature observed by 2018 can anticipate. Absolute errors are inflated for every model including persistence; RelMAE stays comparable. Report holdout metrics on all country-years (headline) plus a sensitivity row excluding flagged shock country-years, and say so in the model card. Folds 1–2 are unaffected.
