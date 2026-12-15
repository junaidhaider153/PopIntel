# Model Card — PopIntel Demographic Growth Benchmark & Cohort Simulator

**Version:** 1.3.1 | **Dataset Version:** `2026.12` | **Schema Version:** `1.3`  
**Audit Trail:** `reports/frozen_model_selection.json`, `reports/sealed_holdout_results.json`, `reports/shap_summary.json`, `reports/feature_collinearity.json`, `reports/clustering_summary.json`, `reports/ml_benchmark.md`, `reports/experiments.csv`, `reports/simulator_backtest.json`, `reports/api_latency.json`, `reports/provider_spike.json`.

---

## 1. Task and Scope

- **Primary ML Task:** Predict annualized 5-year population growth rate (`annualized_5y_growth_pct`, in percentage points per year: $100 \times ((P(t+5)/P(t))^{1/5} - 1)$) from origin year `t` using strictly backward-looking demographic and socioeconomic features observed on or before `t`.
- **Derived Classification:** Map point predictions and signed split-conformal calibration residuals to 4 operational growth regimes (`negative < 0.0`, `low [0.0, 1.0)`, `moderate [1.0, 2.0)`, `high >= 2.0` pp/yr; ADR-015, configurable thresholds, not international standards).
- **Cohort Simulator:** Deterministic single-year (`0..100+`) two-sex Leslie cohort-component engine with exact 3-run additive demographic momentum decomposition and demographic dividend window detection.
- **Out-of-Scope:** PopIntel is an analytical and educational benchmark platform—not a policy optimization, resource-allocation, or causal inference system.

---

## 2. Data

- **Sources:** UN World Population Prospects 2024 (including Jan 2026 rev.1 Togo interim count update; historical estimates strictly `year <= 2023`, `observation_type IN ('observed', 'estimated')`) and World Bank WDI API v2 (`year <= 2023`, sovereign countries only; 79 World Bank regional/income aggregates excluded).
- **Dataset Version:** `2026.12` (source: `reports/data_quality.json`, generated `2026-12-15T10:51:20Z`).
- **Full Database Coverage:** `237` total UN locations (`200` sovereign countries, `37` non-sovereign territories), `29` indicators (`17` UN WPP + `12` World Bank WDI), `774,267` rows in `country_demographics`, `7,228,974` rows in `country_age_sex_cohorts`.
- **ML-Eligible Panel (`population_jan1 >= 1,000,000`, sovereign countries only):**
  - Observed feature panel (`1960–2023`, `require_target=False`): `158` sovereign countries $\times$ `64` annual origins = `9,526` country-year rows.
  - Supervised target panel (`1960–2018`, with valid 5-year observed target `P(t+5) <= 2023`): `158` sovereign countries $\times$ `59` annual origins = `8,736` country-year rows.
  - Pre-holdout collinearity audit subset (`1960–2013`): `157` sovereign countries, `7,947` country-year rows, `78` engineered features (`7` World Bank covariates flagged `missing_rate > 0.40` and excluded inside each fold using fit-split missingness only; `wb_population_total` and `wb_tfr` permanently excluded from ML features due to shared upstream UN WPP lineage).

---

## 3. Protocol

- **Hard Ground-Truth Cutoff:** `year <= 2023` and `observation_type IN ('observed', 'estimated')`. Official UN projections (`year >= 2024`) are never used for training, tuning, calibration, or evaluation.
- **Three-Way Embargoed Rolling Origins (`configs/modeling.yaml`, mandatory 5-year inner and outer embargoes, random seed `42`):**
  - `fold_1` (tuning): fit `<= 1994`, calibration `1999–2003`, evaluation origin `2008` (`2008 -> 2013`, `N = 157`).
  - `fold_2` (tuning): fit `<= 1999`, calibration `2004–2008`, evaluation origin `2013` (`2013 -> 2018`, `N = 157`).
  - `fold_3_holdout` (sealed): fit `<= 2004`, calibration `2009–2013`, evaluation origin `2018` (`2018 -> 2023`, `N = 158`).
- **Sealed Holdout Discipline (ADR-017):** Hyperparameter tuning (`tune_20261214T151013Z_9d0a05`) and model selection used `fold_1` and `fold_2` only. The final sealed holdout (`holdout_20261214T152301Z_839ee6`) was evaluated **1 time** (`holdout_reuse=False`). No retroactive model swapping was performed after inspecting holdout scores.
- **Frozen Active Artifacts:**
  - Headline ML model: `ridge_regression` (`alpha=500.0`, version `ridge_regression_conformal_holdout_20261214T152301Z_839ee6`, SHA-256 `9a070a6d2a05b815...`).
  - Best tree model (for Grouped TreeSHAP): `xgboost_regressor` (`n_estimators=300`, `learning_rate=0.03`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, version `xgboost_regressor_conformal_holdout_20261214T152301Z_839ee6`, SHA-256 `68a5e8d3c6682c6e...`).
- **Spatial Audit:** Separate 5-fold `GroupKFold` by `iso3` across origins `<= 2018` (`point metrics only`, zero country overlap). Because GroupKFold mixes eras, it is reported separately and never as the primary temporal score.
- **Pseudo-Out-of-Sample Single-Vintage Caveat:** Features and targets originate from a single data vintage (UN WPP 2024 / Dec 2026 World Bank WDI). Historical estimates incorporate retroactive census and survey revisions; true real-time multi-vintage forecast evaluation is **not measured** in v0.1.0. Post-2023 realized forecast accuracy is **not measured**.

---

## 4. Results

### 4.1 Tuning-Fold Selection (`fold_1` + `fold_2` Mean MAE, `N = 157` per fold)

| Candidate / Baseline | Mean Tuning MAE (pp) | `fold_1` (2008) MAE (pp) | `fold_2` (2013) MAE (pp) | Selected Hyperparameters |
| :--- | :---: | :---: | :---: | :--- |
| `demographic_momentum_baseline` | **0.3509** | 0.3354 | 0.3664 | Zero-parameter frozen-rate Leslie |
| `ridge_regression` *(frozen headline ML)* | **0.3518** | 0.3439 | 0.3597 | `alpha=500.0` |
| `xgboost_regressor` *(frozen best tree)* | 0.3705 | 0.4178 | 0.3232 | `n_estimators=300, lr=0.03, max_depth=5, subsample=0.8, colsample=0.8` |
| `lightgbm_regressor` | 0.3876 | 0.4277 | 0.3475 | `n_estimators=150, lr=0.05, num_leaves=15, min_child_samples=20` |
| `random_forest_regressor` | 0.4420 | 0.4810 | 0.4029 | `n_estimators=200, max_depth=8, min_samples_leaf=5` |
| `persistence_baseline` | 0.4541 | 0.4381 | 0.4702 | Zero-parameter `Y_hat(t,t+5) = Y(t-5,t)` |

### 4.2 Sealed Holdout Fold (`fold_3_holdout`, Origin `2018 -> 2023`, `N = 158`, `holdout_reuse=False`)

| Model | MAE (pp) | RMSE (pp) | Bias (pp) | R^2 | RelMAE vs Persistence [95% bootstrap CI] | No-Shock MAE (`n=156`) | 80% Coverage (Width) | 90% Coverage (Width) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `persistence_baseline` | 0.5202 | 1.0873 | +0.2297 | 0.1784 | 1.0000 [1.000, 1.000] | 0.4714 | n/a | n/a |
| `demographic_momentum_baseline` | 0.3491 | 0.7595 | +0.0171 | 0.5991 | 0.6710 [0.585, 0.759] | 0.3152 | n/a | n/a |
| `ridge_regression` *(frozen headline)* | 0.3141 | 0.5333 | +0.0434 | 0.8024 | 0.6037 [0.519, 0.726] | 0.2844 | 80.4% (0.82 pp) | 91.1% (1.37 pp) |
| `random_forest_regressor` | 0.2849 | 0.4889 | +0.0583 | 0.8339 | 0.5477 [0.443, 0.704] | 0.2640 | 82.3% (0.96 pp) | 93.7% (1.64 pp) |
| `lightgbm_regressor` | 0.2948 | 0.5014 | +0.1008 | 0.8253 | 0.5667 [0.448, 0.740] | 0.2717 | 82.9% (0.91 pp) | 93.0% (1.57 pp) |
| `xgboost_regressor` *(frozen best tree)* | 0.2890 | 0.4890 | +0.1160 | 0.8338 | 0.5556 [0.438, 0.722] | 0.2615 | 79.1% (0.85 pp) | 93.7% (1.47 pp) |

**Plain-Language Verdict:** On tuning folds (`fold_1` + `fold_2`), the zero-parameter frozen-rate **`demographic_momentum_baseline`** beat every ML model (`0.3509 pp` vs. `0.3518 pp` for `ridge_regression`), confirming that simple cohort-component math is a strong demographic baseline. On the single-pass sealed holdout (`fold_3_holdout`, `2018 -> 2023`), all four ML models outperformed both `persistence_baseline` (`0.5202 pp`) and `demographic_momentum_baseline` (`0.3491 pp`), with frozen headline `ridge_regression` reaching `0.3141 pp` MAE (RelMAE `0.6037`, 95% bootstrap CI `[0.519, 0.726]`, statistically significant vs. persistence). Although `random_forest_regressor` (`0.2849 pp`) and `xgboost_regressor` (`0.2890 pp`) achieved lower raw holdout MAE, the frozen headline selection (`ridge_regression`) was retained without retroactive re-selection. **Conformal coverage is empirical, not guaranteed** (`coverage_reported_as = empirical_not_guaranteed`) because country-year panels are temporally non-exchangeable.

### 4.3 Derived 4-Class Growth Classification (`fold_3_holdout`, `N = 158`)

| Model | Accuracy | Macro F1 | Multiclass Brier Score |
| :--- | :---: | :---: | :---: |
| `ridge_regression` (derived + calibrated residuals) | 77.22% | 0.7711 | 0.3243 |
| `persistence_class_baseline` | 75.32% | 0.7471 | 0.4937 |
| `majority_baseline` | 27.85% | 0.1089 | 0.8019 |

### 4.4 Non-Temporal 5-Fold Country GroupKFold Spatial Audit (`ridge_regression`)

- Mean unseen-country MAE across 5 folds (`31–32` held-out countries per fold, `1,744–1,750` eval rows per fold): **`0.3237 pp`** (fold MAEs: `0.3008`, `0.3088`, `0.3311`, `0.3122`, `0.3655 pp`; fold RMSEs: `0.8370`, `0.5631`, `0.7283`, `0.5763`, `0.6745 pp`).

### 4.5 Exploratory Clustering (`2023`, `158` Sovereign Countries) & Historical Demographic Twins

- **Label:** `exploratory_profile_not_causal` (preprocessing: `yeo_johnson_and_robust_scaler`, random seed `42`).
  - `HDBSCAN`: `3` clusters, `68` outliers (`-1`), Silhouette = `0.4514`, Davies-Bouldin = `0.8400`.
  - `GMM` (best BIC): `k = 6`, BIC = `1344.29`, Silhouette = `0.2181`.
  - `K-Means` baseline (best Silhouette): `k = 4`, Silhouette = `0.3893`, Davies-Bouldin = `0.8123`.
- **Demographic Twins (`MODEL-05`):** Descriptive 20-year standardized trajectory analog finder (`tfr`, `median_age`, `dependency_ratio_total`, `urban_population_pct`) over contiguous observed windows ending `<= 2003` so all subsequent 20-year outcomes are 100% observed (`<= 2023`); own country is always excluded. Reference probe (`PAK`, `2023`, `top_k=3`): `KGZ` (`1973–1992`, distance `0.862905`), `PHL` (`1984–2003`, distance `0.943663`), `MYS` (`1971–1990`, distance `1.179951`).

---

## 5. Explainability

- **Collinearity Motivation (`reports/feature_collinearity.json`):** Pre-holdout VIF screening (`year <= 2013`, `78` features, `7,947` rows, `157` countries) identified `11` exact-collinear features (e.g., age-group shares summing to `100%`) and `61` total features with `VIF > 10.0`. Per-feature SHAP values are therefore aggregated into domain groups so correlated lags and vital-rate variants are interpreted jointly.
- **Exact Additivity Verification (`reports/shap_summary.json`):**
  - Frozen best tree (`xgboost_regressor`, Grouped TreeSHAP): max additivity error = `2.419e-06` (tolerance `1.0e-04`).
  - Frozen headline model (`ridge_regression`, Grouped Linear Attribution): max additivity error = `8.882e-16` (tolerance `1.0e-09`).
- **Global Grouped Importance (`fold_3_holdout`, `N = 158`):**

| Domain Group | Feature Count | XGBoost TreeSHAP Mean\|SHAP\| (Mean Signed) | Ridge Linear Mean\|Attr\| (Mean Signed) |
| :--- | :---: | :---: | :---: |
| `other_dynamics` | 13 | 0.6404 pp (-0.2858) | 0.3257 pp (-0.1397) |
| `fertility` | 16 | 0.2903 pp (-0.2030) | 0.7821 pp (-0.6474) |
| `age_structure` | 13 | 0.1817 pp (-0.1052) | 0.3725 pp (-0.2034) |
| `migration` | 7 | 0.1488 pp (-0.0064) | 0.1328 pp (+0.0181) |
| `mortality_health` | 21 | 0.0867 pp (+0.0568) | 0.3011 pp (+0.2687) |
| `socioeconomic` | 13 | 0.0379 pp (+0.0099) | 0.1095 pp (+0.1006) |

- **Non-Causal Framing:** Grouped SHAP values and linear attributions describe statistical associations inside the predictive model—never causal mechanisms or intervention outcomes.

---

## 6. Failure Modes

### 6.1 Top-10 Worst Country-Year Errors (`ridge_regression` on `fold_3_holdout`, `2018 -> 2023`)

| Rank | ISO3 | Country | Observed (pp/yr) | Predicted (pp/yr) | Signed Error (pp) | Abs Error (pp) | Exogenous Shock Context |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `UKR` | Ukraine | -3.457 | -0.495 | +2.963 | 2.963 | Armed conflict refugee displacement (`ukraine_war_refugees`), `covid19` |
| 2 | `SYR` | Syrian Arab Republic | +3.691 | +0.956 | -2.735 | 2.735 | Conflict displacement / return flows, `covid19` |
| 3 | `QAT` | Qatar | +1.440 | +3.742 | +2.302 | 2.302 | Expatriate labor-migration volatility (`gulf_migration_booms`), `covid19` |
| 4 | `BHR` | Bahrain | +0.652 | +2.064 | +1.412 | 1.412 | Expatriate migration swings, `covid19` |
| 5 | `SSD` | South Sudan | +2.277 | +0.901 | -1.376 | 1.376 | Refugee return/displacement volatility, `covid19` |
| 6 | `LBN` | Lebanon | -1.056 | +0.316 | +1.372 | 1.372 | Economic crisis emigration & refugee flows, `covid19` |
| 7 | `OMN` | Oman | +1.478 | +2.664 | +1.187 | 1.187 | Expatriate migration volatility, `covid19` |
| 8 | `JOR` | Jordan | +1.870 | +3.045 | +1.175 | 1.175 | Regional refugee inflows/outflows, `covid19` |
| 9 | `VEN` | Venezuela (Bolivarian Republic of) | -1.408 | -0.257 | +1.152 | 1.152 | Large-scale regional emigration, `covid19` |
| 10 | `CAF` | Central African Republic | +0.960 | +2.048 | +1.088 | 1.088 | Conflict displacement, `covid19` |

### 6.2 COVID-19 & Exogenous Shock Sensitivity

- The `2018 -> 2023` holdout spans the global 2020–2022 COVID-19 pandemic window (`covid19` flagged across all countries), inflating errors for every model including `persistence_baseline` (`0.5202 pp` vs. `0.4541 pp` tuning mean).
- Secondary sensitivity excluding the two country-specific shock flags overlapping `2018 -> 2023` (`UKR` war refugees and `QAT` Gulf migration boom, `n = 156` vs. unfiltered `n = 158`): `persistence_baseline` MAE drops `0.5202 -> 0.4714 pp`, `demographic_momentum_baseline` `0.3491 -> 0.3152 pp`, and `ridge_regression` `0.3141 -> 0.2844 pp`. Unfiltered headline metrics remain the primary reported numbers.
- **Structural Weaknesses:** Small populations (filtered below `1,000,000` in ML, visible in simulator micro-states like `MCO`, `MHL`, `NRU`), abrupt armed conflicts, mass refugee outflows, and expatriate labor-policy shifts cannot be anticipated from smooth demographic indicators alone.

---

## 7. Simulator, API Latency & AI Agent Verification

### 7.1 Cohort-Component Simulator Historical Backtest (`reports/simulator_backtest.json`)

- **Origins & Horizon:** `2000`, `2005`, `2010`, `2013` over a `10`-year horizon (`target_year <= 2023`, `200` sovereign countries $\times$ `4` origins = `800` country-origins, **`0` skipped**, wall time `5.74 s`).
- **Assumptions (disclosed in every API/UI/CLI output):** Frozen origin-year ASFR age shape scaled to target TFR; proportional-hazard mortality scaling ($p'(x) = p(x)^k$) via bisection for life-expectancy shifts; trailing 5-year net migration baseline allocated across a fixed piecewise age-sex schedule (`0–14`: 15%, `15–39`: 70% triangular peaking at age 25, `40–64`: 14%, `65–100+`: 1%, 50/50 sex split) applied at end-of-period with observable non-negativity clamping.

| Backtest Mode | Country-Origins | Total Pop MAPE (%) | Median APE (%) | Total Pop MAE (persons) | Median Age MAE (yr) | Dependency Ratio MAE (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `oracle_rates` *(engine validation)* | 800 | **0.4848%** | 0.2100% | 63,709 | 0.5100 | 1.4438 |
| `frozen_rates` *(no-change momentum skill)* | 800 | **4.6176%** | 2.2410% | 795,070 | 0.7924 | 2.8814 |

- **Oracle Tripwire:** `0.4848% < 2.0%` provisional tripwire threshold (**PASS**). Worst `oracle_rates` errors occur in micro-states or extreme migration-boom economies (`MCO 2010->2020`: 10.84%, `MCO 2013->2023`: 10.22%, `QAT 2005->2015`: 6.52%, `OMN 2010->2020`: 5.70%) where UN total net migration deviates from the assumed piecewise age schedule.
- **Simulator Latency (`NFR-01`):** Active 50-year scenario (`tfr_target=2.1`, `life_expectancy_delta_years=+3.0`, 30 runs): `p50 = 18.475 ms`, `p95 = 18.969 ms` (`< 20 ms` binding SLO, `< 50 ms` CI guard — **PASS**).

### 7.2 REST API Deterministic Latency (`reports/api_latency.json`, `NFR-02`)

- Measured against the full `data/processed/popintel.duckdb` (`237` locations, `7.23M` cohort rows) across all `12` deterministic REST endpoints: **12/12 PASS** `< 200 ms` warm p95 (range `3.52 ms` on `GET /health` to `77.63 ms` on `GET /v1/indicators`; `POST /v1/ml/twins` warm p95 `42.56 ms`, cold `179.37 ms`; `POST /v1/simulate/cohort` warm p95 `31.06 ms`).

### 7.3 AI Agent Provider Spike & Claim Auditor (`reports/provider_spike.json`, `tests/evals/test_claim_auditor.py`)

- **Deterministic Claim Auditor (`NFR-03`):** Two-stage evidence-bound numeric verification (`max_unverified_numeric_claims = 0`) + causal phrase guard achieved **`27/27` (100%)** adversarial catch rate and **`0/15` (0%)** false abstentions on valid rounded answers (`47` eval tests passing).
- **LLM Provider Spike (`AGENT-04`):** Live 10-prompt benchmark on `gemini-3.5-flash-lite` (`2026-12-14T20:18:51Z`) selected `tool` output mode (`9/10` = 90.0% overall schema-valid, `9/9` = 100.0% excluding 1 transient HTTP 503; `p50 = 8,627.8 ms`, `p95 = 18,133.1 ms`; first-pass audit rate `4/10` prior to single-pass repair/fail-closed abstention). Local Ollama 10-prompt spike: **not measured** (optional drop-in via `.env`).

---

## 8. Ethical and Intended Use

- **Intended Use:** Educational exploration, demographic sensitivity analysis, and transparent ML benchmarking with mandatory baseline comparisons and provenance badges.
- **Misuse & Limitations:** Do not use PopIntel forecasts, clusters, demographic twins, or simulator scenarios for resource allocation, fiscal planning, humanitarian triage, or individual/group targeting without independent domain expert review.
- **Mandatory Presentation Rules:** Always present prediction intervals alongside point estimates (labeled empirical, not guaranteed), pair percentage growth with absolute population change, distinguish historical estimates (`<= 2023`) from projections/simulations (`>= 2024`), and never interpret statistical attributions or historical twins as causal claims.
