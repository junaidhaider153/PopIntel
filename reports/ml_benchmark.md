# PopIntel Phase 3 — Embargoed ML Benchmark Report

> **Reproducibility & Epistemic Notice:** Every number in this report is rendered deterministically from measured Phase 3 JSON artifacts (`reports/frozen_model_selection.json`, `reports/sealed_holdout_results.json`, `reports/shap_summary.json`, `reports/feature_collinearity.json`, `reports/clustering_summary.json`). Full per-run audit logs live in `reports/experiments.csv`.

## 1. Validation Protocol & Audit Trail

- **Dataset version:** `2026.12` (UN WPP 2024 + World Bank WDI)
- **Selection run ID:** `tune_20261214T151013Z_9d0a05` (created `2026-12-14T15:11:53.233244+00:00`)
- **Holdout run ID:** `holdout_20261214T152301Z_839ee6` (created `2026-12-14T15:23:16.255163+00:00`)
- **Git commit recorded:** `uncommitted`
- **Experiment log:** `reports/experiments.csv`
- **Sealed holdout discipline (ADR-017):** `holdout_reuse=False` (single-pass evaluation on `fold_3_holdout`, origin `2018` -> `2023`)
- **Hard ground-truth cutoff:** `year <= 2023`, `observation_type IN ('observed', 'estimated')`, sovereign countries with population `>= 1,000,000`, mandatory 5-year inner and outer embargoes.
- **Frozen Headline ML Model:** `ridge_regression` (`ridge_regression_conformal_holdout_20261214T152301Z_839ee6`, SHA-256 `9a070a6d2a05b815...`)
- **Frozen Best Tree Model (for Grouped TreeSHAP):** `xgboost_regressor` (`xgboost_regressor_conformal_holdout_20261214T152301Z_839ee6`, SHA-256 `68a5e8d3c6682c6e...`)
- **Pseudo-out-of-sample vintage caveat:** Features and targets come from ONE data vintage (WPP 2024 / current WDI). Past estimates are revised using later surveys, so this is pseudo-out-of-sample, not a true real-time forecast evaluation. State this in MODEL_CARD.md.

## 2. Tuning-Fold Model Selection (`fold_1` + `fold_2`; `fold_3_holdout` Sealed)

Models were tuned and ranked strictly on `fold_1, fold_2` by mean `mae_pp` before touching `fold_3_holdout`. Notably, the zero-parameter frozen-rate **`demographic_momentum_baseline`** achieved the lowest overall mean tuning MAE (`0.3509 pp`), narrowly ahead of headline ML model **`ridge_regression`** (`0.3518 pp`). Best tree model on tuning folds: **`xgboost_regressor`** (`0.3705 pp`).

| Fold | Candidate / Baseline | N | MAE (pp) | RMSE (pp) | Bias (pp) | R^2 | RelMAE vs Persistence (95% CI) | MAE Diff CI (pp) | Sig. vs Persistence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fold_1` (2008) | `persistence_baseline` | 157 | 0.4381 | 0.9284 | +0.0921 | 0.6435 | 1.0000 [1.000, 1.000] | [+0.0000, +0.0000] | False |
| `fold_1` (2008) | `demographic_momentum_baseline` | 157 | 0.3354 | 0.7339 | +0.0339 | 0.7772 | 0.7655 [0.682, 0.845] | [-0.1524, -0.0580] | True |
| `fold_2` (2013) | `persistence_baseline` | 157 | 0.4702 | 0.9392 | +0.1259 | 0.5900 | 1.0000 [1.000, 1.000] | [+0.0000, +0.0000] | False |
| `fold_2` (2013) | `demographic_momentum_baseline` | 157 | 0.3664 | 0.7542 | +0.0046 | 0.7357 | 0.7794 [0.703, 0.868] | [-0.1562, -0.0551] | True |
| `fold_1` (2008) | `ridge_regression` | 157 | 0.3439 | 0.6944 | -0.0206 | 0.8006 | 0.7850 [0.622, 0.986] | [-0.1943, -0.0050] | True |
| `fold_2` (2013) | `ridge_regression` | 157 | 0.3597 | 0.6614 | -0.0202 | 0.7967 | 0.7651 [0.660, 0.894] | [-0.1863, -0.0419] | True |
| `fold_1` (2008) | `random_forest_regressor` | 157 | 0.4810 | 1.1436 | -0.1767 | 0.4592 | 1.0980 [0.900, 1.344] | [-0.0449, +0.1443] | False |
| `fold_2` (2013) | `random_forest_regressor` | 157 | 0.4029 | 0.8051 | -0.1153 | 0.6988 | 0.8570 [0.734, 1.014] | [-0.1398, +0.0058] | False |
| `fold_1` (2008) | `lightgbm_regressor` | 157 | 0.4277 | 0.8567 | -0.0724 | 0.6965 | 0.9762 [0.806, 1.185] | [-0.0988, +0.0715] | False |
| `fold_2` (2013) | `lightgbm_regressor` | 157 | 0.3475 | 0.6329 | -0.0293 | 0.8138 | 0.7390 [0.637, 0.865] | [-0.1995, -0.0527] | True |
| `fold_1` (2008) | `xgboost_regressor` | 157 | 0.4178 | 0.8291 | -0.0504 | 0.7158 | 0.9535 [0.815, 1.132] | [-0.0909, +0.0456] | False |
| `fold_2` (2013) | `xgboost_regressor` | 157 | 0.3232 | 0.6419 | -0.0230 | 0.8085 | 0.6874 [0.577, 0.801] | [-0.2247, -0.0768] | True |

**Frozen Selected Hyperparameters (from tuning folds only):**

- `lightgbm_regressor`: `{"learning_rate": 0.05, "min_child_samples": 20, "n_estimators": 150, "num_leaves": 15}`
- `random_forest_regressor`: `{"max_depth": 8, "min_samples_leaf": 5, "n_estimators": 200}`
- `ridge_regression`: `{"alpha": 500.0}`
- `xgboost_regressor`: `{"colsample_bytree": 0.8, "learning_rate": 0.03, "max_depth": 5, "n_estimators": 300, "subsample": 0.8}`

## 3. Sealed Holdout Results (`fold_3_holdout`, Origin 2018 -> 2023)

- **Honest holdout note:** Frozen headline ML model `ridge_regression` was NOT swapped after seeing the holdout, even though `random_forest_regressor` achieved the lowest raw MAE on `fold_3_holdout`. All conformal coverage figures are **empirical, not guaranteed** (`coverage_reported_as = empirical_not_guaranteed`) due to temporal non-exchangeability and the 2020-2022 COVID-19 shock window.

| Candidate / Baseline | N | MAE (pp) | RMSE (pp) | Bias (pp) | R^2 | RelMAE (95% CI) | MAE Diff CI (pp) | No-Country-Shock MAE (n=156) | 80% Cov (Width) | 90% Cov (Width) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `persistence_baseline` | 158 | 0.5202 | 1.0873 | +0.2297 | 0.1784 | 1.0000 [1.000, 1.000] | [+0.0000, +0.0000] | 0.4714 | - | - |
| `demographic_momentum_baseline` | 158 | 0.3491 | 0.7595 | +0.0171 | 0.5991 | 0.6710 [0.585, 0.759] | [-0.2472, -0.1091] | 0.3152 | - | - |
| `ridge_regression` | 158 | 0.3141 | 0.5333 | +0.0434 | 0.8024 | 0.6037 [0.519, 0.726] | [-0.3171, -0.1104] | 0.2844 | 80.4% (0.82 pp) | 91.1% (1.37 pp) |
| `random_forest_regressor` | 158 | 0.2849 | 0.4889 | +0.0583 | 0.8339 | 0.5477 [0.443, 0.704] | [-0.3618, -0.1203] | 0.2640 | 82.3% (0.96 pp) | 93.7% (1.64 pp) |
| `lightgbm_regressor` | 158 | 0.2948 | 0.5014 | +0.1008 | 0.8253 | 0.5667 [0.448, 0.740] | [-0.3596, -0.1048] | 0.2717 | 82.9% (0.91 pp) | 93.0% (1.57 pp) |
| `xgboost_regressor` | 158 | 0.2890 | 0.4890 | +0.1160 | 0.8338 | 0.5556 [0.438, 0.722] | [-0.3714, -0.1090] | 0.2615 | 79.1% (0.85 pp) | 93.7% (1.47 pp) |

## 4. Derived 4-Class Growth Classification (`fold_3_holdout`)

Growth classes (`negative < 0`, `low [0, 1)`, `moderate [1, 2)`, `high >= 2`) are derived from the calibrated headline regressor + signed calibration residuals (ADR-015; no separate classifier model zoo).

| Model | N | Accuracy | Macro F1 | Multiclass Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| `ridge_regression` | 158 | 77.22% | 0.7711 | 0.3243 |
| `persistence_class_baseline` | 158 | 75.32% | 0.7471 | 0.4937 |
| `majority_baseline` | 158 | 27.85% | 0.1089 | 0.8019 |

## 5. Top-10 Worst Country-Year Errors (`ridge_regression` on `fold_3_holdout`)

| Rank | ISO3 | Country | Window | Observed (pp/yr) | Predicted (pp/yr) | Signed Err (pp) | Abs Err (pp) | Exogenous Shock Flags |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `UKR` | Ukraine | 2018->2023 | -3.457 | -0.495 | +2.963 | 2.963 | `covid19`, `ukraine_war_refugees` |
| 2 | `SYR` | Syrian Arab Republic | 2018->2023 | +3.691 | +0.956 | -2.735 | 2.735 | `covid19` |
| 3 | `QAT` | Qatar | 2018->2023 | +1.440 | +3.742 | +2.302 | 2.302 | `covid19`, `gulf_migration_booms` |
| 4 | `BHR` | Bahrain | 2018->2023 | +0.652 | +2.064 | +1.412 | 1.412 | `covid19` |
| 5 | `SSD` | South Sudan | 2018->2023 | +2.277 | +0.901 | -1.376 | 1.376 | `covid19` |
| 6 | `LBN` | Lebanon | 2018->2023 | -1.056 | +0.316 | +1.372 | 1.372 | `covid19` |
| 7 | `OMN` | Oman | 2018->2023 | +1.478 | +2.664 | +1.187 | 1.187 | `covid19` |
| 8 | `JOR` | Jordan | 2018->2023 | +1.870 | +3.045 | +1.175 | 1.175 | `covid19` |
| 9 | `VEN` | Venezuela (Bolivarian Republic of) | 2018->2023 | -1.408 | -0.257 | +1.152 | 1.152 | `covid19` |
| 10 | `CAF` | Central African Republic | 2018->2023 | +0.960 | +2.048 | +1.088 | 1.088 | `covid19` |

## 6. Non-Temporal 5-Fold Country GroupKFold Spatial Audit

Reported separately from temporal validation because GroupKFold mixes historical eras (point metrics only, zero country overlap between train and validation folds).

| Fold | Model | Train Rows | Eval Rows | Eval Countries | MAE (pp) | RMSE (pp) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `ridge_regression` | 6991 | 1745 | 31 | 0.3008 | 0.8370 |
| 1 | `ridge_regression` | 6986 | 1750 | 32 | 0.3088 | 0.5631 |
| 2 | `ridge_regression` | 6988 | 1748 | 32 | 0.3311 | 0.7283 |
| 3 | `ridge_regression` | 6987 | 1749 | 31 | 0.3122 | 0.5763 |
| 4 | `ridge_regression` | 6992 | 1744 | 32 | 0.3655 | 0.6745 |

- **Mean 5-fold unseen-country MAE:** `0.3237 pp`

## 7. Collinearity Audit & Grouped Explainability (Non-Causal)

- **Pre-holdout VIF audit (`year <= 2013`):** `78` features audited across `7947` rows (`157` countries); `7` features flagged `missing_rate > 0.40`; `11` exact-collinear features and `61` total `VIF > 10.0` features — motivating domain-grouped SHAP aggregation.
- **Non-causal disclaimer:** Statistical associations in the predictive model only; grouped SHAP values and linear attributions describe how features relate to model predictions and must not be interpreted as causal mechanisms.
- **Additivity checks:** XGBoost Grouped TreeSHAP max error = `2.419e-06` (tol `1.0e-04`); Ridge Grouped Linear max error = `8.882e-16` (tol `1.0e-09`).

| Domain Group | Features | XGBoost TreeSHAP Mean|SHAP| (Mean Signed) | Ridge Linear Mean|Attr| (Mean Signed) |
| :--- | :---: | :---: | :---: |
| `other_dynamics` | 13 | 0.6404 pp (-0.2858) | 0.3257 pp (-0.1397) |
| `fertility` | 16 | 0.2903 pp (-0.2030) | 0.7821 pp (-0.6474) |
| `age_structure` | 13 | 0.1817 pp (-0.1052) | 0.3725 pp (-0.2034) |
| `migration` | 7 | 0.1488 pp (-0.0064) | 0.1328 pp (+0.0181) |
| `mortality_health` | 21 | 0.0867 pp (+0.0568) | 0.3011 pp (+0.2687) |
| `socioeconomic` | 13 | 0.0379 pp (+0.0099) | 0.1095 pp (+0.1006) |

## 8. Exploratory Regime Clustering & Known Scientific Limits

- **Label:** `exploratory_profile_not_causal` (`158` sovereign countries, year `2023`, preprocessing `yeo_johnson_and_robust_scaler`).
- **HDBSCAN:** `3` clusters, `68` outliers (`-1`), Silhouette = `0.4514`, Davies-Bouldin = `0.8400`.
- **GMM (best BIC):** `k=6`, BIC = `1344.29`, Silhouette = `0.2181`.
- **K-Means Baseline (best Silhouette):** `k=4`, Silhouette = `0.3893`, Davies-Bouldin = `0.8123`.
- **Known limits:** (1) Single-vintage pseudo-out-of-sample evaluation (historical UN WPP 2024 / WDI revisions are embedded in features and targets); (2) conformal coverage is empirical, not guaranteed under temporal shift; (3) exogenous shocks (COVID-19 2020-2022, armed conflict refugee outflows in `UKR`/`SYR`, Gulf migration booms in `QAT`) dominate worst errors; (4) all ML feature attributions, clusters, and demographic twins are strictly associational / descriptive, never causal.
