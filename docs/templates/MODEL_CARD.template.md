# Model Card — PopIntel Growth Benchmark (TEMPLATE)

> Copy to `docs/MODEL_CARD.md` in Phase 6. Fill every field ONLY from files in `reports/`. If it was not measured, write "not measured". Delete this note.

## 1. Task and Scope
Predict annualised 5-year population growth (pp) from origin `t` using only data observed up to `t`. Not a policy or causal tool.

## 2. Data
UN WPP 2024 (estimates <= 2023) and World Bank WDI; dataset version `{dataset_version}`; panel size `{n_countries}` x `{n_origins}` (source: `reports/data_quality.json`).

## 3. Protocol
Tuning and model selection used folds 1–2 only; the final fold was evaluated `{1|n}` time(s) (`holdout_reuse={false|true}`). Three-way embargoed rolling origins (`configs/modeling.yaml`): fit / calibration / eval folds `{2008, 2013, 2018}`; separate country GroupKFold audit. **Pseudo-out-of-sample:** single data vintage; historical estimates are revised using later surveys.

## 4. Results (copy from `reports/ml_benchmark.md`)
| Model | MAE (pp) | RMSE (pp) | Bias (pp) | RelMAE vs persistence [95% bootstrap CI] | 80% coverage | 90% coverage |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| persistence | | | | 1.00 | n/a | n/a |
| demographic momentum | | | | | n/a | n/a |
| ridge / rf / lightgbm / xgboost | | | | | | |

Plain-language verdict (must say if baselines win): `{verdict}`. Coverage is empirical, not guaranteed.

## 5. Explainability
Grouped SHAP (fertility, mortality_health, age_structure, migration, socioeconomic) describes statistical association in the model, never causal effects.

## 6. Failure Modes
Top-10 worst country-years and cause notes (conflict, refugee displacement): `{from report}`. **COVID-19:** the 2018→2023 holdout includes 2020–22; report holdout metrics on all country-years and a sensitivity row excluding flagged shocks (`{from report}`); errors are inflated for every model including persistence. Small countries and rapid shocks are poorly predicted.

## 7. Simulator
Backtest origins 2000/2005/2010/2013, oracle and frozen modes, errors from `reports/simulator_backtest.json`. Assumptions: frozen ASFR shape, configured migration age schedule, end-of-period migration.

## 8. Ethical and Intended Use
Educational/analytical; do not use for allocation of resources without expert review. Uncertainty is mandatory in any presentation.
