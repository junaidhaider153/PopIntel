---
name: honest-metrics
description: "Guardrail: stop tuning and print honest per-fold metrics next to the persistence and momentum baselines with relative MAE, bootstrap CI and the worst country-years."
---
# /honest-metrics — Honest Metrics Check

Do not tune further to chase a score. Print, per fold and for the holdout:
- MAE, RMSE, Bias, R² for every model, persistence and demographic momentum on identical folds.
- `rel_mae_vs_persistence` with the paired country-block bootstrap 95% CI (a ratio to persistence on the same eval set).
- Conformal coverage at 80%/90% as empirical, plus mean width.
- The 10 worst-error country-years with a note on exogenous shocks, including COVID-19 for `fold_3_holdout`, plus a sensitivity row excluding `evaluation.known_shocks` (headline stays on all country-years).
- Confirm the sealed holdout was evaluated once; if not, report `holdout_reuse=true`.
If the model does not beat persistence with a CI excluding 1.0, say so plainly and recommend the honest wording for `reports/ml_benchmark.md`. Mention the single-vintage (pseudo-out-of-sample) limitation.
