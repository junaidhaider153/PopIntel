---
name: phase-3-ml-benchmark
description: "Phase 3 of PopIntel: World Bank adapter, leakage-safe features, three-way embargoed splits, baselines, four models with relative MAE and bootstrap CI, MAPIE v1 conformal intervals, grouped SHAP, clustering and demographic twins. Use for tickets T4.1 to T4.9."
---
# /phase-3-ml-benchmark — Embargoed ML (tickets T4.0–T4.9, 23–30 h)

Prerequisites: `pip install -e ".[ml,api,ui,dev]"` and a completed `popintel ingest --full` (the 15-country sample cannot support a 5-fold country holdout).
Read: `docs/TRD.md` (§3, §5, §8), `docs/TDD.md` (§3.4–§3.5), `docs/TESTING_STRATEGY.md` (ML protocol), `configs/modeling.yaml`, `.agents/rules/ml-protocol.md`.

0. `data/adapters/world_bank.py` (T4.0): async httpx v2, aggregate exclusion via `/country` metadata (`region.id == "NA"` / `Aggregates`), backoff, `indicator_lineage` rows, Pandera contract; run a live probe, record coverage in `reports/data_quality.json`, then rebuild and re-commit `data/sample/` with WB included.
1. `features/builder.py` (T4.1): lags 1/5/10, rolling 5/10, derived indicators from `configs/sources.yaml`, country filters, VIF audit; assert `year <= 2023` and observed/estimated only; test that mutating `t+1` leaves row `t` unchanged.
2. `ml/splits.py` (T4.2): yield `(fit, calibration, eval)` from the config; assert the inner/outer embargo rules; separate country GroupKFold audit.
3. `ml/baselines.py` (T4.3): persistence + frozen-rate momentum (reuse Phase 2).
4. `ml/train.py` (T4.4): Ridge, RF, LightGBM, XGBoost; tune/select on `fold_1`+`fold_2` only (fixed defaults or <= 12-point grid), freeze and log the config, then evaluate `fold_3_holdout` exactly once (`model_selection_policy`); metrics incl. `rel_mae_vs_persistence`, paired country-block bootstrap, worst-error table; `reports/experiments.csv`; `model_registry` with SHA-256 (verify before load). Pass NumPy arrays (pandas 3).
5. Conformal + derived classes (T4.5): `SplitConformalRegressor` `.fit(fit rows)` → `.conformalize(calibration rows)`; coverage reported as empirical.
6. `ml/explain.py` (T4.6): grouped TreeSHAP on the best tree model; additivity check; non-causal wording.
7. `ml/clustering.py` + twin finder (T4.7); endpoints and screens ML Benchmarks, Twins, Global Overview (T4.8).
8. `reports/ml_benchmark.md` (T4.9): per-fold tables next to both baselines, top-10 worst errors, vintage caveat. Never tune to chase a score; report honest losses.

Exit gate: `make gate` green, leakage assertions pass, benchmark report reproducible.
