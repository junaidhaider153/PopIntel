"""Unit tests for collinearity-aware Grouped TreeSHAP & Ridge attributions (T4.6 / XAI-01)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tests.unit.test_train_and_registry import _seed_five_country_store

from popintel.config import load_agent_config, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.conformal import fit_conformal_on_fold, run_single_sealed_holdout_evaluation
from popintel.ml.explain import (
    NON_CAUSAL_DISCLAIMER,
    compute_grouped_ridge_attributions,
    compute_grouped_tree_shap,
    map_feature_to_domain_group,
    populate_holdout_explanations,
)
from popintel.ml.splits import get_sealed_holdout_split
from popintel.ml.train import tune_and_select_models


def test_parent_group_inheritance_for_lags_rollings_and_missing_indicators() -> None:
    shap_groups = load_modeling_config().feature_governance.shap_domain_groups

    # Base features, lags, rolling means, and missing indicators inherit parent group
    assert map_feature_to_domain_group("tfr", shap_groups) == "fertility"
    assert map_feature_to_domain_group("tfr_lag_5y", shap_groups) == "fertility"
    assert map_feature_to_domain_group("crude_birth_rate_roll_mean_10y", shap_groups) == "fertility"
    assert map_feature_to_domain_group("missingindicator_tfr_lag_5y", shap_groups) == "fertility"
    assert map_feature_to_domain_group("nrr", shap_groups) == "fertility"

    assert map_feature_to_domain_group("life_expectancy_both_lag_1y", shap_groups) == (
        "mortality_health"
    )
    assert map_feature_to_domain_group("under5_mortality_per_1000_lag_10y", shap_groups) == (
        "mortality_health"
    )
    assert map_feature_to_domain_group(
        "missingindicator_under5_mortality_per_1000", shap_groups
    ) == ("mortality_health")

    assert map_feature_to_domain_group("dependency_ratio_total_lag_5y", shap_groups) == (
        "age_structure"
    )
    assert map_feature_to_domain_group("dependency_ratio_old_age", shap_groups) == "age_structure"

    assert map_feature_to_domain_group("net_migration_rate_per_1000_roll_mean_5y", shap_groups) == (
        "migration"
    )
    assert map_feature_to_domain_group("urban_population_pct_lag_10y", shap_groups) == (
        "socioeconomic"
    )
    assert map_feature_to_domain_group("gdp_growth_annual_pct_roll_mean_5y", shap_groups) == (
        "socioeconomic"
    )

    # Cross-domain growth/scale series map strictly to other_dynamics
    assert map_feature_to_domain_group("past_5y_growth_pct", shap_groups) == "other_dynamics"
    assert map_feature_to_domain_group("past_5y_growth_pct_lag_5y", shap_groups) == "other_dynamics"
    assert map_feature_to_domain_group("annual_growth_1y_pct_roll_mean_5y", shap_groups) == (
        "other_dynamics"
    )
    assert map_feature_to_domain_group("log_population_jan1", shap_groups) == "other_dynamics"


def test_grouped_tree_shap_and_ridge_additivity_and_non_causal_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "xai_synth.duckdb"
    with PopIntelStore(db_path) as store:
        _seed_five_country_store(store)
        panel = build_ml_feature_panel(store, first_origin_year=1990)

    # Inject a few NaNs into fit rows so SimpleImputer(add_indicator=True) creates indicator columns
    panel_df_with_nans = panel.df.copy()
    panel_df_with_nans.loc[panel_df_with_nans.index[:3], "urban_population_pct"] = np.nan
    panel_with_nans = panel.__class__(
        df=panel_df_with_nans,
        id_columns=panel.id_columns,
        feature_columns=panel.feature_columns,
        target_columns=panel.target_columns,
        excluded_lineage_indicators=panel.excluded_lineage_indicators,
        hard_cutoff_year=panel.hard_cutoff_year,
        horizon_years=panel.horizon_years,
        min_population_persons=panel.min_population_persons,
    )

    split = get_sealed_holdout_split(panel_with_nans.df, target_col="annualized_5y_growth_pct")
    eval_df = panel_with_nans.df.iloc[split.eval_idx]

    # 1. XGBoost Grouped TreeSHAP additivity <= 1e-4
    xgb_bundle = fit_conformal_on_fold(
        panel_with_nans,
        split,
        model_family="xgboost_regressor",
        hyperparams={"n_estimators": 25, "learning_rate": 0.05, "max_depth": 3},
    )
    xgb_exp = compute_grouped_tree_shap(xgb_bundle, eval_df)
    assert xgb_exp.max_additivity_error <= 1e-4
    assert len(xgb_exp.rows) == len(eval_df)
    assert "socioeconomic" in xgb_exp.group_to_features
    # Verify missing indicator inherited socioeconomic group
    assert any(
        f.startswith("missingindicator_urban_population_pct")
        for f in xgb_exp.group_to_features["socioeconomic"]
    )
    for row in xgb_exp.rows:
        reconstructed = row.base_value + sum(row.grouped_attributions.values())
        assert abs(reconstructed - row.predicted_value) <= 1e-4
        assert row.raw_feature_values

    # 2. Ridge grouped linear attribution additivity <= 1e-9
    ridge_bundle = fit_conformal_on_fold(
        panel_with_nans,
        split,
        model_family="ridge_regression",
        hyperparams={"alpha": 10.0},
    )
    ridge_exp = compute_grouped_ridge_attributions(ridge_bundle, eval_df)
    assert ridge_exp.max_additivity_error <= 1e-9
    for row in ridge_exp.rows:
        reconstructed = row.base_value + sum(row.grouped_attributions.values())
        assert abs(reconstructed - row.predicted_value) <= 1e-9

    # 3. Zero forbidden causal phrases from configs/agent.yaml
    banned = load_agent_config().claim_auditor.forbid_causal_phrases_without_design
    lower_disc = NON_CAUSAL_DISCLAIMER.lower()
    for phrase in banned:
        assert phrase.lower() not in lower_disc


def test_populate_holdout_explanations_persists_separated_json_and_summary(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "xai_holdout.duckdb"
    selection_path = tmp_path / "frozen.json"
    holdout_json = tmp_path / "holdout.json"
    shap_json = tmp_path / "shap_summary.json"
    exp_csv = tmp_path / "experiments.csv"
    artifacts_dir = tmp_path / "artifacts"

    tiny_grids: dict[str, tuple[dict[str, Any], ...]] = {
        "ridge_regression": ({"alpha": 1.0},),
        "random_forest_regressor": ({"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 2},),
        "lightgbm_regressor": (
            {"n_estimators": 20, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5},
        ),
        "xgboost_regressor": ({"n_estimators": 20, "learning_rate": 0.05, "max_depth": 3},),
    }

    with PopIntelStore(db_path) as store:
        _seed_five_country_store(store)
        panel = build_ml_feature_panel(store, first_origin_year=1990)

        selection = tune_and_select_models(
            panel,
            store,
            param_grids=tiny_grids,
            output_selection_path=selection_path,
            experiments_csv=exp_csv,
        )
        holdout_report = run_single_sealed_holdout_evaluation(
            panel,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=exp_csv,
            output_report_path=holdout_json,
            register_in_store=True,
            write_predictions_to_store=True,
        )

        summary = populate_holdout_explanations(
            store,
            panel,
            holdout_report,
            output_path=shap_json,
            update_predictions_table=True,
        )

        assert shap_json.is_file()
        assert summary.best_tree_shap.max_additivity_error <= 1e-4
        assert summary.headline_explanation.max_additivity_error <= 1e-4
        assert summary.rows_updated_in_store == 5

        def _reject(tok: str) -> Any:
            raise AssertionError(f"Non-standard JSON constant: {tok!r}")

        parsed = json.loads(shap_json.read_text(encoding="utf-8"), parse_constant=_reject)
        assert "group_to_features" in parsed["best_tree_shap"]

        # Verify model_predictions.shap_grouped_json separates headline & tree SHAP cleanly
        rows = store.execute(
            "SELECT iso3, point_estimate, shap_grouped_json "
            "FROM model_predictions WHERE model_version = ?",
            [holdout_report.headline_model_version],
        ).fetchall()
        assert len(rows) == 5
        for _, pt_est, raw_json in rows:
            assert raw_json is not None
            payload = json.loads(str(raw_json))
            hl = payload["headline_model"]
            tr = payload["best_tree_shap"]
            # Headline base + sum(groups) MUST match model_predictions.point_estimate!
            hl_sum = float(hl["base_value"]) + sum(
                float(v) for v in hl["grouped_attributions"].values()
            )
            assert abs(hl_sum - float(pt_est)) <= 1e-4
            tr_sum = float(tr["base_value"]) + sum(float(v) for v in tr["grouped_shap"].values())
            assert abs(tr_sum - float(tr["predicted_value"])) <= 1e-4
            assert payload["non_causal_disclaimer"] == NON_CAUSAL_DISCLAIMER
