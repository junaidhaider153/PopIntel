"""Unit tests for MAPIE v1 conformal intervals and derived growth classes (T4.5 / MODEL-03/04)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from tests.unit.test_train_and_registry import _seed_five_country_store

from popintel.db.store import PopIntelStore
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.conformal import (
    GROWTH_CLASS_LABELS,
    ConformalRegressionBundle,
    compute_conformal_metrics,
    evaluate_derived_classification,
    fit_conformal_arrays,
    predict_derived_class_probabilities,
    run_single_sealed_holdout_evaluation,
)
from popintel.ml.registry import get_active_model_record, load_verified_model_artifact
from popintel.ml.train import tune_and_select_models


def test_split_conformal_synthetic_iid_coverage_in_target_band() -> None:
    """Acceptance criterion: synthetic i.i.d. 90% empirical coverage lies in [0.84, 0.96]."""
    rng = np.random.default_rng(42)
    beta = np.array([1.2, -0.7, 0.4, 0.15], dtype=np.float64)

    x_fit = rng.normal(size=(600, 4))
    y_fit = x_fit @ beta + rng.normal(scale=0.5, size=600)

    x_cal = rng.normal(size=(400, 4))
    y_cal = x_cal @ beta + rng.normal(scale=0.5, size=400)

    x_eval = rng.normal(size=(1000, 4))
    y_eval = x_eval @ beta + rng.normal(scale=0.5, size=1000)

    conformal_model, signed_residuals = fit_conformal_arrays(
        Ridge(alpha=1.0),
        x_fit,
        y_fit,
        x_cal,
        y_cal,
        confidence_levels=(0.8, 0.9),
    )
    assert signed_residuals.shape == (400,)

    y_pred, y_pis = conformal_model.predict_interval(x_eval)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    pi80_lo = np.asarray(y_pis[:, 0, 0], dtype=np.float64)
    pi80_hi = np.asarray(y_pis[:, 1, 0], dtype=np.float64)
    pi90_lo = np.asarray(y_pis[:, 0, 1], dtype=np.float64)
    pi90_hi = np.asarray(y_pis[:, 1, 1], dtype=np.float64)

    # Strict nesting: pi90_lo <= pi80_lo <= point <= pi80_hi <= pi90_hi
    assert bool(np.all(pi90_lo <= pi80_lo + 1e-12))
    assert bool(np.all(pi80_lo <= y_pred_arr + 1e-12))
    assert bool(np.all(y_pred_arr <= pi80_hi + 1e-12))
    assert bool(np.all(pi80_hi <= pi90_hi + 1e-12))

    metrics = compute_conformal_metrics(
        y_true=y_eval,
        pi80_lower=pi80_lo,
        pi80_upper=pi80_hi,
        pi90_lower=pi90_lo,
        pi90_upper=pi90_hi,
    )
    assert metrics.coverage_reported_as == "empirical_not_guaranteed"
    assert metrics.n_evaluated == 1000
    assert 0.84 <= metrics.empirical_coverage_90 <= 0.96
    assert 0.74 <= metrics.empirical_coverage_80 <= 0.86
    assert metrics.mean_width_90_pp >= metrics.mean_width_80_pp > 0.0


def test_signed_residuals_preserve_skewness_and_sum_to_one() -> None:
    # Positively skewed signed residuals (y_cal - y_hat_cal): 80% (+0.5), 20% (-0.2)
    signed_residuals = np.array([0.5] * 8 + [-0.2] * 2, dtype=np.float64)
    # Point estimate right at 0.85 -> 0.85 + 0.5 = 1.35 ('moderate'), 0.85 - 0.2 = 0.65 ('low')
    probs = predict_derived_class_probabilities(
        np.array([0.85, -1.5, 3.0], dtype=np.float64),
        signed_residuals,
    )
    assert probs.shape == (3, len(GROWTH_CLASS_LABELS))
    assert bool(np.all(probs >= 0.0))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)

    idx_low = GROWTH_CLASS_LABELS.index("low")
    idx_mod = GROWTH_CLASS_LABELS.index("moderate")
    # Skewness preserved: 80% moderate, 20% low (NOT symmetric 50/50)
    assert probs[0, idx_mod] == pytest.approx(0.80, abs=1e-12)
    assert probs[0, idx_low] == pytest.approx(0.20, abs=1e-12)


def test_evaluate_derived_classification_vs_baselines() -> None:
    y_fit = np.array([0.5, 0.4, 0.3, 0.2, 1.5, -0.5], dtype=np.float64)  # majority = 'low'
    y_true = np.array([-0.4, 0.5, 1.4, 2.5, -0.2, 0.8, 1.6, 2.3], dtype=np.float64)
    y_pred = np.array([-0.3, 0.6, 1.5, 2.4, -0.1, 0.7, 1.7, 2.2], dtype=np.float64)
    y_pers = np.array([0.2, 0.5, 0.9, 1.8, 0.1, 0.4, 1.2, 1.9], dtype=np.float64)
    signed_res = np.array([-0.15, -0.05, 0.0, 0.05, 0.15], dtype=np.float64)

    summary = evaluate_derived_classification(
        model_name="ridge_regression",
        y_fit_true=y_fit,
        y_eval_true=y_true,
        y_eval_pred=y_pred,
        y_eval_persistence=y_pers,
        signed_calibration_residuals=signed_res,
    )
    assert summary.derived_model.model_name == "ridge_regression"
    assert summary.majority_baseline.model_name == "majority_baseline"
    assert summary.persistence_class_baseline.model_name == "persistence_class_baseline"
    assert summary.derived_model.macro_f1 == pytest.approx(1.0, abs=1e-9)
    assert summary.derived_model.macro_f1 > summary.majority_baseline.macro_f1
    assert 0.0 <= summary.derived_model.multiclass_brier_score <= 2.0
    assert len(summary.derived_model.confusion_matrix) == 4
    assert all(len(row) == 4 for row in summary.derived_model.confusion_matrix)


def test_conformal_fold_and_single_sealed_holdout_on_synthetic_db(tmp_path: Path) -> None:
    db_path = tmp_path / "conf_synth.duckdb"
    selection_path = tmp_path / "frozen_selection.json"
    holdout_json = tmp_path / "sealed_holdout_results.json"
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

        report = run_single_sealed_holdout_evaluation(
            panel,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=exp_csv,
            output_report_path=holdout_json,
            register_in_store=True,
            write_predictions_to_store=True,
        )

        assert report.fold_id == "fold_3_holdout"
        assert report.holdout_reuse is False
        assert len(report.holdout_results) == 6
        assert len(report.conformal_by_model) == 4
        assert holdout_json.is_file()

        # Verify strict JSON output (zero bare NaN/Infinity)
        def _reject_const(tok: str) -> Any:
            raise AssertionError(f"Non-standard JSON constant: {tok!r}")

        parsed_report = json.loads(
            holdout_json.read_text(encoding="utf-8"), parse_constant=_reject_const
        )
        assert parsed_report["holdout_reuse"] is False

        # Verify headline conformal bundle and best tree bundle reload via SHA-256
        headline_bundle = load_verified_model_artifact(
            Path(report.headline_artifact_path),
            report.headline_artifact_sha256,
        )
        assert isinstance(headline_bundle, ConformalRegressionBundle)
        assert headline_bundle.signed_calibration_residuals.ndim == 1
        assert len(headline_bundle.signed_calibration_residuals) > 0

        tree_bundle = load_verified_model_artifact(
            Path(report.best_tree_artifact_path),
            report.best_tree_artifact_sha256,
        )
        assert isinstance(tree_bundle, ConformalRegressionBundle)

        # Verify model_registry & model_predictions persisted cleanly
        active = get_active_model_record(store)
        assert active is not None
        assert active.model_version == report.headline_model_version

        pred_rows = store.execute(
            "SELECT iso3, origin_year, point_estimate, pi80_lower, pi80_upper, "
            "pi90_lower, pi90_upper, predicted_class, class_probs_json "
            "FROM model_predictions WHERE model_version = ?",
            [report.headline_model_version],
        ).fetchall()
        assert len(pred_rows) == 5
        for row in pred_rows:
            pt, lo80, hi80, lo90, hi90, cls_name, probs_json = (
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
                float(row[6]),
                str(row[7]),
                str(row[8]),
            )
            assert lo90 <= lo80 + 1e-12
            assert lo80 <= pt + 1e-12
            assert pt <= hi80 + 1e-12
            assert hi80 <= hi90 + 1e-12
            assert cls_name in GROWTH_CLASS_LABELS
            probs_dict = json.loads(probs_json)
            assert sum(probs_dict.values()) == pytest.approx(1.0, abs=1e-9)

        # Re-running against same experiments.csv flags holdout_reuse=True honestly
        report2 = run_single_sealed_holdout_evaluation(
            panel,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=exp_csv,
            output_report_path=None,
            register_in_store=False,
            write_predictions_to_store=False,
        )
        assert report2.holdout_reuse is True
