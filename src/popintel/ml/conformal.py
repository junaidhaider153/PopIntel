"""MAPIE v1 SplitConformalRegressor, derived growth classes, and single sealed holdout (T4.5).

Implements MODEL-03 and MODEL-04 per ``docs/TRD.md`` §3.3 and ``configs/modeling.yaml``:
- Uses ``SplitConformalRegressor(estimator, confidence_level=[0.8, 0.9], prefit=False)``
  → ``.fit(X_fit, y_fit)`` → ``.conformalize(X_cal, y_cal)`` → ``.predict_interval(X_eval)``.
- Stores signed calibration residuals ``r_i = y_cal - y_hat_cal`` on ``ConformalRegressionBundle``
  so derived empirical growth-class probabilities preserve residual skewness/bias and sum to 1.0.
- Always tags coverage as ``coverage_reported_as = "empirical_not_guaranteed"`` because temporal
  panels violate exchangeability.
- Runs the single sealed ``fold_3_holdout`` (2018 -> 2023) evaluation once, persisting both point
  metrics, conformal intervals, derived classification vs. baselines, SHA-256-verified bundles
  (headline + best tree for T4.6 SHAP), and DuckDB ``model_predictions`` rows.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.analytics.accounting import GrowthClass, classify_growth_rate
from popintel.config import ModelingConfig, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError
from popintel.features.builder import FeaturePanelResult
from popintel.ml.baselines import (
    DemographicMomentumBaseline,
    PersistenceBaseline,
    compute_regression_metrics,
)
from popintel.ml.registry import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_EXPERIMENTS_CSV,
    ModelRegistryRecord,
    append_experiment_log,
    get_git_commit_sha,
    has_prior_holdout_run,
    register_model_in_store,
    save_model_artifact,
)
from popintel.ml.splits import TemporalFoldSplit, get_sealed_holdout_split
from popintel.ml.train import (
    ML_MODEL_FAMILIES,
    FoldModelResult,
    FrozenModelSelection,
    SpatialAuditFoldResult,
    _compute_country_shock_sensitivity,
    _make_experiment_row,
    build_candidate_pipeline,
    extract_worst_errors,
    run_country_group_spatial_audit,
    select_fit_features,
)

FloatArray = npt.NDArray[np.float64]

GROWTH_CLASS_LABELS: tuple[GrowthClass, ...] = ("negative", "low", "moderate", "high")
DEFAULT_SEALED_HOLDOUT_REPORT_PATH = Path("reports/sealed_holdout_results.json")


@dataclass(frozen=True, slots=True)
class ConformalPredictionArrays:
    """Point predictions paired with nested 80% and 90% split-conformal intervals."""

    point: FloatArray
    pi80_lower: FloatArray
    pi80_upper: FloatArray
    pi90_lower: FloatArray
    pi90_upper: FloatArray


@dataclass(frozen=True)
class ConformalRegressionBundle:
    """Joblib-serializable MAPIE v1 conformal bundle with signed calibration residuals."""

    model_family: str
    hyperparams: dict[str, Any]
    selected_feature_names: tuple[str, ...]
    excluded_high_missing_features: tuple[str, ...]
    conformal_model: Any
    signed_calibration_residuals: FloatArray
    confidence_levels: tuple[float, float]
    fit_origin_end: int
    calibration_origin_range: tuple[int, int]
    target_name: str
    horizon_years: int
    random_seed: int

    def extract_matrix(self, df: pd.DataFrame) -> FloatArray:
        """Extract pure np.float64 matrix in exact trained feature order."""
        missing_cols = [c for c in self.selected_feature_names if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Input DataFrame missing required feature column(s) for {self.model_family}: "
                f"{missing_cols}"
            )
        return np.asarray(
            df[list(self.selected_feature_names)].to_numpy(dtype=np.float64, copy=True),
            dtype=np.float64,
        )

    def predict_intervals_df(self, df: pd.DataFrame) -> ConformalPredictionArrays:
        """Predict point estimates and strictly ordered 80% / 90% conformal intervals."""
        x_mat = self.extract_matrix(df)
        y_pred_raw, y_pis_raw = self.conformal_model.predict_interval(x_mat)

        point = np.asarray(y_pred_raw, dtype=np.float64).reshape(-1)
        y_pis = np.asarray(y_pis_raw, dtype=np.float64)
        if y_pis.ndim != 3 or y_pis.shape[1] != 2 or y_pis.shape[2] != 2:
            raise ValueError(
                f"Unexpected MAPIE predict_interval shape {y_pis.shape}; expected (n, 2, 2)."
            )

        idx_80 = self.confidence_levels.index(0.8)
        idx_90 = self.confidence_levels.index(0.9)
        return ConformalPredictionArrays(
            point=point,
            pi80_lower=np.asarray(y_pis[:, 0, idx_80], dtype=np.float64),
            pi80_upper=np.asarray(y_pis[:, 1, idx_80], dtype=np.float64),
            pi90_lower=np.asarray(y_pis[:, 0, idx_90], dtype=np.float64),
            pi90_upper=np.asarray(y_pis[:, 1, idx_90], dtype=np.float64),
        )


class ConformalIntervalMetrics(BaseModel):
    """Empirical coverage and mean interval width on an evaluation fold (MODEL-03)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    coverage_reported_as: str = "empirical_not_guaranteed"
    n_evaluated: int
    empirical_coverage_80: float
    mean_width_80_pp: float
    empirical_coverage_90: float
    mean_width_90_pp: float


class ClassificationMetrics(BaseModel):
    """Derived 4-class growth classification metrics (MODEL-04 / ADR-015)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    class_labels: tuple[str, ...] = GROWTH_CLASS_LABELS
    n_evaluated: int
    accuracy: float
    macro_f1: float
    multiclass_brier_score: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    confusion_matrix: tuple[tuple[int, ...], ...]


class DerivedClassificationComparison(BaseModel):
    """Derived regression-to-class performance alongside majority & persistence baselines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    derived_model: ClassificationMetrics
    majority_baseline: ClassificationMetrics
    persistence_class_baseline: ClassificationMetrics


class SealedHoldoutConformalReport(BaseModel):
    """Complete single-pass sealed fold_3_holdout report (point + conformal + derived classes)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    selection_id: str
    created_at_utc: str
    git_commit: str
    dataset_version: str
    fold_id: str
    eval_origin: int
    holdout_reuse: bool
    vintage_caveat: str
    headline_ml_model_family: str
    best_tree_model_family: str
    best_overall_on_holdout: str
    headline_model_version: str
    headline_artifact_path: str
    headline_artifact_sha256: str
    best_tree_model_version: str
    best_tree_artifact_path: str
    best_tree_artifact_sha256: str
    holdout_results: tuple[FoldModelResult, ...]
    conformal_by_model: dict[str, ConformalIntervalMetrics]
    derived_classification: DerivedClassificationComparison
    spatial_audit_folds: tuple[SpatialAuditFoldResult, ...]


def fit_conformal_arrays(
    estimator: Any,
    x_fit: FloatArray,
    y_fit: FloatArray,
    x_cal: FloatArray,
    y_cal: FloatArray,
    *,
    confidence_levels: tuple[float, float] = (0.8, 0.9),
) -> tuple[Any, FloatArray]:
    """Fit MAPIE v1 SplitConformalRegressor on (fit -> calibration) and return signed residuals."""
    try:
        from mapie.regression import SplitConformalRegressor
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (mapie) are required for conformal calibration.",
            details={"missing_dependency": "mapie"},
        ) from exc
    scr = SplitConformalRegressor(
        estimator=estimator,
        confidence_level=list(confidence_levels),
        prefit=False,
    )
    scr.fit(x_fit, y_fit)
    scr.conformalize(x_cal, y_cal)

    y_cal_hat = np.asarray(scr.predict(x_cal), dtype=np.float64).reshape(-1)
    signed_residuals = np.asarray(y_cal, dtype=np.float64).reshape(-1) - y_cal_hat
    return scr, signed_residuals


def fit_conformal_on_fold(
    panel: FeaturePanelResult,
    split: TemporalFoldSplit,
    *,
    model_family: str,
    hyperparams: dict[str, Any],
    target_col: str = "annualized_5y_growth_pct",
    modeling_cfg: ModelingConfig | None = None,
) -> ConformalRegressionBundle:
    """Fit and conformalize one candidate strictly on (split.fit_idx -> split.calibration_idx)."""
    cfg = modeling_cfg or load_modeling_config()
    fit_df = panel.df.iloc[split.fit_idx]
    cal_df = panel.df.iloc[split.calibration_idx]

    selected_feats, excluded_feats = select_fit_features(
        fit_df,
        panel.feature_columns,
        max_missing_rate=cfg.feature_governance.max_missing_rate_for_feature,
    )

    x_fit = np.asarray(
        fit_df[list(selected_feats)].to_numpy(dtype=np.float64, copy=True),
        dtype=np.float64,
    )
    y_fit = np.asarray(
        fit_df[target_col].to_numpy(dtype=np.float64, copy=True),
        dtype=np.float64,
    )
    x_cal = np.asarray(
        cal_df[list(selected_feats)].to_numpy(dtype=np.float64, copy=True),
        dtype=np.float64,
    )
    y_cal = np.asarray(
        cal_df[target_col].to_numpy(dtype=np.float64, copy=True),
        dtype=np.float64,
    )

    levels = tuple(float(lv) for lv in cfg.uncertainty.target_coverage_levels)
    if levels != (0.8, 0.9):
        raise ValueError(f"Expected target_coverage_levels=(0.8, 0.9), got {levels}")

    pipeline = build_candidate_pipeline(
        model_family,
        hyperparams,
        random_seed=cfg.random_seed,
    )
    conformal_model, signed_residuals = fit_conformal_arrays(
        pipeline,
        x_fit,
        y_fit,
        x_cal,
        y_cal,
        confidence_levels=(0.8, 0.9),
    )

    return ConformalRegressionBundle(
        model_family=model_family,
        hyperparams=dict(hyperparams),
        selected_feature_names=selected_feats,
        excluded_high_missing_features=excluded_feats,
        conformal_model=conformal_model,
        signed_calibration_residuals=signed_residuals,
        confidence_levels=(0.8, 0.9),
        fit_origin_end=split.fit_origin_end,
        calibration_origin_range=split.calibration_origin_range,
        target_name=target_col,
        horizon_years=split.horizon_years,
        random_seed=cfg.random_seed,
    )


def compute_conformal_metrics(
    *,
    y_true: npt.ArrayLike,
    pi80_lower: npt.ArrayLike,
    pi80_upper: npt.ArrayLike,
    pi90_lower: npt.ArrayLike,
    pi90_upper: npt.ArrayLike,
    modeling_cfg: ModelingConfig | None = None,
) -> ConformalIntervalMetrics:
    """Compute empirical 80%/90% coverage and mean widths with non-exchangeability disclosure."""
    cfg = modeling_cfg or load_modeling_config()
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    lo80 = np.asarray(pi80_lower, dtype=np.float64).reshape(-1)
    hi80 = np.asarray(pi80_upper, dtype=np.float64).reshape(-1)
    lo90 = np.asarray(pi90_lower, dtype=np.float64).reshape(-1)
    hi90 = np.asarray(pi90_upper, dtype=np.float64).reshape(-1)

    n = int(y_t.shape[0])
    if n == 0:
        raise ValueError("Cannot compute conformal metrics on an empty array.")
    for name, arr in (
        ("y_true", y_t),
        ("pi80_lower", lo80),
        ("pi80_upper", hi80),
        ("pi90_lower", lo90),
        ("pi90_upper", hi90),
    ):
        if arr.shape[0] != n or bool(np.any(~np.isfinite(arr))):
            raise ValueError(f"{name} has invalid length or non-finite values.")

    cov80 = float(np.mean((y_t >= lo80) & (y_t <= hi80)))
    cov90 = float(np.mean((y_t >= lo90) & (y_t <= hi90)))
    w80 = float(np.mean(hi80 - lo80))
    w90 = float(np.mean(hi90 - lo90))

    return ConformalIntervalMetrics(
        coverage_reported_as=cfg.uncertainty.coverage_reported_as,
        n_evaluated=n,
        empirical_coverage_80=round(cov80, 6),
        mean_width_80_pp=round(w80, 6),
        empirical_coverage_90=round(cov90, 6),
        mean_width_90_pp=round(w90, 6),
    )


def _classify_array(values: FloatArray, *, modeling_cfg: ModelingConfig) -> list[GrowthClass]:
    thresholds = modeling_cfg.targets.growth_class_thresholds
    return [classify_growth_rate(float(v), thresholds=thresholds) for v in values]


def predict_derived_class_probabilities(
    y_pred: npt.ArrayLike,
    signed_calibration_residuals: npt.ArrayLike,
    *,
    modeling_cfg: ModelingConfig | None = None,
) -> FloatArray:
    """Derive empirical 4-class probabilities from signed calibration residuals (r = y - y_hat).

    For each prediction ``y_hat``, evaluates ``y_hat + r_i`` across all signed calibration
    residuals so skewness and bias in calibration errors are preserved and rows sum to 1.0.
    """
    cfg = modeling_cfg or load_modeling_config()
    thr = cfg.targets.growth_class_thresholds
    preds = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    res = np.asarray(signed_calibration_residuals, dtype=np.float64).reshape(-1)
    if preds.size == 0 or res.size == 0:
        raise ValueError("y_pred and signed_calibration_residuals must be non-empty.")

    shifted = preds[:, None] + res[None, :]  # (n_eval, n_cal)
    p_neg = np.mean(shifted < thr.negative_lt, axis=1)
    p_low = np.mean((shifted >= thr.negative_lt) & (shifted < thr.low_lt), axis=1)
    p_mod = np.mean((shifted >= thr.low_lt) & (shifted < thr.moderate_lt), axis=1)
    p_high = np.mean(shifted >= thr.moderate_lt, axis=1)

    probs = np.column_stack([p_neg, p_low, p_mod, p_high]).astype(np.float64)
    return probs


def _score_classification(
    model_name: str,
    y_true_labels: list[GrowthClass],
    y_pred_labels: list[GrowthClass],
    probs: FloatArray,
) -> ClassificationMetrics:
    labels = list(GROWTH_CLASS_LABELS)
    n = len(y_true_labels)
    try:
        from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (scikit-learn) are required for classification metrics.",
            details={"missing_dependency": "scikit-learn"},
        ) from exc
    acc = float(
        sum(1 for a, b in zip(y_true_labels, y_pred_labels, strict=True) if a == b) / float(n)
    )
    macro_f1 = float(
        f1_score(y_true_labels, y_pred_labels, labels=labels, average="macro", zero_division=0)
    )
    prec, rec, _, _ = precision_recall_fscore_support(
        y_true_labels,
        y_pred_labels,
        labels=labels,
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=labels)

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    one_hot = np.zeros((n, len(labels)), dtype=np.float64)
    for row_i, lbl in enumerate(y_true_labels):
        one_hot[row_i, label_to_idx[lbl]] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return ClassificationMetrics(
        model_name=model_name,
        class_labels=GROWTH_CLASS_LABELS,
        n_evaluated=n,
        accuracy=round(acc, 6),
        macro_f1=round(macro_f1, 6),
        multiclass_brier_score=round(brier, 6),
        per_class_precision={lbl: round(float(prec[i]), 6) for i, lbl in enumerate(labels)},
        per_class_recall={lbl: round(float(rec[i]), 6) for i, lbl in enumerate(labels)},
        confusion_matrix=tuple(tuple(int(v) for v in row) for row in cm),
    )


def evaluate_derived_classification(
    *,
    model_name: str,
    y_fit_true: npt.ArrayLike,
    y_eval_true: npt.ArrayLike,
    y_eval_pred: npt.ArrayLike,
    y_eval_persistence: npt.ArrayLike,
    signed_calibration_residuals: npt.ArrayLike,
    modeling_cfg: ModelingConfig | None = None,
) -> DerivedClassificationComparison:
    """Evaluate derived growth classes vs majority_baseline and persistence_class_baseline."""
    cfg = modeling_cfg or load_modeling_config()
    y_fit_arr = np.asarray(y_fit_true, dtype=np.float64).reshape(-1)
    y_eval_arr = np.asarray(y_eval_true, dtype=np.float64).reshape(-1)
    y_pred_arr = np.asarray(y_eval_pred, dtype=np.float64).reshape(-1)
    y_pers_arr = np.asarray(y_eval_persistence, dtype=np.float64).reshape(-1)

    true_labels = _classify_array(y_eval_arr, modeling_cfg=cfg)
    pred_labels = _classify_array(y_pred_arr, modeling_cfg=cfg)
    pers_labels = _classify_array(y_pers_arr, modeling_cfg=cfg)

    derived_probs = predict_derived_class_probabilities(
        y_pred_arr,
        signed_calibration_residuals,
        modeling_cfg=cfg,
    )
    derived_metrics = _score_classification(model_name, true_labels, pred_labels, derived_probs)

    # Majority baseline fitted strictly on fit_idx labels
    fit_labels = _classify_array(y_fit_arr, modeling_cfg=cfg)
    counts = {lbl: fit_labels.count(lbl) for lbl in GROWTH_CLASS_LABELS}
    maj_label: GrowthClass = max(GROWTH_CLASS_LABELS, key=lambda lbl: counts[lbl])
    fit_priors = np.array(
        [counts[lbl] / float(len(fit_labels)) for lbl in GROWTH_CLASS_LABELS],
        dtype=np.float64,
    )
    maj_probs = np.tile(fit_priors, (len(true_labels), 1))
    maj_metrics = _score_classification(
        "majority_baseline",
        true_labels,
        [maj_label] * len(true_labels),
        maj_probs,
    )

    # Persistence class baseline (one-hot from past 5-year growth class)
    lbl_idx = {lbl: i for i, lbl in enumerate(GROWTH_CLASS_LABELS)}
    pers_probs = np.zeros((len(true_labels), len(GROWTH_CLASS_LABELS)), dtype=np.float64)
    for row_i, lbl in enumerate(pers_labels):
        pers_probs[row_i, lbl_idx[lbl]] = 1.0
    pers_metrics = _score_classification(
        "persistence_class_baseline",
        true_labels,
        pers_labels,
        pers_probs,
    )

    return DerivedClassificationComparison(
        derived_model=derived_metrics,
        majority_baseline=maj_metrics,
        persistence_class_baseline=pers_metrics,
    )


def _persist_model_predictions(
    store: PopIntelStore,
    *,
    model_version: str,
    target_name: str,
    horizon_years: int,
    eval_df: pd.DataFrame,
    preds: ConformalPredictionArrays,
    class_probs: FloatArray,
    modeling_cfg: ModelingConfig,
) -> int:
    """Persist conformal holdout predictions into DuckDB model_predictions idempotently."""
    created_ts = datetime.now(UTC).replace(tzinfo=None)
    store.execute("BEGIN TRANSACTION")
    try:
        store.execute(
            "DELETE FROM model_predictions WHERE model_version = ?",
            [model_version],
        )
        for idx in range(len(eval_df)):
            row = eval_df.iloc[idx]
            iso3 = str(row["iso3"])
            origin_year = int(row["year"])
            pt = float(preds.point[idx])
            cls_name = classify_growth_rate(
                pt,
                thresholds=modeling_cfg.targets.growth_class_thresholds,
            )
            probs_map = {
                lbl: round(float(class_probs[idx, c_i]), 6)
                for c_i, lbl in enumerate(GROWTH_CLASS_LABELS)
            }
            pred_id = f"{model_version}:{iso3}:{origin_year}"
            store.execute(
                """
                INSERT INTO model_predictions (
                    prediction_id, model_version, iso3, origin_year, target_name,
                    horizon_years, point_estimate, pi80_lower, pi80_upper,
                    pi90_lower, pi90_upper, predicted_class, class_probs_json,
                    shap_grouped_json, created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                [
                    pred_id,
                    model_version,
                    iso3,
                    origin_year,
                    target_name,
                    horizon_years,
                    pt,
                    float(preds.pi80_lower[idx]),
                    float(preds.pi80_upper[idx]),
                    float(preds.pi90_lower[idx]),
                    float(preds.pi90_upper[idx]),
                    cls_name,
                    json.dumps(probs_map, sort_keys=True),
                    created_ts,
                ],
            )
        store.execute("COMMIT")
    except Exception:
        store.execute("ROLLBACK")
        raise
    return len(eval_df)


def run_single_sealed_holdout_evaluation(
    panel: FeaturePanelResult,
    store: PopIntelStore,
    frozen_selection: FrozenModelSelection,
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    experiments_csv: Path | None = DEFAULT_EXPERIMENTS_CSV,
    output_report_path: Path | None = DEFAULT_SEALED_HOLDOUT_REPORT_PATH,
    register_in_store: bool = True,
    write_predictions_to_store: bool = True,
    modeling_cfg: ModelingConfig | None = None,
) -> SealedHoldoutConformalReport:
    """Execute the single sealed fold_3_holdout run (point + conformal + derived classes).

    Persists both the headline ML conformal bundle (active) and the best tree conformal bundle
    (for T4.6 Grouped TreeSHAP) with SHA-256 verification metadata.
    """
    cfg = modeling_cfg or load_modeling_config()
    horizon = cfg.temporal_protocol.forecast_horizon_years
    target_col = frozen_selection.target_name

    split = get_sealed_holdout_split(panel.df, target_col=target_col, modeling_cfg=cfg)
    fit_df = panel.df.iloc[split.fit_idx]
    eval_df = panel.df.iloc[split.eval_idx]

    y_fit_true = fit_df[target_col].to_numpy(dtype=np.float64)
    y_true = eval_df[target_col].to_numpy(dtype=np.float64)
    pop_origin = eval_df["pop_origin_jan1"].to_numpy(dtype=np.float64)
    pop_target = eval_df["pop_target_jan1"].to_numpy(dtype=np.float64)
    countries = eval_df["iso3"].astype(str).tolist()

    holdout_reuse = (
        has_prior_holdout_run(experiments_csv, fold_id=split.fold_id)
        if experiments_csv is not None
        else False
    )

    run_id = f"holdout_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    git_commit = get_git_commit_sha()
    ds_ver = frozen_selection.dataset_version

    persistence = PersistenceBaseline()
    momentum = DemographicMomentumBaseline(store, horizon_years=horizon, modeling_cfg=cfg)

    t_p0 = time.perf_counter()
    y_pers = persistence.predict(eval_df)
    p_sec = time.perf_counter() - t_p0

    t_m0 = time.perf_counter()
    y_mom = momentum.predict(eval_df)
    m_sec = time.perf_counter() - t_m0

    holdout_rows: list[FoldModelResult] = []
    for b_name, y_bpred, b_sec in (
        (persistence.model_name, y_pers, p_sec),
        (momentum.model_name, y_mom, m_sec),
    ):
        b_metrics = compute_regression_metrics(
            y_true=y_true,
            y_pred=y_bpred,
            y_persistence=y_pers,
            pop_origin=pop_origin,
            pop_target=pop_target,
            countries=countries,
            horizon_years=horizon,
            modeling_cfg=cfg,
        )
        sens = _compute_country_shock_sensitivity(
            eval_df,
            y_true=y_true,
            y_pred=y_bpred,
            y_pers=y_pers,
            pop_origin=pop_origin,
            pop_target=pop_target,
            horizon_years=horizon,
            fold_id=split.fold_id,
            modeling_cfg=cfg,
        )
        worst = extract_worst_errors(
            eval_df,
            y_true,
            y_bpred,
            horizon_years=horizon,
            known_shocks=cfg.evaluation.known_shocks,
            fold_id=split.fold_id,
            top_n=cfg.evaluation.worst_error_table_size,
        )
        holdout_rows.append(
            FoldModelResult(
                fold_id=split.fold_id,
                eval_origin=split.eval_origin,
                is_sealed_holdout=True,
                model_family=b_name,
                hyperparams={},
                selected_features_count=0,
                excluded_high_missing_count=0,
                runtime_seconds=round(b_sec, 4),
                metrics=b_metrics,
                sensitivity_excluding_country_shocks=sens,
                worst_errors=worst,
            )
        )
        if experiments_csv is not None:
            append_experiment_log(
                _make_experiment_row(
                    run_id=run_id,
                    git_commit=git_commit,
                    dataset_version=ds_ver,
                    phase_stage="sealed_holdout_conformal",
                    fold_id=split.fold_id,
                    is_sealed_holdout=True,
                    holdout_reuse=holdout_reuse,
                    model_family=b_name,
                    metrics=b_metrics,
                    runtime_seconds=b_sec,
                    hyperparams={},
                    notes=f"selection_id={frozen_selection.selection_id}",
                ),
                csv_path=experiments_csv,
            )

    conformal_bundles: dict[str, ConformalRegressionBundle] = {}
    conformal_preds: dict[str, ConformalPredictionArrays] = {}
    conformal_metrics_map: dict[str, ConformalIntervalMetrics] = {}

    for family in ML_MODEL_FAMILIES:
        hp = dict(frozen_selection.selected_hyperparams[family])
        t0 = time.perf_counter()
        bundle = fit_conformal_on_fold(
            panel,
            split,
            model_family=family,
            hyperparams=hp,
            target_col=target_col,
            modeling_cfg=cfg,
        )
        pred_arrs = bundle.predict_intervals_df(eval_df)
        elapsed = time.perf_counter() - t0

        conformal_bundles[family] = bundle
        conformal_preds[family] = pred_arrs
        conformal_metrics_map[family] = compute_conformal_metrics(
            y_true=y_true,
            pi80_lower=pred_arrs.pi80_lower,
            pi80_upper=pred_arrs.pi80_upper,
            pi90_lower=pred_arrs.pi90_lower,
            pi90_upper=pred_arrs.pi90_upper,
            modeling_cfg=cfg,
        )

        metrics = compute_regression_metrics(
            y_true=y_true,
            y_pred=pred_arrs.point,
            y_persistence=y_pers,
            pop_origin=pop_origin,
            pop_target=pop_target,
            countries=countries,
            horizon_years=horizon,
            modeling_cfg=cfg,
        )
        sens = _compute_country_shock_sensitivity(
            eval_df,
            y_true=y_true,
            y_pred=pred_arrs.point,
            y_pers=y_pers,
            pop_origin=pop_origin,
            pop_target=pop_target,
            horizon_years=horizon,
            fold_id=split.fold_id,
            modeling_cfg=cfg,
        )
        worst = extract_worst_errors(
            eval_df,
            y_true,
            pred_arrs.point,
            horizon_years=horizon,
            known_shocks=cfg.evaluation.known_shocks,
            fold_id=split.fold_id,
            top_n=cfg.evaluation.worst_error_table_size,
        )
        holdout_rows.append(
            FoldModelResult(
                fold_id=split.fold_id,
                eval_origin=split.eval_origin,
                is_sealed_holdout=True,
                model_family=family,
                hyperparams=hp,
                selected_features_count=len(bundle.selected_feature_names),
                excluded_high_missing_count=len(bundle.excluded_high_missing_features),
                runtime_seconds=round(elapsed, 4),
                metrics=metrics,
                sensitivity_excluding_country_shocks=sens,
                worst_errors=worst,
            )
        )

    headline_family = frozen_selection.headline_ml_model_family
    best_tree_family = frozen_selection.best_tree_model_family

    headline_bundle = conformal_bundles[headline_family]
    headline_preds = conformal_preds[headline_family]
    headline_row = next(r for r in holdout_rows if r.model_family == headline_family)

    tree_bundle = conformal_bundles[best_tree_family]
    tree_row = next(r for r in holdout_rows if r.model_family == best_tree_family)

    derived_cls = evaluate_derived_classification(
        model_name=headline_family,
        y_fit_true=y_fit_true,
        y_eval_true=y_true,
        y_eval_pred=headline_preds.point,
        y_eval_persistence=y_pers,
        signed_calibration_residuals=headline_bundle.signed_calibration_residuals,
        modeling_cfg=cfg,
    )
    headline_probs = predict_derived_class_probabilities(
        headline_preds.point,
        headline_bundle.signed_calibration_residuals,
        modeling_cfg=cfg,
    )

    headline_version = f"{headline_family}_conformal_{run_id}"
    headline_artifact = artifacts_dir / f"{headline_version}.joblib"
    headline_sha = save_model_artifact(headline_bundle, headline_artifact)

    if best_tree_family == headline_family:
        tree_version = headline_version
        tree_artifact = headline_artifact
        tree_sha = headline_sha
    else:
        tree_version = f"{best_tree_family}_conformal_{run_id}"
        tree_artifact = artifacts_dir / f"{tree_version}.joblib"
        tree_sha = save_model_artifact(tree_bundle, tree_artifact)

    if experiments_csv is not None:
        for row in holdout_rows:
            if row.model_family in ML_MODEL_FAMILIES:
                cm = conformal_metrics_map[row.model_family]
                sha = (
                    headline_sha
                    if row.model_family == headline_family
                    else tree_sha
                    if row.model_family == best_tree_family
                    else ""
                )
                append_experiment_log(
                    _make_experiment_row(
                        run_id=run_id,
                        git_commit=git_commit,
                        dataset_version=ds_ver,
                        phase_stage="sealed_holdout_conformal",
                        fold_id=split.fold_id,
                        is_sealed_holdout=True,
                        holdout_reuse=holdout_reuse,
                        model_family=row.model_family,
                        metrics=row.metrics,
                        runtime_seconds=row.runtime_seconds,
                        hyperparams=row.hyperparams,
                        artifact_sha256=sha,
                        notes=(
                            f"selection_id={frozen_selection.selection_id}; "
                            f"cov80={cm.empirical_coverage_80:.3f}; "
                            f"cov90={cm.empirical_coverage_90:.3f}"
                        ),
                    ),
                    csv_path=experiments_csv,
                )

    if register_in_store:
        now_iso = datetime.now(UTC).isoformat()
        if best_tree_family != headline_family:
            tree_schema = {
                "selected_feature_names": list(tree_bundle.selected_feature_names),
                "excluded_high_missing_features": list(tree_bundle.excluded_high_missing_features),
                "target_name": target_col,
                "role": "best_tree_for_shap",
            }
            tree_metrics_payload = {
                "regression": tree_row.metrics.model_dump(),
                "conformal": conformal_metrics_map[best_tree_family].model_dump(),
            }
            register_model_in_store(
                store,
                ModelRegistryRecord(
                    model_version=tree_version,
                    model_family=best_tree_family,
                    task_type="regression",
                    target_name=target_col,
                    horizon_years=horizon,
                    feature_schema_json=json.dumps(tree_schema),
                    hyperparams_json=json.dumps(tree_bundle.hyperparams, sort_keys=True),
                    metrics_json=json.dumps(tree_metrics_payload),
                    dataset_version=ds_ver,
                    trained_cutoff_year=panel.hard_cutoff_year,
                    artifact_sha256=tree_sha,
                    artifact_path=tree_artifact.as_posix(),
                    created_at_utc=now_iso,
                    is_active=False,
                ),
                set_active=False,
            )

        headline_schema = {
            "selected_feature_names": list(headline_bundle.selected_feature_names),
            "excluded_high_missing_features": list(headline_bundle.excluded_high_missing_features),
            "target_name": target_col,
            "role": "headline_conformal_regressor",
        }
        headline_metrics_payload = {
            "regression": headline_row.metrics.model_dump(),
            "conformal": conformal_metrics_map[headline_family].model_dump(),
            "derived_classification": derived_cls.model_dump(),
        }
        register_model_in_store(
            store,
            ModelRegistryRecord(
                model_version=headline_version,
                model_family=headline_family,
                task_type="regression",
                target_name=target_col,
                horizon_years=horizon,
                feature_schema_json=json.dumps(headline_schema),
                hyperparams_json=json.dumps(headline_bundle.hyperparams, sort_keys=True),
                metrics_json=json.dumps(headline_metrics_payload),
                dataset_version=ds_ver,
                trained_cutoff_year=panel.hard_cutoff_year,
                artifact_sha256=headline_sha,
                artifact_path=headline_artifact.as_posix(),
                created_at_utc=now_iso,
                is_active=True,
            ),
            set_active=True,
        )

        if write_predictions_to_store:
            _persist_model_predictions(
                store,
                model_version=headline_version,
                target_name=target_col,
                horizon_years=horizon,
                eval_df=eval_df,
                preds=headline_preds,
                class_probs=headline_probs,
                modeling_cfg=cfg,
            )

    spatial_audit = run_country_group_spatial_audit(
        panel,
        frozen_selection,
        model_family=headline_family,
        modeling_cfg=cfg,
    )
    best_on_holdout = min(holdout_rows, key=lambda r: r.metrics.mae_pp).model_family

    report = SealedHoldoutConformalReport(
        run_id=run_id,
        selection_id=frozen_selection.selection_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        git_commit=git_commit,
        dataset_version=ds_ver,
        fold_id=split.fold_id,
        eval_origin=split.eval_origin,
        holdout_reuse=holdout_reuse,
        vintage_caveat=cfg.evaluation.vintage_caveat,
        headline_ml_model_family=headline_family,
        best_tree_model_family=best_tree_family,
        best_overall_on_holdout=best_on_holdout,
        headline_model_version=headline_version,
        headline_artifact_path=headline_artifact.as_posix(),
        headline_artifact_sha256=headline_sha,
        best_tree_model_version=tree_version,
        best_tree_artifact_path=tree_artifact.as_posix(),
        best_tree_artifact_sha256=tree_sha,
        holdout_results=tuple(holdout_rows),
        conformal_by_model=conformal_metrics_map,
        derived_classification=derived_cls,
        spatial_audit_folds=spatial_audit,
    )

    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_report_path.with_suffix(".json.tmp")
        tmp.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, output_report_path)

    return report
