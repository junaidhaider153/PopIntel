"""Leakage-safe ML trainer, tuning-fold selector, and sealed holdout evaluator (T4.4 / MODEL-02).

Follows ADR-017 and ``configs/modeling.yaml`` strictly:
- Inside each fold, missingness screening (``missing_rate <= 0.40``), median imputation + missing
  indicators, and scaling fit ONLY on ``fit_idx`` rows (never ``calibration_idx`` or ``eval_idx``).
- Pure ``np.float64`` NumPy arrays are passed to Ridge, RandomForest, LightGBM, and XGBoost with
  fixed ``random_state = 42``.
- ``tune_and_select_models()`` operates strictly on ``tuning_folds`` (``fold_1``, ``fold_2``)
  and freezes ``reports/frozen_model_selection.json`` BEFORE ``fold_3_holdout`` is ever touched.
- ``evaluate_sealed_holdout()`` evaluates ``fold_3_holdout`` once (tracking ``holdout_reuse``),
  saves SHA-256-verified ``FittedModelBundle`` artifacts (with exact ``selected_feature_names``),
  and logs every run to ``reports/experiments.csv`` and ``model_registry``.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import KnownShockSpec, ModelingConfig, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.exceptions import InsufficientDataError, NotReadyError

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline
from popintel.features.builder import FeaturePanelResult
from popintel.ml.baselines import (
    DemographicMomentumBaseline,
    PersistenceBaseline,
    RegressionMetrics,
    compute_regression_metrics,
)
from popintel.ml.registry import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_EXPERIMENTS_CSV,
    ExperimentLogRow,
    ModelRegistryRecord,
    append_experiment_log,
    get_git_commit_sha,
    has_prior_holdout_run,
    register_model_in_store,
    save_model_artifact,
)
from popintel.ml.splits import (
    TemporalFoldSplit,
    get_sealed_holdout_split,
    iter_country_group_splits,
    iter_rolling_origin_splits,
)

FloatArray = npt.NDArray[np.float64]

DEFAULT_FROZEN_SELECTION_PATH = Path("reports/frozen_model_selection.json")
ML_MODEL_FAMILIES: tuple[str, ...] = (
    "ridge_regression",
    "random_forest_regressor",
    "lightgbm_regressor",
    "xgboost_regressor",
)
TREE_MODEL_FAMILIES: tuple[str, ...] = (
    "random_forest_regressor",
    "lightgbm_regressor",
    "xgboost_regressor",
)

DEFAULT_PARAM_GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "ridge_regression": (
        {"alpha": 0.1},
        {"alpha": 1.0},
        {"alpha": 10.0},
        {"alpha": 100.0},
        {"alpha": 500.0},
    ),
    "random_forest_regressor": (
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 2},
        {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 5},
    ),
    "lightgbm_regressor": (
        {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20},
        {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20},
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20},
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20},
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20},
        {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 23, "min_child_samples": 15},
    ),
    "xgboost_regressor": (
        {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 200,
            "learning_rate": 0.04,
            "max_depth": 4,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
        },
    ),
}


@dataclass(frozen=True)
class FittedModelBundle:
    """Joblib-serializable fitted model bundle with guaranteed 1:1 column metadata."""

    model_family: str
    hyperparams: dict[str, Any]
    selected_feature_names: tuple[str, ...]
    excluded_high_missing_features: tuple[str, ...]
    pipeline: Pipeline
    fit_origin_end: int
    target_name: str
    horizon_years: int
    random_seed: int

    def extract_matrix(self, df: pd.DataFrame) -> FloatArray:
        """Extract pure np.float64 NumPy matrix in exact trained column order."""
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

    def predict_df(self, df: pd.DataFrame) -> FloatArray:
        """Predict on df using pure np.float64 arrays in trained column order."""
        x_mat = self.extract_matrix(df)
        return np.asarray(self.pipeline.predict(x_mat), dtype=np.float64)


class WorstErrorEntry(BaseModel):
    """Single row of the top-N worst country-year errors table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    country_name: str
    origin_year: int
    target_year: int
    y_true_pp: float
    y_pred_pp: float
    abs_error_pp: float
    signed_error_pp: float
    known_shock_flags: tuple[str, ...] = ()


class FoldModelResult(BaseModel):
    """Evaluation outcome for one candidate/baseline on one embargoed temporal fold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fold_id: str
    eval_origin: int
    is_sealed_holdout: bool
    model_family: str
    hyperparams: dict[str, Any]
    selected_features_count: int
    excluded_high_missing_count: int
    runtime_seconds: float
    metrics: RegressionMetrics
    sensitivity_excluding_country_shocks: RegressionMetrics | None = None
    worst_errors: tuple[WorstErrorEntry, ...] = ()


class FrozenModelSelection(BaseModel):
    """Frozen tuning-fold selection written BEFORE touching fold_3_holdout (ADR-017)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selection_id: str
    created_at_utc: str
    git_commit: str
    dataset_version: str
    target_name: str
    horizon_years: int
    tuning_folds: tuple[str, ...]
    sealed_holdout_fold: str
    selection_metric: str
    selected_hyperparams: dict[str, dict[str, Any]]
    mean_tuning_mae_by_candidate: dict[str, float]
    best_overall_candidate: str
    headline_ml_model_family: str
    best_tree_model_family: str
    tuning_fold_results: tuple[FoldModelResult, ...]


class SealedHoldoutReport(BaseModel):
    """Single-pass sealed holdout evaluation report (fold_3_holdout)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    selection_id: str
    created_at_utc: str
    git_commit: str
    dataset_version: str
    fold_id: str
    eval_origin: int
    holdout_reuse: bool
    headline_ml_model_family: str
    best_tree_model_family: str
    best_overall_on_holdout: str
    artifact_path: str
    artifact_sha256: str
    model_version: str
    holdout_results: tuple[FoldModelResult, ...]


class SpatialAuditFoldResult(BaseModel):
    """Non-temporal unseen-country GroupKFold audit metric (reported separately)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fold_index: int
    model_family: str
    n_train_rows: int
    n_eval_rows: int
    n_eval_countries: int
    metrics: RegressionMetrics


def select_fit_features(
    fit_df: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    max_missing_rate: float = 0.40,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Screen features strictly on fit_idx rows (never touching calibration or eval rows)."""
    n_fit = len(fit_df)
    if n_fit == 0:
        raise InsufficientDataError("Cannot screen features on an empty fit fold.")

    selected: list[str] = []
    excluded: list[str] = []
    for col in feature_columns:
        arr = fit_df[col].to_numpy(dtype=np.float64, copy=False)
        miss_rate = float(np.mean(~np.isfinite(arr)))
        if miss_rate > max_missing_rate or miss_rate >= 1.0:
            excluded.append(col)
        else:
            selected.append(col)

    if not selected:
        raise InsufficientDataError(
            f"All {len(feature_columns)} features exceeded fit-fold max_missing_rate="
            f"{max_missing_rate:.2f}."
        )
    return tuple(selected), tuple(excluded)


def build_candidate_pipeline(
    model_family: str,
    hyperparams: dict[str, Any],
    *,
    random_seed: int = 42,
) -> Pipeline:
    """Build an inside-fold sklearn Pipeline taking pure np.float64 arrays."""
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (scikit-learn) are required for ML training.",
            details={"missing_dependency": "scikit-learn"},
        ) from exc
    imputer = SimpleImputer(strategy="median", add_indicator=True)

    if model_family == "ridge_regression":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        estimator: Any = Ridge(random_state=random_seed, **hyperparams)
        return Pipeline([("imputer", imputer), ("scaler", StandardScaler()), ("model", estimator)])

    if model_family == "random_forest_regressor":
        from sklearn.ensemble import RandomForestRegressor

        estimator = RandomForestRegressor(random_state=random_seed, n_jobs=-1, **hyperparams)
        return Pipeline([("imputer", imputer), ("model", estimator)])

    if model_family == "lightgbm_regressor":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(
            random_state=random_seed,
            n_jobs=-1,
            verbosity=-1,
            force_col_wise=True,
            **hyperparams,
        )
        return Pipeline([("imputer", imputer), ("model", estimator)])

    if model_family == "xgboost_regressor":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            random_state=random_seed,
            n_jobs=-1,
            objective="reg:squarederror",
            verbosity=0,
            **hyperparams,
        )
        return Pipeline([("imputer", imputer), ("model", estimator)])

    raise ValueError(f"Unsupported ML model_family: {model_family!r}")


def fit_candidate_on_fold(
    panel: FeaturePanelResult,
    split: TemporalFoldSplit,
    *,
    model_family: str,
    hyperparams: dict[str, Any],
    target_col: str = "annualized_5y_growth_pct",
    modeling_cfg: ModelingConfig | None = None,
) -> FittedModelBundle:
    """Fit one candidate family strictly on split.fit_idx rows using pure NumPy arrays."""
    cfg = modeling_cfg or load_modeling_config()
    fit_df = panel.df.iloc[split.fit_idx]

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
    if bool(np.any(~np.isfinite(y_fit))):
        raise ValueError(f"fit_idx on fold {split.fold_id!r} contains non-finite target values.")

    pipeline = build_candidate_pipeline(
        model_family,
        hyperparams,
        random_seed=cfg.random_seed,
    )
    pipeline.fit(x_fit, y_fit)

    return FittedModelBundle(
        model_family=model_family,
        hyperparams=dict(hyperparams),
        selected_feature_names=selected_feats,
        excluded_high_missing_features=excluded_feats,
        pipeline=pipeline,
        fit_origin_end=split.fit_origin_end,
        target_name=target_col,
        horizon_years=split.horizon_years,
        random_seed=cfg.random_seed,
    )


def flag_known_shocks(
    iso3: str,
    origin_year: int,
    horizon_years: int,
    known_shocks: Sequence[KnownShockSpec],
    *,
    fold_id: str | None = None,
) -> tuple[str, ...]:
    """Return IDs of configured exogenous shocks intersecting [origin_year, origin + horizon]."""
    window = set(range(origin_year, origin_year + horizon_years + 1))
    flags: list[str] = []
    code = iso3.strip().upper()
    for shock in known_shocks:
        scope_match = shock.scope == "global" or shock.scope.upper() == code
        year_match = bool(window.intersection(shock.years))
        fold_match = fold_id is None or not shock.affects or fold_id in shock.affects
        if scope_match and year_match and fold_match:
            flags.append(shock.id)
    return tuple(flags)


def extract_worst_errors(
    eval_df: pd.DataFrame,
    y_true: FloatArray,
    y_pred: FloatArray,
    *,
    horizon_years: int,
    known_shocks: Sequence[KnownShockSpec],
    fold_id: str,
    top_n: int = 10,
) -> tuple[WorstErrorEntry, ...]:
    """Return the top-N worst absolute country-year errors with exogenous shock flags."""
    abs_err = np.abs(y_pred - y_true)
    order = np.argsort(-abs_err, kind="mergesort")[:top_n]
    entries: list[WorstErrorEntry] = []
    for pos in order:
        row = eval_df.iloc[int(pos)]
        iso3 = str(row["iso3"])
        origin_yr = int(row["year"])
        signed = float(y_pred[int(pos)] - y_true[int(pos)])
        flags = flag_known_shocks(
            iso3,
            origin_yr,
            horizon_years,
            known_shocks,
            fold_id=fold_id,
        )
        entries.append(
            WorstErrorEntry(
                iso3=iso3,
                country_name=str(row.get("country_name", iso3)),
                origin_year=origin_yr,
                target_year=origin_yr + horizon_years,
                y_true_pp=round(float(y_true[int(pos)]), 6),
                y_pred_pp=round(float(y_pred[int(pos)]), 6),
                abs_error_pp=round(abs(signed), 6),
                signed_error_pp=round(signed, 6),
                known_shock_flags=flags,
            )
        )
    return tuple(entries)


def _compute_country_shock_sensitivity(
    eval_df: pd.DataFrame,
    *,
    y_true: FloatArray,
    y_pred: FloatArray,
    y_pers: FloatArray,
    pop_origin: FloatArray,
    pop_target: FloatArray,
    horizon_years: int,
    fold_id: str,
    modeling_cfg: ModelingConfig,
) -> RegressionMetrics | None:
    """Compute secondary sensitivity metrics excluding country-specific flagged shock rows."""
    country_shocks = [s for s in modeling_cfg.evaluation.known_shocks if s.scope != "global"]
    if not country_shocks:
        return None
    keep_mask = np.ones(len(eval_df), dtype=np.bool_)
    for pos in range(len(eval_df)):
        row = eval_df.iloc[pos]
        flags = flag_known_shocks(
            str(row["iso3"]),
            int(row["year"]),
            horizon_years,
            country_shocks,
            fold_id=fold_id,
        )
        if flags:
            keep_mask[pos] = False

    if bool(np.all(keep_mask)) or int(np.sum(keep_mask)) < 2:
        return None

    return compute_regression_metrics(
        y_true=y_true[keep_mask],
        y_pred=y_pred[keep_mask],
        y_persistence=y_pers[keep_mask],
        pop_origin=pop_origin[keep_mask],
        pop_target=pop_target[keep_mask],
        countries=eval_df.iloc[np.flatnonzero(keep_mask)]["iso3"].astype(str).tolist(),
        horizon_years=horizon_years,
        modeling_cfg=modeling_cfg,
    )


def _make_experiment_row(
    *,
    run_id: str,
    git_commit: str,
    dataset_version: str,
    phase_stage: str,
    fold_id: str,
    is_sealed_holdout: bool,
    holdout_reuse: bool,
    model_family: str,
    metrics: RegressionMetrics | None,
    runtime_seconds: float,
    hyperparams: dict[str, Any],
    artifact_sha256: str = "",
    status: str = "ok",
    notes: str = "",
) -> ExperimentLogRow:
    ts = datetime.now(UTC).isoformat()
    if metrics is None:
        return ExperimentLogRow(
            run_id=run_id,
            timestamp_utc=ts,
            git_commit=git_commit,
            dataset_version=dataset_version,
            phase_stage=phase_stage,
            fold_id=fold_id,
            is_sealed_holdout=is_sealed_holdout,
            holdout_reuse=holdout_reuse,
            model_family=model_family,
            status="failed" if status == "failed" else "ok",
            runtime_seconds=round(runtime_seconds, 4),
            hyperparams_json=json.dumps(hyperparams, sort_keys=True),
            artifact_sha256=artifact_sha256,
            notes=notes,
        )

    boot = metrics.bootstrap
    return ExperimentLogRow(
        run_id=run_id,
        timestamp_utc=ts,
        git_commit=git_commit,
        dataset_version=dataset_version,
        phase_stage=phase_stage,
        fold_id=fold_id,
        is_sealed_holdout=is_sealed_holdout,
        holdout_reuse=holdout_reuse,
        model_family=model_family,
        status="failed" if status == "failed" else "ok",
        n_evaluated=metrics.n_evaluated,
        mae_pp=metrics.mae_pp,
        rmse_pp=metrics.rmse_pp,
        bias_pp=metrics.bias_pp,
        r2=metrics.r2,
        rel_mae_vs_persistence=metrics.rel_mae_vs_persistence,
        diff_ci_low=None if boot is None else boot.diff_ci_low,
        diff_ci_high=None if boot is None else boot.diff_ci_high,
        rel_mae_ci_low=None if boot is None else boot.rel_mae_ci_low,
        rel_mae_ci_high=None if boot is None else boot.rel_mae_ci_high,
        implied_pop_mape_pct=metrics.implied_pop_mape_pct,
        runtime_seconds=round(runtime_seconds, 4),
        hyperparams_json=json.dumps(hyperparams, sort_keys=True),
        artifact_sha256=artifact_sha256,
        notes=notes,
    )


def tune_and_select_models(
    panel: FeaturePanelResult,
    store: PopIntelStore,
    *,
    target_col: str = "annualized_5y_growth_pct",
    param_grids: dict[str, Sequence[dict[str, Any]]] | None = None,
    output_selection_path: Path | None = DEFAULT_FROZEN_SELECTION_PATH,
    experiments_csv: Path | None = DEFAULT_EXPERIMENTS_CSV,
    modeling_cfg: ModelingConfig | None = None,
    dataset_version: str | None = None,
) -> FrozenModelSelection:
    """Tune & select all 4 ML families strictly on tuning_folds (fold_1 + fold_2 only).

    Never touches ``fold_3_holdout``. Writes frozen selection metadata to
    ``reports/frozen_model_selection.json`` and appends tuning rows to ``reports/experiments.csv``.
    """
    cfg = modeling_cfg or load_modeling_config()
    policy = cfg.model_selection_policy
    horizon = cfg.temporal_protocol.forecast_horizon_years
    grids = param_grids or DEFAULT_PARAM_GRIDS

    for family in ML_MODEL_FAMILIES:
        if family not in grids or not grids[family]:
            raise ValueError(f"Missing parameter grid for model_family={family!r}")
        if len(grids[family]) > policy.max_grid_points_per_model:
            raise ValueError(
                f"Grid for {family!r} has {len(grids[family])} points, exceeding "
                f"max_grid_points_per_model={policy.max_grid_points_per_model}"
            )

    tuning_splits = list(
        iter_rolling_origin_splits(
            panel.df,
            include_sealed_holdout=False,
            target_col=target_col,
            modeling_cfg=cfg,
        )
    )
    if not tuning_splits:
        raise InsufficientDataError("No tuning folds available in modeling configuration.")

    run_id = f"tune_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    git_commit = get_git_commit_sha()
    resolved_ds_ver = dataset_version or store.get_schema_meta().get("dataset_version", "unknown")

    persistence = PersistenceBaseline()
    momentum = DemographicMomentumBaseline(store, horizon_years=horizon, modeling_cfg=cfg)

    # Pre-compute eval slices and baselines once per tuning fold
    fold_eval_cache: dict[
        str,
        tuple[pd.DataFrame, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, list[str]],
    ] = {}
    baseline_results: list[FoldModelResult] = []

    for split in tuning_splits:
        eval_df = panel.df.iloc[split.eval_idx]
        y_true = eval_df[target_col].to_numpy(dtype=np.float64)
        t_p0 = time.perf_counter()
        y_pers = persistence.predict(eval_df)
        p_sec = time.perf_counter() - t_p0

        t_m0 = time.perf_counter()
        y_mom = momentum.predict(eval_df)
        m_sec = time.perf_counter() - t_m0

        pop_origin = eval_df["pop_origin_jan1"].to_numpy(dtype=np.float64)
        pop_target = eval_df["pop_target_jan1"].to_numpy(dtype=np.float64)
        countries = eval_df["iso3"].astype(str).tolist()
        fold_eval_cache[split.fold_id] = (
            eval_df,
            y_true,
            y_pers,
            y_mom,
            pop_origin,
            pop_target,
            countries,
        )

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
            baseline_results.append(
                FoldModelResult(
                    fold_id=split.fold_id,
                    eval_origin=split.eval_origin,
                    is_sealed_holdout=False,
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
                        dataset_version=resolved_ds_ver,
                        phase_stage="tuning",
                        fold_id=split.fold_id,
                        is_sealed_holdout=False,
                        holdout_reuse=False,
                        model_family=b_name,
                        metrics=b_metrics,
                        runtime_seconds=b_sec,
                        hyperparams={},
                        notes="baseline_tuning",
                    ),
                    csv_path=experiments_csv,
                )

    # Small-grid tuning for each ML family strictly on tuning_folds
    selected_hyperparams: dict[str, dict[str, Any]] = {}
    selected_ml_results: list[FoldModelResult] = []
    mean_mae_map: dict[str, float] = {}

    for b_name in (persistence.model_name, momentum.model_name):
        b_maes = [r.metrics.mae_pp for r in baseline_results if r.model_family == b_name]
        mean_mae_map[b_name] = round(float(np.mean(b_maes)), 6)

    for family in ML_MODEL_FAMILIES:
        best_mean_mae = float("inf")
        best_params: dict[str, Any] | None = None
        best_fold_rows: list[FoldModelResult] = []

        for hp in grids[family]:
            candidate_rows: list[FoldModelResult] = []
            try:
                for split in tuning_splits:
                    eval_df, y_true, y_pers, _, pop_origin, pop_target, countries = fold_eval_cache[
                        split.fold_id
                    ]
                    t0 = time.perf_counter()
                    bundle = fit_candidate_on_fold(
                        panel,
                        split,
                        model_family=family,
                        hyperparams=dict(hp),
                        target_col=target_col,
                        modeling_cfg=cfg,
                    )
                    y_pred = bundle.predict_df(eval_df)
                    elapsed = time.perf_counter() - t0

                    metrics = compute_regression_metrics(
                        y_true=y_true,
                        y_pred=y_pred,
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
                        y_pred=y_pred,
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
                        y_pred,
                        horizon_years=horizon,
                        known_shocks=cfg.evaluation.known_shocks,
                        fold_id=split.fold_id,
                        top_n=cfg.evaluation.worst_error_table_size,
                    )
                    candidate_rows.append(
                        FoldModelResult(
                            fold_id=split.fold_id,
                            eval_origin=split.eval_origin,
                            is_sealed_holdout=False,
                            model_family=family,
                            hyperparams=dict(hp),
                            selected_features_count=len(bundle.selected_feature_names),
                            excluded_high_missing_count=len(bundle.excluded_high_missing_features),
                            runtime_seconds=round(elapsed, 4),
                            metrics=metrics,
                            sensitivity_excluding_country_shocks=sens,
                            worst_errors=worst,
                        )
                    )
            except Exception as exc:
                if experiments_csv is not None:
                    append_experiment_log(
                        _make_experiment_row(
                            run_id=run_id,
                            git_commit=git_commit,
                            dataset_version=resolved_ds_ver,
                            phase_stage="tuning",
                            fold_id=",".join(s.fold_id for s in tuning_splits),
                            is_sealed_holdout=False,
                            holdout_reuse=False,
                            model_family=family,
                            metrics=None,
                            runtime_seconds=0.0,
                            hyperparams=dict(hp),
                            status="failed",
                            notes=f"grid_candidate_failed: {exc}",
                        ),
                        csv_path=experiments_csv,
                    )
                raise

            mean_mae = float(np.mean([r.metrics.mae_pp for r in candidate_rows]))
            if mean_mae < best_mean_mae:
                best_mean_mae = mean_mae
                best_params = dict(hp)
                best_fold_rows = candidate_rows

        assert best_params is not None
        selected_hyperparams[family] = best_params
        mean_mae_map[family] = round(best_mean_mae, 6)
        selected_ml_results.extend(best_fold_rows)

        if experiments_csv is not None:
            for row in best_fold_rows:
                append_experiment_log(
                    _make_experiment_row(
                        run_id=run_id,
                        git_commit=git_commit,
                        dataset_version=resolved_ds_ver,
                        phase_stage="tuning",
                        fold_id=row.fold_id,
                        is_sealed_holdout=False,
                        holdout_reuse=False,
                        model_family=family,
                        metrics=row.metrics,
                        runtime_seconds=row.runtime_seconds,
                        hyperparams=row.hyperparams,
                        notes="selected_tuning_config",
                    ),
                    csv_path=experiments_csv,
                )

    headline_ml = min(ML_MODEL_FAMILIES, key=lambda f: mean_mae_map[f])
    best_tree = min(TREE_MODEL_FAMILIES, key=lambda f: mean_mae_map[f])
    best_overall = min(mean_mae_map, key=lambda name: mean_mae_map[name])

    selection = FrozenModelSelection(
        selection_id=run_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        git_commit=git_commit,
        dataset_version=resolved_ds_ver,
        target_name=target_col,
        horizon_years=horizon,
        tuning_folds=tuple(s.fold_id for s in tuning_splits),
        sealed_holdout_fold=policy.sealed_holdout_fold,
        selection_metric=policy.selection_metric,
        selected_hyperparams=selected_hyperparams,
        mean_tuning_mae_by_candidate=mean_mae_map,
        best_overall_candidate=best_overall,
        headline_ml_model_family=headline_ml,
        best_tree_model_family=best_tree,
        tuning_fold_results=tuple([*baseline_results, *selected_ml_results]),
    )

    if output_selection_path is not None:
        output_selection_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_selection_path.with_suffix(".json.tmp")
        tmp.write_text(selection.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, output_selection_path)

    return selection


def evaluate_sealed_holdout(
    panel: FeaturePanelResult,
    store: PopIntelStore,
    frozen_selection: FrozenModelSelection,
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    experiments_csv: Path | None = DEFAULT_EXPERIMENTS_CSV,
    register_in_store: bool = True,
    modeling_cfg: ModelingConfig | None = None,
) -> SealedHoldoutReport:
    """Evaluate frozen candidates + both baselines on fold_3_holdout and persist winning bundle."""
    cfg = modeling_cfg or load_modeling_config()
    horizon = cfg.temporal_protocol.forecast_horizon_years
    target_col = frozen_selection.target_name

    split = get_sealed_holdout_split(panel.df, target_col=target_col, modeling_cfg=cfg)
    eval_df = panel.df.iloc[split.eval_idx]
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
                    phase_stage="sealed_holdout",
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

    fitted_bundles: dict[str, FittedModelBundle] = {}
    for family in ML_MODEL_FAMILIES:
        hp = dict(frozen_selection.selected_hyperparams[family])
        t0 = time.perf_counter()
        bundle = fit_candidate_on_fold(
            panel,
            split,
            model_family=family,
            hyperparams=hp,
            target_col=target_col,
            modeling_cfg=cfg,
        )
        y_pred = bundle.predict_df(eval_df)
        elapsed = time.perf_counter() - t0
        fitted_bundles[family] = bundle

        metrics = compute_regression_metrics(
            y_true=y_true,
            y_pred=y_pred,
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
            y_pred=y_pred,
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
            y_pred,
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
    headline_bundle = fitted_bundles[headline_family]
    headline_row = next(r for r in holdout_rows if r.model_family == headline_family)

    model_version = f"{headline_family}_{run_id}"
    artifact_path = artifacts_dir / f"{model_version}.joblib"
    artifact_sha256 = save_model_artifact(headline_bundle, artifact_path)

    if experiments_csv is not None:
        for row in holdout_rows:
            if row.model_family in ML_MODEL_FAMILIES:
                append_experiment_log(
                    _make_experiment_row(
                        run_id=run_id,
                        git_commit=git_commit,
                        dataset_version=ds_ver,
                        phase_stage="sealed_holdout",
                        fold_id=split.fold_id,
                        is_sealed_holdout=True,
                        holdout_reuse=holdout_reuse,
                        model_family=row.model_family,
                        metrics=row.metrics,
                        runtime_seconds=row.runtime_seconds,
                        hyperparams=row.hyperparams,
                        artifact_sha256=(
                            artifact_sha256 if row.model_family == headline_family else ""
                        ),
                        notes=f"selection_id={frozen_selection.selection_id}",
                    ),
                    csv_path=experiments_csv,
                )

    if register_in_store:
        feature_schema_payload = {
            "selected_feature_names": list(headline_bundle.selected_feature_names),
            "excluded_high_missing_features": list(headline_bundle.excluded_high_missing_features),
            "target_name": target_col,
        }
        record = ModelRegistryRecord(
            model_version=model_version,
            model_family=headline_family,
            task_type="regression",
            target_name=target_col,
            horizon_years=horizon,
            feature_schema_json=json.dumps(feature_schema_payload),
            hyperparams_json=json.dumps(headline_bundle.hyperparams, sort_keys=True),
            metrics_json=headline_row.metrics.model_dump_json(),
            dataset_version=ds_ver,
            trained_cutoff_year=panel.hard_cutoff_year,
            artifact_sha256=artifact_sha256,
            artifact_path=artifact_path.as_posix(),
            created_at_utc=datetime.now(UTC).isoformat(),
            is_active=True,
        )
        register_model_in_store(store, record, set_active=True)

    best_on_holdout = min(holdout_rows, key=lambda r: r.metrics.mae_pp).model_family

    return SealedHoldoutReport(
        run_id=run_id,
        selection_id=frozen_selection.selection_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        git_commit=git_commit,
        dataset_version=ds_ver,
        fold_id=split.fold_id,
        eval_origin=split.eval_origin,
        holdout_reuse=holdout_reuse,
        headline_ml_model_family=headline_family,
        best_tree_model_family=frozen_selection.best_tree_model_family,
        best_overall_on_holdout=best_on_holdout,
        artifact_path=artifact_path.as_posix(),
        artifact_sha256=artifact_sha256,
        model_version=model_version,
        holdout_results=tuple(holdout_rows),
    )


def run_country_group_spatial_audit(
    panel: FeaturePanelResult,
    frozen_selection: FrozenModelSelection,
    *,
    model_family: str | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> tuple[SpatialAuditFoldResult, ...]:
    """Run non-temporal 5-fold unseen-country GroupKFold audit (point metrics only)."""
    cfg = modeling_cfg or load_modeling_config()
    family = model_family or frozen_selection.headline_ml_model_family
    hp = dict(frozen_selection.selected_hyperparams[family])
    target_col = frozen_selection.target_name
    horizon = cfg.temporal_protocol.forecast_horizon_years
    persistence = PersistenceBaseline()

    audit_rows: list[SpatialAuditFoldResult] = []
    for sp in iter_country_group_splits(panel.df, target_col=target_col, modeling_cfg=cfg):
        train_df = panel.df.iloc[sp.train_idx]
        eval_df = panel.df.iloc[sp.eval_idx]

        selected_feats, _ = select_fit_features(
            train_df,
            panel.feature_columns,
            max_missing_rate=cfg.feature_governance.max_missing_rate_for_feature,
        )
        x_train = np.asarray(
            train_df[list(selected_feats)].to_numpy(dtype=np.float64, copy=True),
            dtype=np.float64,
        )
        y_train = np.asarray(
            train_df[target_col].to_numpy(dtype=np.float64, copy=True),
            dtype=np.float64,
        )
        x_eval = np.asarray(
            eval_df[list(selected_feats)].to_numpy(dtype=np.float64, copy=True),
            dtype=np.float64,
        )
        y_eval = np.asarray(
            eval_df[target_col].to_numpy(dtype=np.float64, copy=True),
            dtype=np.float64,
        )

        pipe = build_candidate_pipeline(family, hp, random_seed=cfg.random_seed)
        pipe.fit(x_train, y_train)
        y_pred = np.asarray(pipe.predict(x_eval), dtype=np.float64)

        y_pers = persistence.predict(eval_df)
        metrics = compute_regression_metrics(
            y_true=y_eval,
            y_pred=y_pred,
            y_persistence=y_pers,
            pop_origin=eval_df["pop_origin_jan1"].to_numpy(dtype=np.float64),
            pop_target=eval_df["pop_target_jan1"].to_numpy(dtype=np.float64),
            countries=eval_df["iso3"].astype(str).tolist(),
            horizon_years=horizon,
            modeling_cfg=cfg,
        )
        audit_rows.append(
            SpatialAuditFoldResult(
                fold_index=sp.fold_index,
                model_family=family,
                n_train_rows=int(len(train_df)),
                n_eval_rows=int(len(eval_df)),
                n_eval_countries=len(sp.eval_countries),
                metrics=metrics,
            )
        )

    return tuple(audit_rows)
