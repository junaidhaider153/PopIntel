"""Collinearity-aware Grouped TreeSHAP and Grouped Ridge attributions (T4.6 / XAI-01).

Implements ``docs/TRD.md`` §5 and ``configs/modeling.yaml`` explainability rules:
- Inherits every ``_lag_*``, ``_roll_mean_*``, and ``SimpleImputer`` missingness indicator
  into its parent feature's domain group (``fertility``, ``mortality_health``, ``age_structure``,
  ``migration``, ``socioeconomic``), keeping ``other_dynamics`` strictly for cross-domain series
  (``past_5y_growth_pct``, ``annual_growth_1y_pct``, ``log_population_jan1``).
- Explains the frozen best tree model (selected on tuning folds) via exact TreeSHAP with
  programmatic additivity verification (``<= 1e-4``), and also explains the frozen headline
  Ridge model via exact linear attributions (``<= 1e-9``).
- Separates headline model attributions and best-tree SHAP cleanly inside
  ``model_predictions.shap_grouped_json`` so every block sums losslessly to its own prediction.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import ModelingConfig, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError
from popintel.features.builder import FeaturePanelResult

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline
from popintel.ml.conformal import ConformalRegressionBundle, SealedHoldoutConformalReport
from popintel.ml.registry import load_verified_model_artifact
from popintel.ml.splits import get_sealed_holdout_split
from popintel.ml.train import FittedModelBundle

FloatArray = npt.NDArray[np.float64]

DEFAULT_SHAP_SUMMARY_PATH = Path("reports/shap_summary.json")

NON_CAUSAL_DISCLAIMER = (
    "Statistical associations in the predictive model only; grouped SHAP values and linear "
    "attributions describe how features relate to model predictions and must not be interpreted "
    "as causal mechanisms."
)

DOMAIN_GROUP_ORDER: tuple[str, ...] = (
    "fertility",
    "mortality_health",
    "age_structure",
    "migration",
    "socioeconomic",
    "other_dynamics",
)

_SECONDARY_DOMAIN_MAP: dict[str, str] = {
    "nrr": "fertility",
    "srb": "fertility",
    "life_expectancy_male": "mortality_health",
    "life_expectancy_female": "mortality_health",
    "infant_mortality_per_1000": "mortality_health",
    "maternal_mortality_per_100k": "mortality_health",
    "health_exp_per_capita_usd": "mortality_health",
    "dependency_ratio_youth": "age_structure",
    "dependency_ratio_old_age": "age_structure",
    "gdp_growth_annual_pct": "socioeconomic",
    "youth_literacy_rate_pct": "socioeconomic",
    "labor_force_participation_pct": "socioeconomic",
    "unemployment_rate_pct": "socioeconomic",
}

_RAW_DISPLAY_FEATURES: tuple[str, ...] = (
    "tfr",
    "tfr_delta_5y",
    "median_age",
    "age_0_14_pct",
    "age_15_64_pct",
    "age_65_plus_pct",
    "dependency_ratio_total",
    "life_expectancy_both",
    "under5_mortality_per_1000",
    "net_migration_rate_per_1000",
    "net_migration_rate_5y_mean",
    "urban_population_pct",
    "past_5y_growth_pct",
)

_LAG_ROLL_SUFFIX_RE = re.compile(r"(?:_lag_\d+y|_roll_mean_\d+y)$")
_MISSING_PREFIX = "missingindicator_"


class CountryGroupedExplanation(BaseModel):
    """Per-country-year lossless grouped explanation paired with raw feature values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    origin_year: int
    base_value: float
    predicted_value: float
    grouped_attributions: dict[str, float]
    additivity_error: float
    raw_feature_values: dict[str, float | None]


class GlobalGroupImportance(BaseModel):
    """Mean absolute and mean signed attribution for one domain group across eval rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str
    mean_abs_attribution: float
    mean_signed_attribution: float
    feature_count: int


class GroupedExplanationBatch(BaseModel):
    """Complete grouped attribution batch (TreeSHAP or Ridge linear) for one model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_family: str
    method: str
    n_evaluated: int
    base_value: float
    max_additivity_error: float
    additivity_tolerance: float
    non_causal_disclaimer: str = NON_CAUSAL_DISCLAIMER
    group_to_features: dict[str, tuple[str, ...]]
    global_importance: tuple[GlobalGroupImportance, ...]
    rows: tuple[CountryGroupedExplanation, ...]


class HoldoutExplainabilitySummary(BaseModel):
    """Canonical reports/shap_summary.json payload persisted after holdout explainability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    holdout_run_id: str
    fold_id: str
    eval_origin: int
    headline_model_version: str
    best_tree_model_version: str
    rows_updated_in_store: int
    non_causal_disclaimer: str = NON_CAUSAL_DISCLAIMER
    best_tree_shap: GroupedExplanationBatch
    headline_explanation: GroupedExplanationBatch


def map_feature_to_domain_group(
    feature_name: str,
    shap_domain_groups: Mapping[str, Sequence[str]],
) -> str:
    """Map a base, lagged, rolling, or missing-indicator feature to its parent domain group."""
    core = feature_name
    if core.startswith(_MISSING_PREFIX):
        core = core[len(_MISSING_PREFIX) :]
    base = _LAG_ROLL_SUFFIX_RE.sub("", core)

    for group_name, members in shap_domain_groups.items():
        if base in members:
            return str(group_name)

    if base in _SECONDARY_DOMAIN_MAP:
        return _SECONDARY_DOMAIN_MAP[base]

    return "other_dynamics"


def extract_fitted_pipeline(bundle: ConformalRegressionBundle | FittedModelBundle) -> Pipeline:
    """Extract the fitted sklearn Pipeline from a ConformalRegressionBundle or FittedModelBundle."""
    from sklearn.pipeline import Pipeline

    if isinstance(bundle, FittedModelBundle):
        return bundle.pipeline

    conformal = bundle.conformal_model
    mapie_reg = getattr(conformal, "_mapie_regressor", None)
    if mapie_reg is not None:
        inner_est = getattr(mapie_reg, "estimator_", None)
        single = getattr(inner_est, "single_estimator_", None)
        if isinstance(single, Pipeline):
            return single
        if isinstance(inner_est, Pipeline):
            return inner_est

    direct = getattr(conformal, "_estimator", None)
    if isinstance(direct, Pipeline):
        return direct

    raise TypeError(f"Could not extract fitted sklearn Pipeline from {type(bundle).__name__}.")


def _transformed_feature_names(
    selected_feature_names: Sequence[str],
    imputer: Any,
    n_transformed_cols: int,
) -> tuple[str, ...]:
    names = list(selected_feature_names)
    indicator = getattr(imputer, "indicator_", None)
    if indicator is not None and hasattr(indicator, "features_"):
        for raw_idx in indicator.features_:
            names.append(f"{_MISSING_PREFIX}{selected_feature_names[int(raw_idx)]}")
    if len(names) != n_transformed_cols:
        raise ValueError(
            f"Transformed feature count mismatch: expected {len(names)} names, "
            f"got {n_transformed_cols} columns from SimpleImputer."
        )
    return tuple(names)


def _extract_raw_values(row: pd.Series) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for col in _RAW_DISPLAY_FEATURES:
        if col in row.index:
            raw_val = row[col]
            if raw_val is None or (
                isinstance(raw_val, (float, np.floating)) and not math.isfinite(float(raw_val))
            ):
                out[col] = None
            else:
                fval = float(raw_val)
                out[col] = round(fval, 6) if math.isfinite(fval) else None
    return out


def _aggregate_attributions(
    *,
    model_family: str,
    method: str,
    df: pd.DataFrame,
    transformed_names: Sequence[str],
    attributions_2d: FloatArray,
    base_value: float,
    predicted_values: FloatArray,
    tolerance: float,
    shap_domain_groups: Mapping[str, Sequence[str]],
) -> GroupedExplanationBatch:
    n_rows, n_cols = attributions_2d.shape
    if n_rows != len(df) or n_cols != len(transformed_names):
        raise ValueError(
            f"Attribution matrix shape {attributions_2d.shape} does not match "
            f"(n_rows={len(df)}, n_cols={len(transformed_names)})."
        )

    col_groups = [
        map_feature_to_domain_group(name, shap_domain_groups) for name in transformed_names
    ]
    group_indices: dict[str, list[int]] = {g: [] for g in DOMAIN_GROUP_ORDER}
    group_to_feats: dict[str, list[str]] = {g: [] for g in DOMAIN_GROUP_ORDER}

    for idx, (fname, grp) in enumerate(zip(transformed_names, col_groups, strict=True)):
        group_indices.setdefault(grp, []).append(idx)
        group_to_feats.setdefault(grp, []).append(str(fname))

    active_groups = [g for g in DOMAIN_GROUP_ORDER if group_indices.get(g)]
    for extra_g in sorted(set(group_indices) - set(DOMAIN_GROUP_ORDER)):
        if group_indices[extra_g]:
            active_groups.append(extra_g)

    group_mat = np.zeros((n_rows, len(active_groups)), dtype=np.float64)
    for g_pos, grp in enumerate(active_groups):
        group_mat[:, g_pos] = np.sum(attributions_2d[:, group_indices[grp]], axis=1)

    reconstructed = base_value + np.sum(group_mat, axis=1)
    add_errors = np.abs(reconstructed - predicted_values)
    max_add_err = float(np.max(add_errors)) if n_rows > 0 else 0.0
    if max_add_err > tolerance:
        raise ValueError(
            f"Grouped {method} additivity error ({max_add_err:.3e}) exceeds tolerance "
            f"({tolerance:.3e}) for {model_family}."
        )

    global_imp: list[GlobalGroupImportance] = []
    for g_pos, grp in enumerate(active_groups):
        col_vals = group_mat[:, g_pos]
        global_imp.append(
            GlobalGroupImportance(
                group=grp,
                mean_abs_attribution=round(float(np.mean(np.abs(col_vals))), 6),
                mean_signed_attribution=round(float(np.mean(col_vals)), 6),
                feature_count=len(group_to_feats[grp]),
            )
        )
    global_imp.sort(key=lambda item: (-item.mean_abs_attribution, item.group))

    row_entries: list[CountryGroupedExplanation] = []
    for r_idx in range(n_rows):
        row = df.iloc[r_idx]
        grouped_dict = {
            grp: float(group_mat[r_idx, g_pos]) for g_pos, grp in enumerate(active_groups)
        }
        row_entries.append(
            CountryGroupedExplanation(
                iso3=str(row["iso3"]),
                origin_year=int(row["year"]),
                base_value=float(base_value),
                predicted_value=float(predicted_values[r_idx]),
                grouped_attributions=grouped_dict,
                additivity_error=float(add_errors[r_idx]),
                raw_feature_values=_extract_raw_values(row),
            )
        )

    return GroupedExplanationBatch(
        model_family=model_family,
        method=method,
        n_evaluated=n_rows,
        base_value=float(base_value),
        max_additivity_error=max_add_err,
        additivity_tolerance=tolerance,
        non_causal_disclaimer=NON_CAUSAL_DISCLAIMER,
        group_to_features={grp: tuple(group_to_feats[grp]) for grp in active_groups},
        global_importance=tuple(global_imp),
        rows=tuple(row_entries),
    )


def compute_grouped_tree_shap(
    bundle: ConformalRegressionBundle | FittedModelBundle,
    df: pd.DataFrame,
    *,
    modeling_cfg: ModelingConfig | None = None,
) -> GroupedExplanationBatch:
    """Compute exact domain-grouped TreeSHAP on a fitted tree bundle (additivity <= 1e-4)."""
    cfg = modeling_cfg or load_modeling_config()
    pipeline = extract_fitted_pipeline(bundle)
    imputer = pipeline.named_steps["imputer"]
    estimator = pipeline.named_steps["model"]

    x_raw = bundle.extract_matrix(df)
    x_trans = np.asarray(imputer.transform(x_raw), dtype=np.float64)
    trans_names = _transformed_feature_names(
        bundle.selected_feature_names,
        imputer,
        x_trans.shape[1],
    )

    try:
        import shap
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (shap) are required for TreeSHAP explainability.",
            details={"missing_dependency": "shap"},
        ) from exc

    preds = np.asarray(estimator.predict(x_trans), dtype=np.float64).reshape(-1)
    explainer = shap.TreeExplainer(estimator)
    raw_shap = explainer.shap_values(x_trans)

    shap_arr = np.asarray(raw_shap, dtype=np.float64)
    if shap_arr.ndim == 3 and shap_arr.shape[-1] == 1:
        shap_arr = shap_arr[:, :, 0]
    if shap_arr.ndim != 2:
        raise ValueError(f"Expected 2D SHAP values, got shape {shap_arr.shape}.")

    base_val = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
    return _aggregate_attributions(
        model_family=bundle.model_family,
        method="grouped_tree_shap",
        df=df,
        transformed_names=trans_names,
        attributions_2d=shap_arr,
        base_value=base_val,
        predicted_values=preds,
        tolerance=cfg.explainability.additivity_tolerance,
        shap_domain_groups=cfg.feature_governance.shap_domain_groups,
    )


def compute_grouped_ridge_attributions(
    bundle: ConformalRegressionBundle | FittedModelBundle,
    df: pd.DataFrame,
    *,
    modeling_cfg: ModelingConfig | None = None,
) -> GroupedExplanationBatch:
    """Compute exact additive domain-grouped linear attributions on a fitted Ridge bundle."""
    cfg = modeling_cfg or load_modeling_config()
    pipeline = extract_fitted_pipeline(bundle)
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    ridge = pipeline.named_steps["model"]

    x_raw = bundle.extract_matrix(df)
    x_imp = np.asarray(imputer.transform(x_raw), dtype=np.float64)
    trans_names = _transformed_feature_names(
        bundle.selected_feature_names,
        imputer,
        x_imp.shape[1],
    )
    x_scaled = np.asarray(scaler.transform(x_imp), dtype=np.float64)

    coef = np.asarray(ridge.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(ridge.intercept_, dtype=np.float64).reshape(-1)[0])
    contrib_2d = x_scaled * coef[None, :]
    preds = np.asarray(ridge.predict(x_scaled), dtype=np.float64).reshape(-1)

    return _aggregate_attributions(
        model_family=bundle.model_family,
        method="grouped_ridge_linear",
        df=df,
        transformed_names=trans_names,
        attributions_2d=contrib_2d,
        base_value=intercept,
        predicted_values=preds,
        tolerance=1e-9,
        shap_domain_groups=cfg.feature_governance.shap_domain_groups,
    )


def populate_holdout_explanations(
    store: PopIntelStore,
    panel: FeaturePanelResult,
    holdout_report: SealedHoldoutConformalReport,
    *,
    output_path: Path | None = DEFAULT_SHAP_SUMMARY_PATH,
    update_predictions_table: bool = True,
    modeling_cfg: ModelingConfig | None = None,
) -> HoldoutExplainabilitySummary:
    """Load SHA-256-verified frozen bundles, compute grouped SHAP/Ridge, and update DuckDB."""
    cfg = modeling_cfg or load_modeling_config()
    split = get_sealed_holdout_split(
        panel.df,
        target_col=cfg.targets.primary_regression.name,
        modeling_cfg=cfg,
    )
    eval_df = panel.df.iloc[split.eval_idx]

    headline_bundle = load_verified_model_artifact(
        Path(holdout_report.headline_artifact_path),
        holdout_report.headline_artifact_sha256,
    )
    tree_bundle = load_verified_model_artifact(
        Path(holdout_report.best_tree_artifact_path),
        holdout_report.best_tree_artifact_sha256,
    )

    tree_shap = compute_grouped_tree_shap(tree_bundle, eval_df, modeling_cfg=cfg)
    if holdout_report.headline_ml_model_family == "ridge_regression":
        headline_exp = compute_grouped_ridge_attributions(
            headline_bundle,
            eval_df,
            modeling_cfg=cfg,
        )
    else:
        headline_exp = compute_grouped_tree_shap(headline_bundle, eval_df, modeling_cfg=cfg)

    rows_updated = 0
    if update_predictions_table:
        tree_by_key = {(r.iso3, r.origin_year): r for r in tree_shap.rows}
        store.execute("BEGIN TRANSACTION")
        try:
            for hl_row in headline_exp.rows:
                tr_row = tree_by_key[(hl_row.iso3, hl_row.origin_year)]
                pred_id = (
                    f"{holdout_report.headline_model_version}:{hl_row.iso3}:{hl_row.origin_year}"
                )
                payload = {
                    "headline_model": {
                        "model_family": headline_exp.model_family,
                        "method": headline_exp.method,
                        "base_value": hl_row.base_value,
                        "predicted_value": hl_row.predicted_value,
                        "grouped_attributions": hl_row.grouped_attributions,
                        "additivity_error": hl_row.additivity_error,
                    },
                    "best_tree_shap": {
                        "model_family": tree_shap.model_family,
                        "method": tree_shap.method,
                        "base_value": tr_row.base_value,
                        "predicted_value": tr_row.predicted_value,
                        "grouped_shap": tr_row.grouped_attributions,
                        "additivity_error": tr_row.additivity_error,
                    },
                    "raw_feature_values": hl_row.raw_feature_values,
                    "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
                }
                store.execute(
                    "UPDATE model_predictions SET shap_grouped_json = ? WHERE prediction_id = ?",
                    [json.dumps(payload, sort_keys=True), pred_id],
                )
                rows_updated += 1
            store.execute("COMMIT")
        except Exception:
            store.execute("ROLLBACK")
            raise

    summary = HoldoutExplainabilitySummary(
        generated_at_utc=datetime.now(UTC).isoformat(),
        holdout_run_id=holdout_report.run_id,
        fold_id=holdout_report.fold_id,
        eval_origin=holdout_report.eval_origin,
        headline_model_version=holdout_report.headline_model_version,
        best_tree_model_version=holdout_report.best_tree_model_version,
        rows_updated_in_store=rows_updated,
        non_causal_disclaimer=NON_CAUSAL_DISCLAIMER,
        best_tree_shap=tree_shap,
        headline_explanation=headline_exp,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".json.tmp")
        tmp.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, output_path)

    return summary
