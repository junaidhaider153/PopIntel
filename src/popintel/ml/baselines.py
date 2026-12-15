"""Brutal baselines, regression metrics, and paired country-block bootstrap (T4.3 / MODEL-02).

Every ML benchmark in PopIntel reports side-by-side against:
1. ``persistence_baseline``: ``Y_hat(t, t+5) = Y(t-5, t)`` (past 5-year annualized growth).
2. ``demographic_momentum_baseline``: Phase 2 frozen-rate Leslie cohort projection from origin
   year ``t`` over horizon ``h = 5`` with trailing 5-year net migration (zero future data).

All metrics fail fast on unexpected non-finite values so every baseline and candidate model is
scored on identical country-year rows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import ModelingConfig, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError
from popintel.features.builder import FeaturePanelResult
from popintel.ml.splits import iter_rolling_origin_splits
from popintel.simulation.leslie import (
    ScenarioParams,
    load_origin_cohort_state,
    run_cohort_scenario,
)

FloatArray = npt.NDArray[np.float64]


class BootstrapMaeDiffResult(BaseModel):
    """Paired country-block bootstrap CI for (MAE_model - MAE_persistence) and RelMAE."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_countries: int
    n_evaluated: int
    n_resamples: int
    ci_level: float
    random_seed: int
    mae_model_pp: float
    mae_persistence_pp: float
    mae_diff_pp: float
    diff_ci_low: float
    diff_ci_high: float
    rel_mae_vs_persistence: float | None = None
    rel_mae_ci_low: float | None = None
    rel_mae_ci_high: float | None = None
    beats_persistence_significantly: bool


class RegressionMetrics(BaseModel):
    """Canonical regression metric bundle matching modeling.yaml reported_metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_evaluated: int
    mae_pp: float
    rmse_pp: float
    bias_pp: float
    r2: float | None = None
    rel_mae_vs_persistence: float | None = None
    implied_pop_mae_persons: float
    implied_pop_mape_pct: float
    bootstrap: BootstrapMaeDiffResult | None = None


class FoldBaselineResult(BaseModel):
    """Per-fold baseline evaluation record on an embargoed temporal split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fold_id: str
    eval_origin: int
    is_sealed_holdout: bool
    model_name: str
    metrics: RegressionMetrics


def _validate_finite_vector(name: str, values: npt.ArrayLike, expected_len: int) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} length ({arr.shape[0]}) != expected length ({expected_len})")
    non_finite = int(np.sum(~np.isfinite(arr)))
    if non_finite > 0:
        raise ValueError(
            f"{name} contains {non_finite} non-finite (NaN/inf) value(s); "
            "refusing to silently drop evaluation rows."
        )
    return arr


def paired_country_bootstrap_mae_diff(
    *,
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    y_persistence: npt.ArrayLike,
    countries: Sequence[str] | npt.ArrayLike,
    n_resamples: int | None = None,
    ci_level: float | None = None,
    random_seed: int | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> BootstrapMaeDiffResult:
    """Compute paired country-block bootstrap CIs for MAE diff and RelMAE vs persistence."""
    cfg = modeling_cfg or load_modeling_config()
    boot_cfg = cfg.evaluation.bootstrap

    resolved_resamples = boot_cfg.n_resamples if n_resamples is None else int(n_resamples)
    resolved_ci = boot_cfg.ci_level if ci_level is None else float(ci_level)
    resolved_seed = cfg.random_seed if random_seed is None else int(random_seed)

    if resolved_resamples < 10:
        raise ValueError(f"n_resamples must be >= 10, got {resolved_resamples}")
    if not (0.0 < resolved_ci < 1.0):
        raise ValueError(f"ci_level must be strictly in (0, 1), got {resolved_ci}")

    y_t = np.asarray(y_true, dtype=np.float64)
    n = y_t.shape[0]
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on an empty evaluation vector.")
    y_t = _validate_finite_vector("y_true", y_t, n)
    y_p = _validate_finite_vector("y_pred", y_pred, n)
    y_b = _validate_finite_vector("y_persistence", y_persistence, n)

    country_arr = np.asarray(countries, dtype=str)
    if country_arr.ndim != 1 or country_arr.shape[0] != n:
        raise ValueError(f"countries length ({country_arr.shape}) != expected ({n},)")

    err_model = np.abs(y_p - y_t)
    err_pers = np.abs(y_b - y_t)

    mae_model = float(np.mean(err_model))
    mae_pers = float(np.mean(err_pers))
    mae_diff = mae_model - mae_pers

    # Aggregate absolute errors per country block in deterministic sorted country order
    unique_countries, inv_idx = np.unique(country_arr, return_inverse=True)
    n_countries = int(unique_countries.shape[0])
    block_counts = np.bincount(inv_idx, minlength=n_countries).astype(np.float64)
    block_model_sums = np.bincount(inv_idx, weights=err_model, minlength=n_countries).astype(
        np.float64
    )
    block_pers_sums = np.bincount(inv_idx, weights=err_pers, minlength=n_countries).astype(
        np.float64
    )

    rng = np.random.default_rng(resolved_seed)
    sampled_blocks = rng.integers(0, n_countries, size=(resolved_resamples, n_countries))

    denom = np.sum(block_counts[sampled_blocks], axis=1)
    boot_mae_model = np.sum(block_model_sums[sampled_blocks], axis=1) / denom
    boot_mae_pers = np.sum(block_pers_sums[sampled_blocks], axis=1) / denom
    boot_diffs = boot_mae_model - boot_mae_pers

    alpha = 1.0 - resolved_ci
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    diff_ci_low = float(np.percentile(boot_diffs, q_low))
    diff_ci_high = float(np.percentile(boot_diffs, q_high))

    rel_mae: float | None = None
    rel_ci_low: float | None = None
    rel_ci_high: float | None = None
    if mae_pers > 1e-12:
        rel_mae = mae_model / mae_pers
        if bool(np.all(boot_mae_pers > 1e-12)):
            boot_ratios = boot_mae_model / boot_mae_pers
            rel_ci_low = float(np.percentile(boot_ratios, q_low))
            rel_ci_high = float(np.percentile(boot_ratios, q_high))

    beats_sig = bool(
        rel_mae is not None
        and rel_mae < 1.0
        and diff_ci_high < 0.0
        and rel_ci_high is not None
        and rel_ci_high < 1.0
    )

    return BootstrapMaeDiffResult(
        n_countries=n_countries,
        n_evaluated=n,
        n_resamples=resolved_resamples,
        ci_level=resolved_ci,
        random_seed=resolved_seed,
        mae_model_pp=round(mae_model, 6),
        mae_persistence_pp=round(mae_pers, 6),
        mae_diff_pp=round(mae_diff, 6),
        diff_ci_low=round(diff_ci_low, 6),
        diff_ci_high=round(diff_ci_high, 6),
        rel_mae_vs_persistence=None if rel_mae is None else round(rel_mae, 6),
        rel_mae_ci_low=None if rel_ci_low is None else round(rel_ci_low, 6),
        rel_mae_ci_high=None if rel_ci_high is None else round(rel_ci_high, 6),
        beats_persistence_significantly=beats_sig,
    )


def compute_regression_metrics(
    *,
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    y_persistence: npt.ArrayLike,
    pop_origin: npt.ArrayLike,
    pop_target: npt.ArrayLike,
    countries: Sequence[str] | npt.ArrayLike | None = None,
    horizon_years: int = 5,
    n_resamples: int | None = None,
    ci_level: float | None = None,
    random_seed: int | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> RegressionMetrics:
    """Compute all reported regression metrics + implied population error + paired bootstrap CI."""
    y_t = np.asarray(y_true, dtype=np.float64)
    n = y_t.shape[0]
    if n == 0:
        raise ValueError("Cannot compute regression metrics on an empty evaluation fold.")

    y_t = _validate_finite_vector("y_true", y_t, n)
    y_p = _validate_finite_vector("y_pred", y_pred, n)
    y_b = _validate_finite_vector("y_persistence", y_persistence, n)
    p0 = _validate_finite_vector("pop_origin", pop_origin, n)
    p_h = _validate_finite_vector("pop_target", pop_target, n)

    if bool(np.any(p0 <= 0.0)) or bool(np.any(p_h <= 0.0)):
        raise ValueError("pop_origin and pop_target must be strictly positive on every row.")

    residuals = y_p - y_t
    mae_pp = float(np.mean(np.abs(residuals)))
    rmse_pp = float(np.sqrt(np.mean(residuals**2)))
    bias_pp = float(np.mean(residuals))

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_t - float(np.mean(y_t))) ** 2))
    r2: float | None = None if ss_tot <= 1e-12 else (1.0 - ss_res / ss_tot)

    mae_pers = float(np.mean(np.abs(y_b - y_t)))
    rel_mae: float | None = None if mae_pers <= 1e-12 else (mae_pp / mae_pers)

    # Implied population error: P_hat(t+h) = P(t) * (1 + Y_hat / 100)^h
    growth_factor = np.maximum(1.0 + y_p / 100.0, 0.0)
    p_hat = p0 * np.power(growth_factor, float(horizon_years))
    pop_abs_err = np.abs(p_hat - p_h)
    implied_pop_mae = float(np.mean(pop_abs_err))
    implied_pop_mape = float(np.mean(100.0 * pop_abs_err / p_h))

    bootstrap_res: BootstrapMaeDiffResult | None = None
    if countries is not None:
        bootstrap_res = paired_country_bootstrap_mae_diff(
            y_true=y_t,
            y_pred=y_p,
            y_persistence=y_b,
            countries=countries,
            n_resamples=n_resamples,
            ci_level=ci_level,
            random_seed=random_seed,
            modeling_cfg=modeling_cfg,
        )

    return RegressionMetrics(
        n_evaluated=n,
        mae_pp=round(mae_pp, 6),
        rmse_pp=round(rmse_pp, 6),
        bias_pp=round(bias_pp, 6),
        r2=None if (r2 is None or not math.isfinite(r2)) else round(r2, 6),
        rel_mae_vs_persistence=None if rel_mae is None else round(rel_mae, 6),
        implied_pop_mae_persons=round(implied_pop_mae, 2),
        implied_pop_mape_pct=round(implied_pop_mape, 6),
        bootstrap=bootstrap_res,
    )


class PersistenceBaseline:
    """Naive persistence baseline: ``Y_hat(t, t+5) = Y(t-5, t)`` (past 5-year annualized growth)."""

    model_name: str = "persistence_baseline"

    def __init__(self, *, past_growth_col: str = "past_5y_growth_pct") -> None:
        self.past_growth_col = past_growth_col

    def predict(self, df: pd.DataFrame) -> FloatArray:
        if self.past_growth_col not in df.columns:
            raise ValueError(
                f"PersistenceBaseline requires column {self.past_growth_col!r} in DataFrame."
            )
        return np.asarray(
            df[self.past_growth_col].to_numpy(dtype=np.float64, copy=True), dtype=np.float64
        )


class DemographicMomentumBaseline:
    """Frozen-rate Leslie cohort baseline (reuses Phase 2 engine; zero future data)."""

    model_name: str = "demographic_momentum_baseline"

    def __init__(
        self,
        store: PopIntelStore,
        *,
        horizon_years: int | None = None,
        modeling_cfg: ModelingConfig | None = None,
    ) -> None:
        self.store = store
        self.modeling_cfg = modeling_cfg or load_modeling_config()
        tp = self.modeling_cfg.temporal_protocol
        self.horizon_years = (
            tp.forecast_horizon_years if horizon_years is None else int(horizon_years)
        )
        self.hard_cutoff_year = tp.hard_observed_cutoff_year
        self._cache: dict[tuple[str, int], float] = {}

    def predict_one(self, iso3: str, origin_year: int) -> float:
        """Project one (iso3, origin_year) with frozen origin rates and trailing 5y migration."""
        code = iso3.strip().upper()
        yr = int(origin_year)
        if yr + self.horizon_years > self.hard_cutoff_year:
            raise ProjectedDataForbiddenError(
                f"DemographicMomentumBaseline origin_year={yr} + horizon={self.horizon_years} "
                f"exceeds hard_observed_cutoff_year={self.hard_cutoff_year}.",
                details={
                    "iso3": code,
                    "origin_year": yr,
                    "horizon_years": self.horizon_years,
                    "hard_observed_cutoff_year": self.hard_cutoff_year,
                },
            )

        key = (code, yr)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        origin = load_origin_cohort_state(
            self.store,
            code,
            origin_year=yr,
            modeling_cfg=self.modeling_cfg,
        )
        params = ScenarioParams(
            horizon_years=self.horizon_years,
            tfr_target=None,
            life_expectancy_delta_years=0.0,
            migration_multiplier=1.0,
            annual_migration_shock_persons=0.0,
        )
        res = run_cohort_scenario(
            origin.state,
            params,
            origin_year=origin.origin_year,
            baseline_net_migration_total=origin.baseline_net_migration_total,
            migration_window_years=origin.migration_window_years,
            origin_observation_type=origin.origin_observation_type,
            srb_source=origin.srb_source,
            s_birth_method=origin.s_birth_method,
            modeling_cfg=self.modeling_cfg,
        )
        pop_0 = float(res.projection.total_population_by_year[0])
        pop_h = float(res.projection.total_population_by_year[-1])
        if pop_0 <= 0.0 or pop_h <= 0.0:
            raise ValueError(
                f"Non-positive projected population for {code} origin={yr}: "
                f"pop_0={pop_0}, pop_h={pop_h}"
            )
        ann_growth_pct = float(100.0 * ((pop_h / pop_0) ** (1.0 / float(self.horizon_years)) - 1.0))
        self._cache[key] = ann_growth_pct
        return ann_growth_pct

    def predict(self, df: pd.DataFrame) -> FloatArray:
        """Predict 5-year annualized growth (%) for every (iso3, year) row in df."""
        for col in ("iso3", "year"):
            if col not in df.columns:
                raise ValueError(f"DemographicMomentumBaseline requires column {col!r}.")

        preds = np.empty(len(df), dtype=np.float64)
        for idx, (iso3, yr) in enumerate(
            zip(df["iso3"].tolist(), df["year"].tolist(), strict=True)
        ):
            preds[idx] = self.predict_one(str(iso3), int(yr))
        return preds


def evaluate_baselines_on_folds(
    panel: FeaturePanelResult,
    store: PopIntelStore,
    *,
    include_sealed_holdout: bool = False,
    target_col: str = "annualized_5y_growth_pct",
    modeling_cfg: ModelingConfig | None = None,
) -> tuple[FoldBaselineResult, ...]:
    """Evaluate Persistence and Demographic Momentum baselines on identical embargoed folds.

    Defaults to ``include_sealed_holdout=False`` so ``fold_3_holdout`` remains sealed.
    """
    cfg = modeling_cfg or load_modeling_config()
    horizon = cfg.temporal_protocol.forecast_horizon_years

    persistence = PersistenceBaseline()
    momentum = DemographicMomentumBaseline(store, horizon_years=horizon, modeling_cfg=cfg)

    results: list[FoldBaselineResult] = []
    for split in iter_rolling_origin_splits(
        panel.df,
        include_sealed_holdout=include_sealed_holdout,
        target_col=target_col,
        modeling_cfg=cfg,
    ):
        eval_df = panel.df.iloc[split.eval_idx]
        y_true = eval_df[target_col].to_numpy(dtype=np.float64)
        y_pers = persistence.predict(eval_df)
        y_mom = momentum.predict(eval_df)
        pop_origin = eval_df["pop_origin_jan1"].to_numpy(dtype=np.float64)
        pop_target = eval_df["pop_target_jan1"].to_numpy(dtype=np.float64)
        countries = eval_df["iso3"].astype(str).tolist()

        for name, y_pred in (
            (persistence.model_name, y_pers),
            (momentum.model_name, y_mom),
        ):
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
            results.append(
                FoldBaselineResult(
                    fold_id=split.fold_id,
                    eval_origin=split.eval_origin,
                    is_sealed_holdout=split.is_sealed_holdout,
                    model_name=name,
                    metrics=metrics,
                )
            )

    return tuple(results)
