"""Historical 10-year Leslie simulator backtest (oracle_rates & frozen_rates, T2.4 / FORE-04).

Validates the cohort-component engine strictly on observed/estimated UN WPP 2024 Jan-1 cohorts
(every origin + horizon <= 2023). Reports unfiltered headline metrics across all evaluated
sovereign countries, flags known exogenous shocks from configs/modeling.yaml on worst errors,
records any skipped country-origins explicitly (zero silent drops), and evaluates the provisional
oracle tripwire honestly without tuning to it.
"""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from popintel.analytics.accounting import compute_dependency_ratios
from popintel.config import (
    KnownShockSpec,
    ModelingConfig,
    load_modeling_config,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    InvalidYearRangeError,
    ProjectedDataForbiddenError,
)
from popintel.simulation.leslie import (
    CohortState,
    FloatArray,
    ScenarioParams,
    StepRates,
    build_migration_vectors,
    derive_s_birth_from_e0,
    project_cohorts,
    run_cohort_scenario,
)

BacktestMode = Literal["oracle_rates", "frozen_rates"]


class SkippedCountryOrigin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    origin_year: int
    mode: Literal["oracle_rates", "frozen_rates", "both"]
    reason: str


class BacktestCountryOriginResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    country_name: str
    origin_year: int
    target_year: int
    actual_total_pop: float
    predicted_total_pop: float
    total_pop_abs_err_persons: float
    total_pop_ape_pct: float
    actual_median_age: float
    predicted_median_age: float
    median_age_abs_err_years: float
    actual_dependency_ratio: float
    predicted_dependency_ratio: float
    dependency_ratio_abs_err_pp: float
    clamped_deficit_total: float
    flagged_shocks: tuple[str, ...]


class BacktestModeOriginSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    origin_year: int
    target_year: int
    n_countries: int
    total_pop_mape_pct: float
    total_pop_median_ape_pct: float
    total_pop_mae_persons: float
    median_age_mae_years: float
    dependency_ratio_mae_pp: float


class SensitivityExcludingShocks(BaseModel):
    """Clearly labeled secondary diagnostic excluding shock-flagged country-origins."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_excluded: int
    n_remaining: int
    total_pop_mape_pct: float | None = None
    total_pop_median_ape_pct: float | None = None
    median_age_mae_years: float | None = None
    dependency_ratio_mae_pp: float | None = None
    note: str = (
        "Secondary diagnostic excluding country-origins overlapping configs/modeling.yaml "
        "evaluation.known_shocks (never replaces the unfiltered headline metric)."
    )


class BacktestModeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: BacktestMode
    n_country_origins: int
    n_countries: int
    total_pop_mape_pct: float
    total_pop_median_ape_pct: float
    total_pop_mae_persons: float
    median_age_mae_years: float
    dependency_ratio_mae_pp: float
    by_origin: tuple[BacktestModeOriginSummary, ...]
    worst_errors: tuple[BacktestCountryOriginResult, ...]
    sensitivity_excluding_flagged_shocks: SensitivityExcludingShocks


class OracleTripwireEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    threshold_mape_pct: float
    measured_mape_pct: float
    passed: bool
    note: str = (
        "Provisional oracle_rates tripwire from configs/modeling.yaml evaluated strictly on "
        "unfiltered headline MAPE across all evaluated sovereign countries (not tuned to)."
    )


class LatencyBenchmarkSummary(BaseModel):
    """Measured 1-country x 50-year single-age scenario latency vs NFR-01 SLO."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon_years: int
    n_runs: int
    warmup_runs: int
    active_tfr_target: float | None
    active_e0_delta_years: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    design_target_ms: int
    slo_p95_ms: int
    ci_guard_ms: int
    passes_slo: bool
    passes_ci_guard: bool


class SimulatorBacktestReport(BaseModel):
    """Canonical reports/simulator_backtest.json payload (FORE-04, NFR-01)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    wall_seconds: float
    hard_observed_cutoff_year: int
    origins: tuple[int, ...]
    horizon_years: int
    sovereign_only: bool
    source_id: str
    variant: str
    oracle_tripwire: OracleTripwireEvaluation
    oracle_rates: BacktestModeSummary
    frozen_rates: BacktestModeSummary
    latency_benchmark: LatencyBenchmarkSummary | None = None
    skipped_country_origins: tuple[SkippedCountryOrigin, ...]


def compute_median_age_from_cohorts(pop_by_age: FloatArray) -> float:
    """Compute linear-interpolated median age (years) from a 1D single-year age stock vector."""
    pop = np.asarray(pop_by_age, dtype=np.float64)
    if pop.ndim != 1 or pop.shape[0] < 3:
        raise InputOutOfBoundsError(f"Expected 1D age array (len>=3), got shape {pop.shape}")
    if bool(np.any(pop < 0.0)) or not bool(np.all(np.isfinite(pop))):
        raise InputOutOfBoundsError("pop_by_age must be finite and non-negative")
    total = float(np.sum(pop))
    if total <= 0.0:
        raise InputOutOfBoundsError("Total population must be > 0 to compute median age")

    half = 0.5 * total
    cum = np.cumsum(pop)
    idx = int(np.searchsorted(cum, half, side="left"))
    if idx >= pop.shape[0]:
        idx = pop.shape[0] - 1
    cum_before = 0.0 if idx == 0 else float(cum[idx - 1])
    bin_pop = float(pop[idx])
    frac = (half - cum_before) / bin_pop if bin_pop > 0.0 else 0.0
    return float(idx) + frac


def compute_backtest_point_metrics(
    pred_male: FloatArray,
    pred_female: FloatArray,
    actual_male: FloatArray,
    actual_female: FloatArray,
) -> dict[str, float]:
    """Compute total-population, median-age, and dependency-ratio errors at target year."""
    pred_tot_age = np.asarray(pred_male, dtype=np.float64) + np.asarray(
        pred_female, dtype=np.float64
    )
    act_tot_age = np.asarray(actual_male, dtype=np.float64) + np.asarray(
        actual_female, dtype=np.float64
    )
    pred_total = float(np.sum(pred_tot_age))
    act_total = float(np.sum(act_tot_age))
    if act_total <= 0.0 or pred_total <= 0.0:
        raise InputOutOfBoundsError("Actual and predicted total populations must be > 0")

    abs_err = abs(pred_total - act_total)
    ape_pct = 100.0 * abs_err / act_total

    pred_med = compute_median_age_from_cohorts(pred_tot_age)
    act_med = compute_median_age_from_cohorts(act_tot_age)

    pred_dep = compute_dependency_ratios(
        float(np.sum(pred_tot_age[:15])),
        float(np.sum(pred_tot_age[15:65])),
        float(np.sum(pred_tot_age[65:])),
    )
    act_dep = compute_dependency_ratios(
        float(np.sum(act_tot_age[:15])),
        float(np.sum(act_tot_age[15:65])),
        float(np.sum(act_tot_age[65:])),
    )

    return {
        "actual_total_pop": act_total,
        "predicted_total_pop": pred_total,
        "total_pop_abs_err_persons": abs_err,
        "total_pop_ape_pct": ape_pct,
        "actual_median_age": act_med,
        "predicted_median_age": pred_med,
        "median_age_abs_err_years": abs(pred_med - act_med),
        "actual_dependency_ratio": act_dep.dependency_ratio_total,
        "predicted_dependency_ratio": pred_dep.dependency_ratio_total,
        "dependency_ratio_abs_err_pp": abs(
            pred_dep.dependency_ratio_total - act_dep.dependency_ratio_total
        ),
    }


def _match_shocks(
    iso3: str,
    origin_year: int,
    target_year: int,
    shocks: Sequence[KnownShockSpec],
) -> tuple[str, ...]:
    matched: list[str] = []
    for shock in shocks:
        if shock.scope not in ("global", iso3):
            continue
        if any(origin_year < yr <= target_year for yr in shock.years):
            matched.append(shock.id)
    return tuple(matched)


def _summarize_mode(
    mode: BacktestMode,
    results: Sequence[BacktestCountryOriginResult],
    origins: Sequence[int],
    horizon_years: int,
    worst_table_size: int,
) -> BacktestModeSummary:
    if not results:
        raise InsufficientDataError(f"No country-origins were evaluated for backtest mode '{mode}'")

    apes = np.array([r.total_pop_ape_pct for r in results], dtype=np.float64)
    abs_errs = np.array([r.total_pop_abs_err_persons for r in results], dtype=np.float64)
    med_errs = np.array([r.median_age_abs_err_years for r in results], dtype=np.float64)
    dep_errs = np.array([r.dependency_ratio_abs_err_pp for r in results], dtype=np.float64)

    by_origin: list[BacktestModeOriginSummary] = []
    for orig in origins:
        subset = [r for r in results if r.origin_year == orig]
        if not subset:
            continue
        sub_apes = np.array([r.total_pop_ape_pct for r in subset], dtype=np.float64)
        sub_abs = np.array([r.total_pop_abs_err_persons for r in subset], dtype=np.float64)
        sub_med = np.array([r.median_age_abs_err_years for r in subset], dtype=np.float64)
        sub_dep = np.array([r.dependency_ratio_abs_err_pp for r in subset], dtype=np.float64)
        by_origin.append(
            BacktestModeOriginSummary(
                origin_year=orig,
                target_year=orig + horizon_years,
                n_countries=len(subset),
                total_pop_mape_pct=float(np.mean(sub_apes)),
                total_pop_median_ape_pct=float(np.median(sub_apes)),
                total_pop_mae_persons=float(np.mean(sub_abs)),
                median_age_mae_years=float(np.mean(sub_med)),
                dependency_ratio_mae_pp=float(np.mean(sub_dep)),
            )
        )

    worst = tuple(
        sorted(results, key=lambda r: r.total_pop_ape_pct, reverse=True)[:worst_table_size]
    )

    unflagged = [r for r in results if not r.flagged_shocks]
    n_excluded = len(results) - len(unflagged)
    if unflagged:
        uf_apes = np.array([r.total_pop_ape_pct for r in unflagged], dtype=np.float64)
        uf_med = np.array([r.median_age_abs_err_years for r in unflagged], dtype=np.float64)
        uf_dep = np.array([r.dependency_ratio_abs_err_pp for r in unflagged], dtype=np.float64)
        sensitivity = SensitivityExcludingShocks(
            n_excluded=n_excluded,
            n_remaining=len(unflagged),
            total_pop_mape_pct=float(np.mean(uf_apes)),
            total_pop_median_ape_pct=float(np.median(uf_apes)),
            median_age_mae_years=float(np.mean(uf_med)),
            dependency_ratio_mae_pp=float(np.mean(uf_dep)),
        )
    else:
        sensitivity = SensitivityExcludingShocks(n_excluded=n_excluded, n_remaining=0)

    return BacktestModeSummary(
        mode=mode,
        n_country_origins=len(results),
        n_countries=len({r.iso3 for r in results}),
        total_pop_mape_pct=float(np.mean(apes)),
        total_pop_median_ape_pct=float(np.median(apes)),
        total_pop_mae_persons=float(np.mean(abs_errs)),
        median_age_mae_years=float(np.mean(med_errs)),
        dependency_ratio_mae_pp=float(np.mean(dep_errs)),
        by_origin=tuple(by_origin),
        worst_errors=worst,
        sensitivity_excluding_flagged_shocks=sensitivity,
    )


def _derive_year_s_birth(
    surv_m: FloatArray,
    surv_f: FloatArray,
    ind_year: dict[str, float],
) -> tuple[float, float]:
    e0_m = ind_year.get("life_expectancy_male")
    e0_f = ind_year.get("life_expectancy_female")
    e0_b = ind_year.get("life_expectancy_both")
    imr = ind_year.get("infant_mortality_per_1000")
    if e0_m is not None and e0_f is not None:
        return derive_s_birth_from_e0(surv_m, e0_m), derive_s_birth_from_e0(surv_f, e0_f)
    if e0_b is not None:
        return (
            derive_s_birth_from_e0(surv_m, e0_m if e0_m is not None else e0_b),
            derive_s_birth_from_e0(surv_f, e0_f if e0_f is not None else e0_b),
        )
    return (
        derive_s_birth_from_e0(surv_m, None, fallback_imr_per_1000=imr),
        derive_s_birth_from_e0(surv_f, None, fallback_imr_per_1000=imr),
    )


def _default_benchmark_state(n_ages: int = 101) -> CohortState:
    """Build a deterministic 101-age state for pure offline NFR-01 latency benchmarking."""
    ages = np.arange(n_ages, dtype=np.float64)
    # Realistic smooth mortality hazard (Gompertz-Makeham style)
    mu = 0.0005 + 0.00004 * np.exp(0.088 * ages)
    p_x = np.exp(-mu)
    surv = np.empty(n_ages, dtype=np.float64)
    surv[:-2] = np.clip(p_x[:-2], 0.0, 0.9999)
    closure = float(np.clip(p_x[-1] * 0.72, 0.0, 0.99))
    surv[-2] = closure
    surv[-1] = closure

    pop_sex = np.exp(-0.02 * ages) * 1_000_000.0
    asfr = np.zeros(n_ages, dtype=np.float64)
    asfr[15:50] = 3_400.0 / 35.0
    mig_m, mig_f = build_migration_vectors(-50_000.0)
    return CohortState(
        pop_male=pop_sex.copy(),
        pop_female=pop_sex.copy(),
        asfr_per_1000=asfr,
        survival_male=surv.copy(),
        survival_female=np.clip(surv * 1.001, 0.0, 0.9999),
        s_birth_male=0.965,
        s_birth_female=0.972,
        srb_males_per_100_females=105.0,
        net_migration_male=mig_m,
        net_migration_female=mig_f,
    )


def benchmark_simulation_latency(
    state: CohortState | None = None,
    *,
    horizon_years: int = 50,
    n_runs: int = 30,
    warmup_runs: int = 3,
    params: ScenarioParams | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> LatencyBenchmarkSummary:
    """Measure 1 country x 50y full run_cohort_scenario() latency with active scenario shifts."""
    if n_runs <= 0:
        raise InputOutOfBoundsError(f"n_runs must be > 0, got {n_runs}")
    if warmup_runs < 0:
        raise InputOutOfBoundsError(f"warmup_runs must be >= 0, got {warmup_runs}")

    cfg = modeling_cfg or load_modeling_config()
    bench_state = state or _default_benchmark_state(cfg.cohort_simulator.age_max + 1)
    bench_params = params or ScenarioParams(
        horizon_years=horizon_years,
        tfr_target=2.1,
        tfr_convergence_years=15,
        life_expectancy_delta_years=3.0,
        mortality_convergence_years=15,
        migration_multiplier=1.1,
        annual_migration_shock_persons=-10_000.0,
    )

    for _ in range(warmup_runs):
        run_cohort_scenario(
            bench_state,
            bench_params,
            origin_year=2023,
            baseline_net_migration_total=-50_000.0,
            modeling_cfg=cfg,
        )

    gc.collect()
    elapsed_ms = np.empty(n_runs, dtype=np.float64)
    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(n_runs):
            t_start = time.perf_counter()
            run_cohort_scenario(
                bench_state,
                bench_params,
                origin_year=2023,
                baseline_net_migration_total=-50_000.0,
                modeling_cfg=cfg,
            )
            elapsed_ms[i] = (time.perf_counter() - t_start) * 1000.0
    finally:
        if was_gc_enabled:
            gc.enable()

    p50 = float(np.percentile(elapsed_ms, 50))
    p95 = float(np.percentile(elapsed_ms, 95))
    max_val = float(np.max(elapsed_ms))

    perf = cfg.performance
    return LatencyBenchmarkSummary(
        horizon_years=bench_params.horizon_years,
        n_runs=n_runs,
        warmup_runs=warmup_runs,
        active_tfr_target=bench_params.tfr_target,
        active_e0_delta_years=bench_params.life_expectancy_delta_years,
        p50_ms=round(p50, 3),
        p95_ms=round(p95, 3),
        max_ms=round(max_val, 3),
        design_target_ms=perf.sim_latency_design_ms,
        slo_p95_ms=perf.sim_latency_p95_slo_ms,
        ci_guard_ms=perf.sim_latency_ci_guard_ms,
        passes_slo=p95 < float(perf.sim_latency_p95_slo_ms),
        passes_ci_guard=p95 < float(perf.sim_latency_ci_guard_ms),
    )


def run_simulator_backtest(
    store: PopIntelStore,
    *,
    origins: Sequence[int] | None = None,
    horizon_years: int | None = None,
    iso3_codes: Sequence[str] | None = None,
    sovereign_only: bool = True,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
    output_path: Path | None = None,
    include_latency_benchmark: bool = True,
    modeling_cfg: ModelingConfig | None = None,
) -> SimulatorBacktestReport:
    """Run 10-year historical backtest in oracle_rates and frozen_rates modes (FORE-04)."""
    t0 = time.perf_counter()
    cfg = modeling_cfg or load_modeling_config()
    cutoff = cfg.temporal_protocol.hard_observed_cutoff_year
    sim_cfg = cfg.cohort_simulator

    orig_tuple = (
        tuple(int(y) for y in origins)
        if origins is not None
        else sim_cfg.backtest_validation_origins
    )
    horizon = sim_cfg.backtest_horizon_years if horizon_years is None else int(horizon_years)

    if not orig_tuple:
        raise InvalidYearRangeError("At least one backtest origin year is required")
    if horizon <= 0:
        raise InvalidYearRangeError(f"horizon_years must be > 0, got {horizon}")

    # Hard <= 2023 observed cutoff guard BEFORE touching DuckDB.
    for orig in orig_tuple:
        if orig + horizon > cutoff:
            raise ProjectedDataForbiddenError(
                f"Backtest origin {orig} + horizon {horizon} = {orig + horizon} exceeds "
                f"hard_observed_cutoff_year ({cutoff}); projected years are forbidden in backtests."
            )

    # Resolve country universe via parameterized SQL.
    if iso3_codes is not None:
        cleaned_iso3 = [c.strip().upper() for c in iso3_codes]
        if not cleaned_iso3:
            raise InputOutOfBoundsError("iso3_codes must be non-empty when supplied")
        ph = ", ".join("?" for _ in cleaned_iso3)
        c_rows = store.execute(
            f"SELECT iso3, country_name FROM countries WHERE iso3 IN ({ph}) ORDER BY iso3",
            cleaned_iso3,
        ).fetchall()
    elif sovereign_only:
        c_rows = store.execute(
            "SELECT iso3, country_name FROM countries "
            "WHERE is_sovereign_entity = TRUE ORDER BY iso3"
        ).fetchall()
    else:
        c_rows = store.execute("SELECT iso3, country_name FROM countries ORDER BY iso3").fetchall()

    if not c_rows:
        raise InsufficientDataError("No eligible countries found in store for backtest")

    country_names = {str(r[0]): str(r[1]) for r in c_rows}
    target_iso3 = list(country_names.keys())

    min_origin = min(orig_tuple)
    max_target = max(orig_tuple) + horizon
    mig_win_len = sim_cfg.migration_baseline_window_years
    min_demo_year = max(1950, min_origin - (mig_win_len - 1))

    n_ages = sim_cfg.age_max + 1
    iso_ph = ", ".join("?" for _ in target_iso3)

    # Bulk query 1: observed/estimated single-year cohorts (<= cutoff).
    cohort_cols = store.execute(
        f"""
        SELECT iso3, year, age_year, sex, population, asfr_per_1000, survival_ratio
        FROM country_age_sex_cohorts
        WHERE iso3 IN ({iso_ph})
          AND year BETWEEN ? AND ?
          AND year <= ?
          AND observation_type IN ('observed', 'estimated')
          AND source_id = ?
          AND variant = ?
        """,
        [*target_iso3, min_origin, max_target, cutoff, source_id, variant],
    ).fetchnumpy()

    # Pack cohort arrays into (iso3, year) -> dict of numpy arrays (zero per-country SQL overhead).
    cohorts_by_key: dict[tuple[str, int], dict[str, FloatArray]] = {}
    c_iso_arr = cohort_cols["iso3"]
    c_yr_arr = cohort_cols["year"]
    c_age_arr = cohort_cols["age_year"]
    c_sex_arr = cohort_cols["sex"]
    c_pop_arr = np.ma.filled(cohort_cols["population"], np.nan).astype(np.float64)
    c_asfr_arr = np.ma.filled(cohort_cols["asfr_per_1000"], np.nan).astype(np.float64)
    c_surv_arr = np.ma.filled(cohort_cols["survival_ratio"], np.nan).astype(np.float64)
    c_counts: dict[tuple[str, int], int] = {}

    for i in range(len(c_iso_arr)):
        key = (str(c_iso_arr[i]), int(c_yr_arr[i]))
        bucket = cohorts_by_key.get(key)
        if bucket is None:
            bucket = {
                "pop_m": np.zeros(n_ages, dtype=np.float64),
                "pop_f": np.zeros(n_ages, dtype=np.float64),
                "asfr": np.zeros(n_ages, dtype=np.float64),
                "surv_m": np.full(n_ages, np.nan, dtype=np.float64),
                "surv_f": np.full(n_ages, np.nan, dtype=np.float64),
            }
            cohorts_by_key[key] = bucket
            c_counts[key] = 0
        c_counts[key] += 1
        age = int(c_age_arr[i])
        sex = str(c_sex_arr[i])
        pop_v = float(c_pop_arr[i])
        asfr_v = float(c_asfr_arr[i])
        surv_v = float(c_surv_arr[i])
        if sex == "M":
            bucket["pop_m"][age] = pop_v
            if not np.isnan(surv_v):
                bucket["surv_m"][age] = surv_v
        elif sex == "F":
            bucket["pop_f"][age] = pop_v
            if not np.isnan(asfr_v):
                bucket["asfr"][age] = asfr_v
            if not np.isnan(surv_v):
                bucket["surv_f"][age] = surv_v

    # Bulk query 2: observed/estimated demographic indicators (<= cutoff).
    demo_rows = store.execute(
        f"""
        SELECT iso3, year, indicator_id, value
        FROM country_demographics
        WHERE iso3 IN ({iso_ph})
          AND year BETWEEN ? AND ?
          AND year <= ?
          AND observation_type IN ('observed', 'estimated')
          AND source_id = ?
          AND variant = ?
          AND indicator_id IN (
              'life_expectancy_male',
              'life_expectancy_female',
              'life_expectancy_both',
              'infant_mortality_per_1000',
              'srb',
              'net_migrants'
          )
          AND value IS NOT NULL
        """,
        [*target_iso3, min_demo_year, max_target, cutoff, source_id, variant],
    ).fetchall()

    demo_by_key: dict[tuple[str, int], dict[str, float]] = {}
    for iso3_v, yr_v, ind_v, val_v in demo_rows:
        dkey = (str(iso3_v), int(yr_v))
        demo_by_key.setdefault(dkey, {})[str(ind_v)] = float(val_v)

    # Unit age-sex migration weight vectors (multiplied by annual total net migrants).
    unit_mig_m, unit_mig_f = build_migration_vectors(1.0, modeling_cfg=cfg)
    default_srb = float(sim_cfg.sex_ratio_at_birth_default) * 100.0
    shocks = cfg.evaluation.known_shocks

    oracle_results: list[BacktestCountryOriginResult] = []
    frozen_results: list[BacktestCountryOriginResult] = []
    skipped: list[SkippedCountryOrigin] = []

    for iso3 in target_iso3:
        cname = country_names[iso3]
        for orig in orig_tuple:
            target = orig + horizon
            orig_key = (iso3, orig)
            tgt_key = (iso3, target)

            if c_counts.get(orig_key, 0) != 2 * n_ages or c_counts.get(tgt_key, 0) != 2 * n_ages:
                skipped.append(
                    SkippedCountryOrigin(
                        iso3=iso3,
                        origin_year=orig,
                        mode="both",
                        reason=f"Missing complete cohorts at origin={orig} or target={target}",
                    )
                )
                continue

            orig_coh = cohorts_by_key[orig_key]
            tgt_coh = cohorts_by_key[tgt_key]
            if bool(np.any(np.isnan(orig_coh["surv_m"]))) or bool(
                np.any(np.isnan(orig_coh["surv_f"]))
            ):
                skipped.append(
                    SkippedCountryOrigin(
                        iso3=iso3,
                        origin_year=orig,
                        mode="both",
                        reason=f"Missing survival_ratio at origin={orig}",
                    )
                )
                continue

            orig_ind = demo_by_key.get(orig_key, {})
            try:
                sb_m0, sb_f0 = _derive_year_s_birth(
                    orig_coh["surv_m"], orig_coh["surv_f"], orig_ind
                )
            except (InsufficientDataError, InputOutOfBoundsError) as exc:
                skipped.append(
                    SkippedCountryOrigin(
                        iso3=iso3,
                        origin_year=orig,
                        mode="both",
                        reason=f"Cannot derive origin s_birth: {exc}",
                    )
                )
                continue

            srb0 = orig_ind.get("srb", default_srb) if sim_cfg.use_country_srb else default_srb
            if srb0 <= 0.0:
                srb0 = default_srb

            # Frozen-rates trailing 5-year migration mean strictly <= orig (zero future leakage).
            w_start = max(1950, orig - (mig_win_len - 1))
            mig_samples = [
                demo_by_key[(iso3, y)]["net_migrants"]
                for y in range(w_start, orig + 1)
                if (iso3, y) in demo_by_key and "net_migrants" in demo_by_key[(iso3, y)]
            ]
            frozen_mig_total = float(np.mean(mig_samples)) if mig_samples else 0.0

            orig_state = CohortState(
                pop_male=orig_coh["pop_m"],
                pop_female=orig_coh["pop_f"],
                asfr_per_1000=orig_coh["asfr"],
                survival_male=orig_coh["surv_m"],
                survival_female=orig_coh["surv_f"],
                s_birth_male=sb_m0,
                s_birth_female=sb_f0,
                srb_males_per_100_females=srb0,
                net_migration_male=unit_mig_m * frozen_mig_total,
                net_migration_female=unit_mig_f * frozen_mig_total,
            )

            flagged = _match_shocks(iso3, orig, target, shocks)

            # 1. frozen_rates mode (origin rates constant; IS the ML demographic_momentum_baseline)
            frozen_proj = project_cohorts(orig_state, horizon)
            f_metrics = compute_backtest_point_metrics(
                frozen_proj.pop_male_by_year[-1],
                frozen_proj.pop_female_by_year[-1],
                tgt_coh["pop_m"],
                tgt_coh["pop_f"],
            )
            frozen_results.append(
                BacktestCountryOriginResult(
                    iso3=iso3,
                    country_name=cname,
                    origin_year=orig,
                    target_year=target,
                    clamped_deficit_total=frozen_proj.total_clamped_deficit,
                    flagged_shocks=flagged,
                    **f_metrics,
                )
            )

            # 2. oracle_rates mode (actual UN estimated rates & net migration every year t)
            oracle_schedules: list[StepRates] = []
            oracle_missing_reason: str | None = None
            for yr in range(orig, target):
                ykey = (iso3, yr)
                if c_counts.get(ykey, 0) != 2 * n_ages:
                    oracle_missing_reason = f"Missing cohorts in intermediate year {yr}"
                    break
                ycoh = cohorts_by_key[ykey]
                if bool(np.any(np.isnan(ycoh["surv_m"]))) or bool(np.any(np.isnan(ycoh["surv_f"]))):
                    oracle_missing_reason = f"Missing survival_ratio in year {yr}"
                    break
                yind = demo_by_key.get(ykey, {})
                try:
                    sb_mt, sb_ft = _derive_year_s_birth(ycoh["surv_m"], ycoh["surv_f"], yind)
                except (InsufficientDataError, InputOutOfBoundsError) as exc:
                    oracle_missing_reason = f"Cannot derive s_birth in year {yr}: {exc}"
                    break
                srb_t = yind.get("srb", default_srb) if sim_cfg.use_country_srb else default_srb
                if srb_t <= 0.0:
                    srb_t = default_srb
                mig_t = yind.get("net_migrants", 0.0)
                oracle_schedules.append(
                    StepRates(
                        asfr_per_1000=ycoh["asfr"],
                        survival_male=ycoh["surv_m"],
                        survival_female=ycoh["surv_f"],
                        s_birth_male=sb_mt,
                        s_birth_female=sb_ft,
                        srb_males_per_100_females=srb_t,
                        net_migration_male=unit_mig_m * mig_t,
                        net_migration_female=unit_mig_f * mig_t,
                    )
                )

            if oracle_missing_reason is not None:
                skipped.append(
                    SkippedCountryOrigin(
                        iso3=iso3,
                        origin_year=orig,
                        mode="oracle_rates",
                        reason=oracle_missing_reason,
                    )
                )
                continue

            oracle_proj = project_cohorts(orig_state, horizon, step_schedules=oracle_schedules)
            o_metrics = compute_backtest_point_metrics(
                oracle_proj.pop_male_by_year[-1],
                oracle_proj.pop_female_by_year[-1],
                tgt_coh["pop_m"],
                tgt_coh["pop_f"],
            )
            oracle_results.append(
                BacktestCountryOriginResult(
                    iso3=iso3,
                    country_name=cname,
                    origin_year=orig,
                    target_year=target,
                    clamped_deficit_total=oracle_proj.total_clamped_deficit,
                    flagged_shocks=flagged,
                    **o_metrics,
                )
            )

    worst_n = cfg.evaluation.worst_error_table_size
    oracle_summary = _summarize_mode("oracle_rates", oracle_results, orig_tuple, horizon, worst_n)
    frozen_summary = _summarize_mode("frozen_rates", frozen_results, orig_tuple, horizon, worst_n)

    tripwire_threshold = float(sim_cfg.oracle_mode_max_mape_total_pop_pct)
    tripwire = OracleTripwireEvaluation(
        threshold_mape_pct=tripwire_threshold,
        measured_mape_pct=oracle_summary.total_pop_mape_pct,
        passed=oracle_summary.total_pop_mape_pct <= tripwire_threshold,
    )

    latency_bench = (
        benchmark_simulation_latency(modeling_cfg=cfg) if include_latency_benchmark else None
    )

    report = SimulatorBacktestReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        wall_seconds=round(time.perf_counter() - t0, 3),
        hard_observed_cutoff_year=cutoff,
        origins=orig_tuple,
        horizon_years=horizon,
        sovereign_only=sovereign_only,
        source_id=source_id,
        variant=variant,
        oracle_tripwire=tripwire,
        oracle_rates=oracle_summary,
        frozen_rates=frozen_summary,
        latency_benchmark=latency_bench,
        skipped_country_origins=tuple(skipped),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)

    return report
