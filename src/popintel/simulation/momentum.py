"""Exact 3-run Demographic Momentum Decomposition and Dividend Window (T2.3 / FORE-02, FORE-03).

Implements docs/TRD.md §4.7-§4.9:
  - Country-specific replacement TFR: TFR_repl = TFR_0 / NRR_0 (from UN NRR or the country's
    own female survival schedule, falling back to configs/modeling.yaml replacement_tfr.fallback).
  - Exact telescoping decomposition over three Leslie projections with identical mortality:
      P_B(H) - P_0 = [P_M(H) - P_0]          (age-structure momentum)
                   + [P_B0(H) - P_M(H)]      (fertility above/below replacement)
                   + [P_B(H) - P_B0(H)]      (net migration)
  - Demographic Dividend Window:
      {t : w(t) >= w* - peak_tolerance_pp AND DR_total(t) < max_total_dependency_ratio}
    with empty windows reported as status='none' (never an error) and duration_years = len(window).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from popintel.analytics.accounting import compute_dependency_ratios
from popintel.config import (
    ModelingConfig,
    SourcesConfig,
    load_modeling_config,
    load_sources_config,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import InputOutOfBoundsError
from popintel.simulation.leslie import (
    CohortState,
    FloatArray,
    ScenarioParams,
    ScenarioResult,
    load_origin_cohort_state,
    run_cohort_scenario,
)

ReplacementTfrSource = Literal["un_nrr", "life_table_nrr", "config_fallback"]
DividendWindowStatus = Literal["active", "none"]


@dataclass(frozen=True, slots=True)
class ReplacementTfrEstimate:
    """Country-specific replacement TFR (NRR = 1) with provenance of the NRR source."""

    replacement_tfr_used: float
    nrr_used: float | None
    source: ReplacementTfrSource


@dataclass(frozen=True, slots=True)
class AnnualMomentumPoint:
    """Exact additive momentum decomposition at a single projection year."""

    year: int
    pop_baseline: float
    pop_no_migration: float
    pop_instant_replacement: float
    total_change: float
    age_structure_momentum: float
    fertility_above_replacement: float
    net_migration_contribution: float
    reconciliation_error: float


@dataclass(frozen=True, slots=True)
class DividendWindowResult:
    """Demographic dividend window summary (FORE-03 / docs/TRD.md §4.9)."""

    status: DividendWindowStatus
    first_year: int | None
    last_year: int | None
    duration_years: int
    window_years: tuple[int, ...]
    peak_year: int
    peak_working_age_share_pct: float
    min_dependency_ratio_total: float
    years: tuple[int, ...]
    working_age_share_pct_by_year: tuple[float, ...]
    dependency_ratio_total_by_year: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MomentumDecompositionResult:
    """Complete 3-run additive demographic momentum decomposition plus dividend window."""

    origin_year: int
    horizon_years: int
    years: tuple[int, ...]
    pop_origin: float
    pop_horizon_baseline: float
    total_change: float
    age_structure_momentum: float
    fertility_above_replacement: float
    net_migration_contribution: float
    reconciliation_error: float
    replacement_tfr_used: float
    replacement_tfr_source: ReplacementTfrSource
    annual_decomposition: tuple[AnnualMomentumPoint, ...]
    dividend_window: DividendWindowResult
    run_b: ScenarioResult
    run_b0: ScenarioResult
    run_m: ScenarioResult
    assumptions: tuple[str, ...]


def compute_life_table_nrr(
    asfr_per_1000: FloatArray,
    survival_female: FloatArray,
    s_birth_female: float,
    srb_males_per_100_females: float,
) -> float:
    """Compute Net Reproduction Rate (daughters per woman) from female stock survival + ASFR."""
    asfr = np.asarray(asfr_per_1000, dtype=np.float64)
    surv_f = np.asarray(survival_female, dtype=np.float64)
    if asfr.ndim != 1 or surv_f.ndim != 1 or asfr.shape[0] != surv_f.shape[0] or asfr.shape[0] < 3:
        raise InputOutOfBoundsError("asfr_per_1000 and survival_female must be 1D arrays (len>=3)")

    n_ages = asfr.shape[0]
    top = n_ages - 1

    # Rebuild radix-1 person-years L_x^F: L_0 = S_birth, L_x = L_{x-1} * S(x-1) for x <= top - 1
    big_l_f = np.empty(n_ages, dtype=np.float64)
    big_l_f[0] = float(s_birth_female)
    if top > 1:
        big_l_f[1:top] = float(s_birth_female) * np.cumprod(surv_f[: top - 1])
    big_l_f[top] = 0.0

    female_birth_share = 100.0 / (100.0 + float(srb_males_per_100_females))
    return float(np.dot(asfr[1:top] * 1e-3, big_l_f[1:top]) * female_birth_share)


def compute_replacement_tfr(
    state: CohortState,
    *,
    nrr_origin: float | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> ReplacementTfrEstimate:
    """Compute country-specific replacement TFR (NRR=1) per docs/TRD.md §4.7."""
    cfg = modeling_cfg or load_modeling_config()
    fallback = float(cfg.cohort_simulator.replacement_tfr.fallback)
    tfr_0 = float(np.sum(state.asfr_per_1000) / 1000.0)

    if not math.isfinite(tfr_0) or tfr_0 <= 0.0:
        return ReplacementTfrEstimate(
            replacement_tfr_used=fallback,
            nrr_used=None,
            source="config_fallback",
        )

    if nrr_origin is not None and math.isfinite(nrr_origin) and nrr_origin > 0.0:
        return ReplacementTfrEstimate(
            replacement_tfr_used=float(tfr_0 / float(nrr_origin)),
            nrr_used=float(nrr_origin),
            source="un_nrr",
        )

    nrr_lt = compute_life_table_nrr(
        state.asfr_per_1000,
        state.survival_female,
        state.s_birth_female,
        state.srb_males_per_100_females,
    )
    if math.isfinite(nrr_lt) and nrr_lt > 0.0:
        return ReplacementTfrEstimate(
            replacement_tfr_used=float(tfr_0 / nrr_lt),
            nrr_used=nrr_lt,
            source="life_table_nrr",
        )

    return ReplacementTfrEstimate(
        replacement_tfr_used=fallback,
        nrr_used=None,
        source="config_fallback",
    )


def compute_dividend_window(
    pop_male_by_year: FloatArray,
    pop_female_by_year: FloatArray,
    years: Sequence[int],
    *,
    modeling_cfg: ModelingConfig | None = None,
) -> DividendWindowResult:
    """Compute Demographic Dividend Window per docs/TRD.md §4.9 and configs/modeling.yaml.

    Qualifying years satisfy BOTH:
      - working_age_share(t) >= peak_working_age_share - peak_tolerance_pp (1.0 pp)
      - dependency_ratio_total(t) < max_total_dependency_ratio (strict < 60.0)

    An empty qualifying set returns status='none' (never an error).
    duration_years equals len(window_years) so non-contiguous windows are never overstated.
    """
    pop_m = np.asarray(pop_male_by_year, dtype=np.float64)
    pop_f = np.asarray(pop_female_by_year, dtype=np.float64)
    if pop_m.ndim != 2 or pop_f.ndim != 2 or pop_m.shape != pop_f.shape:
        raise InputOutOfBoundsError(
            "Expected matching 2D cohort arrays (years x ages), "
            f"got {pop_m.shape} and {pop_f.shape}"
        )
    if pop_m.shape[0] != len(years) or len(years) == 0:
        raise InputOutOfBoundsError(
            f"years length ({len(years)}) must be non-empty and match rows ({pop_m.shape[0]})"
        )
    if pop_m.shape[1] < 66:
        raise InputOutOfBoundsError(
            f"Dividend window requires ages up to at least 65, got {pop_m.shape[1]} bins"
        )

    cfg = modeling_cfg or load_modeling_config()
    peak_tol = float(cfg.cohort_simulator.dividend_window.peak_tolerance_pp)
    max_dr = float(cfg.cohort_simulator.dividend_window.max_total_dependency_ratio)

    year_tuple = tuple(int(y) for y in years)
    total_by_age = pop_m + pop_f

    working_shares: list[float] = []
    dep_ratios: list[float] = []
    for idx in range(len(year_tuple)):
        row = total_by_age[idx]
        p_0_14 = float(np.sum(row[:15]))
        p_15_64 = float(np.sum(row[15:65]))
        p_65_plus = float(np.sum(row[65:]))
        dep = compute_dependency_ratios(p_0_14, p_15_64, p_65_plus)
        working_shares.append(dep.age_15_64_pct)
        dep_ratios.append(dep.dependency_ratio_total)

    peak_idx = int(np.argmax(working_shares))
    peak_year = year_tuple[peak_idx]
    peak_share = working_shares[peak_idx]
    min_dr = float(min(dep_ratios))

    qualifying = tuple(
        yr
        for yr, share, dr in zip(year_tuple, working_shares, dep_ratios, strict=True)
        if share >= (peak_share - peak_tol) and dr < max_dr
    )

    if not qualifying:
        return DividendWindowResult(
            status="none",
            first_year=None,
            last_year=None,
            duration_years=0,
            window_years=(),
            peak_year=peak_year,
            peak_working_age_share_pct=peak_share,
            min_dependency_ratio_total=min_dr,
            years=year_tuple,
            working_age_share_pct_by_year=tuple(working_shares),
            dependency_ratio_total_by_year=tuple(dep_ratios),
        )

    return DividendWindowResult(
        status="active",
        first_year=qualifying[0],
        last_year=qualifying[-1],
        duration_years=len(qualifying),
        window_years=qualifying,
        peak_year=peak_year,
        peak_working_age_share_pct=peak_share,
        min_dependency_ratio_total=min_dr,
        years=year_tuple,
        working_age_share_pct_by_year=tuple(working_shares),
        dependency_ratio_total_by_year=tuple(dep_ratios),
    )


def decompose_demographic_momentum(
    base_state: CohortState,
    params: ScenarioParams,
    *,
    origin_year: int,
    baseline_net_migration_total: float,
    nrr_origin: float | None = None,
    migration_window_years: tuple[int, int] | None = None,
    origin_observation_type: str = "estimated",
    srb_source: str = "country_year_un_srb",
    s_birth_method: str = "exact_e0_over_C(S)",
    modeling_cfg: ModelingConfig | None = None,
    sources_cfg: SourcesConfig | None = None,
) -> MomentumDecompositionResult:
    """Execute the exact 3-run additive demographic momentum decomposition (FORE-02)."""
    mod_cfg = modeling_cfg or load_modeling_config()
    src_cfg = sources_cfg or load_sources_config()

    repl_est = compute_replacement_tfr(
        base_state,
        nrr_origin=nrr_origin,
        modeling_cfg=mod_cfg,
    )

    # Run B: caller's full baseline scenario
    run_b = run_cohort_scenario(
        base_state,
        params,
        origin_year=origin_year,
        baseline_net_migration_total=baseline_net_migration_total,
        migration_window_years=migration_window_years,
        origin_observation_type=origin_observation_type,
        srb_source=srb_source,
        s_birth_method=s_birth_method,
        modeling_cfg=mod_cfg,
        sources_cfg=src_cfg,
    )

    # Run B0: identical fertility and mortality to Run B, zero net migration
    params_b0 = ScenarioParams(
        horizon_years=params.horizon_years,
        tfr_target=params.tfr_target,
        tfr_convergence_years=params.tfr_convergence_years,
        life_expectancy_delta_years=params.life_expectancy_delta_years,
        mortality_convergence_years=params.mortality_convergence_years,
        migration_multiplier=0.0,
        annual_migration_shock_persons=0.0,
    )
    run_b0 = run_cohort_scenario(
        base_state,
        params_b0,
        origin_year=origin_year,
        baseline_net_migration_total=0.0,
        migration_window_years=migration_window_years,
        origin_observation_type=origin_observation_type,
        srb_source=srb_source,
        s_birth_method=s_birth_method,
        modeling_cfg=mod_cfg,
        sources_cfg=src_cfg,
    )

    # Run M: true instantaneous replacement on step 1 (tfr_convergence_years=1 -> frac[0]=1.0),
    # zero net migration, and IDENTICAL mortality shift to Run B (TRD §4.8).
    params_m = ScenarioParams(
        horizon_years=params.horizon_years,
        tfr_target=repl_est.replacement_tfr_used,
        tfr_convergence_years=1,
        life_expectancy_delta_years=params.life_expectancy_delta_years,
        mortality_convergence_years=params.mortality_convergence_years,
        migration_multiplier=0.0,
        annual_migration_shock_persons=0.0,
    )
    run_m = run_cohort_scenario(
        base_state,
        params_m,
        origin_year=origin_year,
        baseline_net_migration_total=0.0,
        migration_window_years=migration_window_years,
        origin_observation_type=origin_observation_type,
        srb_source=srb_source,
        s_birth_method=s_birth_method,
        modeling_cfg=mod_cfg,
        sources_cfg=src_cfg,
    )

    pb_tot = run_b.projection.total_population_by_year
    pb0_tot = run_b0.projection.total_population_by_year
    pm_tot = run_m.projection.total_population_by_year
    p0 = float(pb_tot[0])

    annual_points: list[AnnualMomentumPoint] = []
    for idx, yr in enumerate(run_b.years):
        pb_val = float(pb_tot[idx])
        pb0_val = float(pb0_tot[idx])
        pm_val = float(pm_tot[idx])
        total_chg = pb_val - p0
        mom = pm_val - p0
        fert = pb0_val - pm_val
        mig = pb_val - pb0_val
        err = (mom + fert + mig) - total_chg
        annual_points.append(
            AnnualMomentumPoint(
                year=yr,
                pop_baseline=pb_val,
                pop_no_migration=pb0_val,
                pop_instant_replacement=pm_val,
                total_change=total_chg,
                age_structure_momentum=mom,
                fertility_above_replacement=fert,
                net_migration_contribution=mig,
                reconciliation_error=err,
            )
        )

    terminal = annual_points[-1]
    dividend_window = compute_dividend_window(
        run_b.projection.pop_male_by_year,
        run_b.projection.pop_female_by_year,
        run_b.years,
        modeling_cfg=mod_cfg,
    )

    assumptions = (
        *run_b.assumptions,
        f"Momentum decomposition convention (M -> B0 -> B, exact additive): "
        f"age-structure momentum = P_M - P_0, fertility above/below replacement = P_B0 - P_M, "
        f"net migration = P_B - P_B0; Run M uses instant replacement from step 1 "
        f"(replacement_tfr_used={repl_est.replacement_tfr_used:.4f}, "
        f"source={repl_est.source}) with zero migration and identical mortality to Run B.",
    )

    return MomentumDecompositionResult(
        origin_year=origin_year,
        horizon_years=params.horizon_years,
        years=run_b.years,
        pop_origin=p0,
        pop_horizon_baseline=terminal.pop_baseline,
        total_change=terminal.total_change,
        age_structure_momentum=terminal.age_structure_momentum,
        fertility_above_replacement=terminal.fertility_above_replacement,
        net_migration_contribution=terminal.net_migration_contribution,
        reconciliation_error=terminal.reconciliation_error,
        replacement_tfr_used=repl_est.replacement_tfr_used,
        replacement_tfr_source=repl_est.source,
        annual_decomposition=tuple(annual_points),
        dividend_window=dividend_window,
        run_b=run_b,
        run_b0=run_b0,
        run_m=run_m,
        assumptions=assumptions,
    )


def decompose_country_from_store(
    store: PopIntelStore,
    iso3: str,
    origin_year: int,
    params: ScenarioParams,
    *,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
    modeling_cfg: ModelingConfig | None = None,
    sources_cfg: SourcesConfig | None = None,
) -> MomentumDecompositionResult:
    """Load an origin country state from DuckDB and run the 3-run momentum decomposition."""
    origin = load_origin_cohort_state(
        store,
        iso3,
        origin_year,
        source_id=source_id,
        variant=variant,
        modeling_cfg=modeling_cfg,
    )
    return decompose_demographic_momentum(
        origin.state,
        params,
        origin_year=origin.origin_year,
        baseline_net_migration_total=origin.baseline_net_migration_total,
        nrr_origin=origin.nrr_origin,
        migration_window_years=origin.migration_window_years,
        origin_observation_type=origin.origin_observation_type,
        srb_source=origin.srb_source,
        s_birth_method=origin.s_birth_method,
        modeling_cfg=modeling_cfg,
        sources_cfg=sources_cfg,
    )
