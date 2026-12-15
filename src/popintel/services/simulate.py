"""Shared cohort-component simulation and momentum service (T3.1 / ADR-019)."""

from __future__ import annotations

import numpy as np

from popintel.analytics.accounting import (
    compute_annualized_growth_pct,
    compute_dependency_ratios,
)
from popintel.db.store import PopIntelStore
from popintel.models import (
    DividendWindowSummary,
    Envelope,
    MomentumDecompositionSummary,
    PyramidSnapshot,
    SimulateCohortData,
    SimulateCohortRequest,
    SimulatedYearPoint,
)
from popintel.services.catalog import build_provenance
from popintel.services.profiles import aggregate_pyramid_5y
from popintel.simulation.backtest import compute_median_age_from_cohorts
from popintel.simulation.leslie import (
    ScenarioParams,
    load_origin_cohort_state,
    run_cohort_scenario,
)
from popintel.simulation.momentum import decompose_demographic_momentum


def _select_snapshot_offsets(horizon_years: int) -> tuple[int, ...]:
    """Deduplicated sorted pyramid snapshot offsets safe for short and long horizons."""
    candidates = {0, horizon_years}
    if horizon_years >= 15:
        candidates.add(15)
    if horizon_years >= 30:
        candidates.add(30)
    return tuple(sorted(off for off in candidates if 0 <= off <= horizon_years))


def _share_pct(part: float, total: float) -> float | None:
    if abs(total) < 1e-9:
        return None
    return 100.0 * (part / total)


def simulate_cohort(
    store: PopIntelStore,
    request: SimulateCohortRequest,
    *,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
) -> Envelope[SimulateCohortData]:
    """Execute a bounded Leslie cohort simulation + optional 3-run momentum decomposition."""
    params = ScenarioParams(
        horizon_years=request.horizon_years,
        tfr_target=request.tfr_target,
        tfr_convergence_years=request.tfr_convergence_years,
        life_expectancy_delta_years=request.life_expectancy_delta_years,
        mortality_convergence_years=request.mortality_convergence_years,
        migration_multiplier=request.migration_multiplier,
        annual_migration_shock_persons=request.annual_migration_shock,
    )

    origin = load_origin_cohort_state(
        store,
        request.iso3,
        request.origin_year,
        source_id=source_id,
        variant=variant,
    )

    momentum_summary: MomentumDecompositionSummary | None = None
    dividend_summary: DividendWindowSummary | None = None

    if request.include_momentum_decomposition:
        decomp = decompose_demographic_momentum(
            origin.state,
            params,
            origin_year=origin.origin_year,
            baseline_net_migration_total=origin.baseline_net_migration_total,
            nrr_origin=origin.nrr_origin,
            migration_window_years=origin.migration_window_years,
            origin_observation_type=origin.origin_observation_type,
            srb_source=origin.srb_source,
            s_birth_method=origin.s_birth_method,
        )
        scenario_res = decomp.run_b
        assumptions = decomp.assumptions
        momentum_summary = MomentumDecompositionSummary(
            momentum_contribution=decomp.age_structure_momentum,
            fertility_above_replacement_contribution=decomp.fertility_above_replacement,
            migration_contribution=decomp.net_migration_contribution,
            total_change=decomp.total_change,
            momentum_share_pct=_share_pct(decomp.age_structure_momentum, decomp.total_change),
            fertility_share_pct=_share_pct(decomp.fertility_above_replacement, decomp.total_change),
            migration_share_pct=_share_pct(decomp.net_migration_contribution, decomp.total_change),
            reconciliation_error=decomp.reconciliation_error,
            replacement_tfr_used=decomp.replacement_tfr_used,
            replacement_tfr_source=decomp.replacement_tfr_source,
        )
        dw = decomp.dividend_window
        dividend_summary = DividendWindowSummary(
            status=dw.status,
            first_year=dw.first_year,
            last_year=dw.last_year,
            duration_years=dw.duration_years,
            peak_year=dw.peak_year,
            peak_working_age_share=dw.peak_working_age_share_pct,
            min_dependency_ratio=dw.min_dependency_ratio_total,
        )
    else:
        scenario_res = run_cohort_scenario(
            origin.state,
            params,
            origin_year=origin.origin_year,
            baseline_net_migration_total=origin.baseline_net_migration_total,
            migration_window_years=origin.migration_window_years,
            origin_observation_type=origin.origin_observation_type,
            srb_source=origin.srb_source,
            s_birth_method=origin.s_birth_method,
        )
        assumptions = scenario_res.assumptions

    proj = scenario_res.projection
    pop_m_hist = proj.pop_male_by_year
    pop_f_hist = proj.pop_female_by_year
    years = scenario_res.years

    origin_obs_literal = (
        origin.origin_observation_type
        if origin.origin_observation_type in ("observed", "estimated", "projected")
        else "estimated"
    )

    trajectory: list[SimulatedYearPoint] = []
    for idx, yr in enumerate(years):
        tot_age = pop_m_hist[idx] + pop_f_hist[idx]
        tot_pop = float(np.sum(tot_age))
        med_age = compute_median_age_from_cohorts(tot_age)
        dep = compute_dependency_ratios(
            float(np.sum(tot_age[:15])),
            float(np.sum(tot_age[15:65])),
            float(np.sum(tot_age[65:])),
        )
        if idx == 0:
            trajectory.append(
                SimulatedYearPoint(
                    year=yr,
                    observation_type=origin_obs_literal,
                    total_population=tot_pop,
                    births=None,
                    deaths=None,
                    net_migration=None,
                    median_age=med_age,
                    working_age_share=dep.age_15_64_pct,
                    dependency_ratio=dep.dependency_ratio_total,
                )
            )
        else:
            step = proj.steps[idx - 1]
            trajectory.append(
                SimulatedYearPoint(
                    year=yr,
                    observation_type="simulated",
                    total_population=tot_pop,
                    births=step.births_total,
                    deaths=step.deaths_total,
                    net_migration=step.net_migration_applied,
                    median_age=med_age,
                    working_age_share=dep.age_15_64_pct,
                    dependency_ratio=dep.dependency_ratio_total,
                )
            )

    snapshots = tuple(
        PyramidSnapshot(
            year=years[off],
            offset_years=off,
            observation_type=origin_obs_literal if off == 0 else "simulated",
            buckets=aggregate_pyramid_5y(pop_m_hist[off], pop_f_hist[off]),
        )
        for off in _select_snapshot_offsets(request.horizon_years)
    )

    pop_origin = float(proj.total_population_by_year[0])
    pop_target = float(proj.total_population_by_year[-1])
    abs_change = pop_target - pop_origin
    total_pct = 100.0 * abs_change / pop_origin
    ann_growth = compute_annualized_growth_pct(pop_origin, pop_target, request.horizon_years)

    data = SimulateCohortData(
        iso3=origin.iso3,
        country_name=origin.country_name,
        origin_year=origin.origin_year,
        target_year=years[-1],
        horizon_years=request.horizon_years,
        pop_origin=pop_origin,
        pop_target=pop_target,
        absolute_change_persons=abs_change,
        total_pct_change=total_pct,
        annualized_growth_pct=ann_growth,
        tfr_start=scenario_res.tfr_path[0],
        tfr_end=scenario_res.tfr_path[-1],
        trajectory=tuple(trajectory),
        pyramid_snapshots=snapshots,
        momentum_decomposition=momentum_summary,
        dividend_window=dividend_summary,
        total_clamped_deficit=proj.total_clamped_deficit,
        assumptions=assumptions,
    )

    provenance = build_provenance(
        store,
        source_ids=(source_id, "leslie_cohort_sim"),
        year_range=(origin.origin_year, years[-1]),
        observation_types=(origin_obs_literal, "simulated"),
    )
    return Envelope(data=data, provenance=provenance)
