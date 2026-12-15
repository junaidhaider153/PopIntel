"""Tests-first unit tests for demographic momentum decomposition & dividend window (T2.3)."""

from __future__ import annotations

import numpy as np
import pytest
from tests.fixtures.life_table import gompertz_makeham_table
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.db.store import PopIntelStore
from popintel.simulation.leslie import CohortState, ScenarioParams
from popintel.simulation.momentum import (
    compute_dividend_window,
    compute_life_table_nrr,
    compute_replacement_tfr,
    decompose_country_from_store,
    decompose_demographic_momentum,
)


def _make_population_state(
    *,
    age_profile: str,
    tfr: float,
    srb: float = 105.0,
) -> CohortState:
    lt = gompertz_makeham_table()
    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    closure = float(lt.t[100] / lt.t[99])
    surv[99] = closure
    surv[100] = closure

    ages = np.arange(101, dtype=np.float64)
    if age_profile == "young":
        # Youth-bulge pyramid (Pakistan-like): exponential decay with age
        weights = np.exp(-0.035 * ages) * lt.big_l
    elif age_profile == "aged":
        # Aged pyramid (Japan-like): heavy 50-80 bulge, small base
        weights = (0.35 + np.exp(-0.5 * ((ages - 62.0) / 16.0) ** 2)) * lt.big_l
    elif age_profile == "stationary":
        weights = lt.big_l.copy()
    else:
        raise ValueError(age_profile)

    pop_sex = (weights / weights.sum()) * 50_000_000.0
    asfr = np.zeros(101, dtype=np.float64)
    # Uniform single-year ASFR across ages 15..49 summing to tfr * 1000
    asfr[15:50] = (tfr * 1000.0) / 35.0
    zeros = np.zeros(101, dtype=np.float64)
    return CohortState(
        pop_male=pop_sex.copy(),
        pop_female=pop_sex.copy(),
        asfr_per_1000=asfr,
        survival_male=surv.copy(),
        survival_female=surv.copy(),
        s_birth_male=float(lt.s_birth),
        s_birth_female=float(lt.s_birth),
        srb_males_per_100_females=srb,
        net_migration_male=zeros.copy(),
        net_migration_female=zeros.copy(),
    )


def test_replacement_tfr_from_un_nrr_life_table_nrr_and_fallback() -> None:
    state = _make_population_state(age_profile="young", tfr=3.6, srb=105.0)

    # 1. Explicit UN NRR takes precedence (TRD §4.7: TFR_repl = TFR_0 / NRR_0)
    est_un = compute_replacement_tfr(state, nrr_origin=1.65)
    assert est_un.source == "un_nrr"
    assert est_un.nrr_used == pytest.approx(1.65)
    assert est_un.replacement_tfr_used == pytest.approx(3.6 / 1.65, rel=1e-12)

    # 2. Computed directly from the country's female survival schedule + SRB when UN NRR is None
    est_lt = compute_replacement_tfr(state, nrr_origin=None)
    assert est_lt.source == "life_table_nrr"
    assert 2.0 < est_lt.replacement_tfr_used < 2.3

    # Verify stationary life-table NRR: scaling ASFR to replacement_tfr yields NRR == 1.0
    repl_asfr = state.asfr_per_1000 * (est_lt.replacement_tfr_used / 3.6)
    nrr_at_repl = compute_life_table_nrr(
        repl_asfr,
        state.survival_female,
        state.s_birth_female,
        state.srb_males_per_100_females,
    )
    assert nrr_at_repl == pytest.approx(1.0, rel=1e-12)

    # 3. Config fallback (2.1) when TFR_0 == 0 or NRR <= 0
    zero_fert = CohortState(
        pop_male=state.pop_male,
        pop_female=state.pop_female,
        asfr_per_1000=np.zeros(101, dtype=np.float64),
        survival_male=state.survival_male,
        survival_female=state.survival_female,
        s_birth_male=state.s_birth_male,
        s_birth_female=state.s_birth_female,
        srb_males_per_100_females=state.srb_males_per_100_females,
        net_migration_male=state.net_migration_male,
        net_migration_female=state.net_migration_female,
    )
    est_fb = compute_replacement_tfr(zero_fert, nrr_origin=0.0)
    assert est_fb.source == "config_fallback"
    assert est_fb.replacement_tfr_used == pytest.approx(2.1)


def test_exact_three_run_decomposition_sums_to_pb_minus_p0_and_instant_run_m() -> None:
    young = _make_population_state(age_profile="young", tfr=3.5, srb=105.0)
    params = ScenarioParams(
        horizon_years=30,
        tfr_target=2.4,
        tfr_convergence_years=15,
        life_expectancy_delta_years=2.5,
        mortality_convergence_years=15,
        migration_multiplier=1.0,
        annual_migration_shock_persons=-50_000.0,
    )

    res = decompose_demographic_momentum(
        young,
        params,
        origin_year=2023,
        baseline_net_migration_total=-100_000.0,
        nrr_origin=1.60,
    )

    # True instantaneous replacement in Run M: tfr_path[0] == TFR_repl on the VERY FIRST step!
    assert res.run_m.tfr_path[0] == pytest.approx(res.replacement_tfr_used, rel=1e-12)
    assert all(
        val == pytest.approx(res.replacement_tfr_used, rel=1e-12) for val in res.run_m.tfr_path
    )
    # Run M carries the exact same mortality shift as Run B (TRD §4.8)
    assert res.run_m.params.life_expectancy_delta_years == params.life_expectancy_delta_years
    assert res.run_m.params.mortality_convergence_years == params.mortality_convergence_years

    # Exact telescoping sum at horizon H AND every intermediate year h = 0..H within 1e-6
    assert abs(res.reconciliation_error) < 1e-6
    assert (
        res.age_structure_momentum
        + res.fertility_above_replacement
        + res.net_migration_contribution
    ) == pytest.approx(res.total_change, abs=1e-6)
    for row in res.annual_decomposition:
        summed = (
            row.age_structure_momentum
            + row.fertility_above_replacement
            + row.net_migration_contribution
        )
        assert summed == pytest.approx(row.total_change, abs=1e-6)

    # Demographic direction sanity for a young, above-replacement, net-emigration country:
    assert res.age_structure_momentum > 0.0
    assert res.fertility_above_replacement > 0.0
    assert res.net_migration_contribution < 0.0

    # Ordering convention and replacement TFR echoed in assumptions
    assert any("M -> B0 -> B" in a for a in res.assumptions)
    assert any("replacement_tfr_used" in a for a in res.assumptions)


def test_aged_low_fertility_has_negative_momentum_and_zero_migration_gives_zero_term() -> None:
    aged = _make_population_state(age_profile="aged", tfr=1.2, srb=105.0)
    params = ScenarioParams(
        horizon_years=30,
        tfr_target=1.2,
        migration_multiplier=0.0,
        annual_migration_shock_persons=0.0,
    )
    res = decompose_demographic_momentum(
        aged,
        params,
        origin_year=2023,
        baseline_net_migration_total=0.0,
    )
    assert res.age_structure_momentum < 0.0
    assert res.fertility_above_replacement < 0.0
    assert res.net_migration_contribution == pytest.approx(0.0, abs=1e-12)
    assert abs(res.reconciliation_error) < 1e-9


def test_dividend_window_active_strict_boundary_none_and_non_contiguous() -> None:
    # Build synthetic 4-year cohort arrays (shape 4 x 101) with exact control over
    # working-age share w(t) and DR_total(t) = 100 * (100 - w) / w:
    #   Year 2023: w = 65.0% -> DR = 53.85 < 60.0 (qualifies; peak w* = 65.0%)
    #   Year 2024: w = 62.5% -> DR = 60.00 EXACTLY (excluded: strict DR < 60.0 & >1pp off peak)
    #   Year 2025: w = 63.5% -> DR = 57.48 < 60.0, but w < 65.0 - 1.0 = 64.0 (excluded)
    #   Year 2026: w = 64.2% -> DR = 55.76 < 60.0 AND >= 64.0 (qualifies -> non-contiguous!)
    def _cohorts_for_working_shares(shares: list[float]) -> tuple[np.ndarray, np.ndarray]:
        n_yr = len(shares)
        m = np.zeros((n_yr, 101), dtype=np.float64)
        f = np.zeros((n_yr, 101), dtype=np.float64)
        for i, w in enumerate(shares):
            # Split total=1000 evenly across sexes: age 5 (youth), age 30 (working), age 75 (old)
            work = 10.0 * w
            dep = 1000.0 - work
            m[i, 5] = dep * 0.25
            f[i, 5] = dep * 0.25
            m[i, 30] = work * 0.5
            f[i, 30] = work * 0.5
            m[i, 75] = dep * 0.25
            f[i, 75] = dep * 0.25
        return m, f

    # 1. Non-contiguous active window: duration_years MUST equal len(window_years) == 2 (not 4!)
    m_nc, f_nc = _cohorts_for_working_shares([65.0, 62.5, 63.5, 64.2])
    win_nc = compute_dividend_window(m_nc, f_nc, years=(2023, 2024, 2025, 2026))
    assert win_nc.status == "active"
    assert win_nc.peak_year == 2023
    assert win_nc.peak_working_age_share_pct == pytest.approx(65.0)
    assert win_nc.window_years == (2023, 2026)
    assert win_nc.first_year == 2023
    assert win_nc.last_year == 2026
    assert win_nc.duration_years == 2  # len(window_years), NOT last - first + 1 == 4

    # 2. Exact boundary DR_total == 60.0 (w = 62.5% exactly) MUST be excluded (strict < 60.0)
    m_eq, f_eq = _cohorts_for_working_shares([62.5, 62.5, 62.0])
    win_eq = compute_dividend_window(m_eq, f_eq, years=(2023, 2024, 2025))
    assert win_eq.dependency_ratio_total_by_year[0] == pytest.approx(60.0, abs=1e-12)
    assert win_eq.status == "none"
    assert win_eq.first_year is None
    assert win_eq.last_year is None
    assert win_eq.duration_years == 0
    assert win_eq.window_years == ()


def test_decompose_country_from_store_end_to_end() -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2019, 2020, 2021, 2022, 2023))
        res = decompose_country_from_store(
            store,
            "PAK",
            origin_year=2023,
            params=ScenarioParams(horizon_years=15, tfr_target=2.5),
        )
        assert res.origin_year == 2023
        assert len(res.years) == 16
        assert abs(res.reconciliation_error) < 1e-6
        assert res.dividend_window.status in ("active", "none")
