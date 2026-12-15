"""Tests-first unit spec for the vectorized Leslie cohort-component engine (T2.1 / FORE-01).

Covers:
  1. Stationary population invariance to 1e-9 against tests/fixtures/life_table.py (ADR-023)
  2. Hand-computed 3-age golden test (interior survival + top-age closure + mid-year exposure)
  3. Zero-fertility monotonic decay without migration
  4. Exact migration conservation (and accounting identity P(t+1)=P(t)+B-D+NM) when unclamped
  5. Observable non-negativity clamping under extreme out-migration (zero silent loss)
  6. Input validation guards (shape mismatch, negative pop, out-of-range survival, NaN/inf)
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.fixtures.life_table import gompertz_makeham_table
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    InvalidYearRangeError,
    UnknownCountryCodeError,
)
from popintel.simulation.leslie import (
    CohortState,
    ScenarioParams,
    StepRates,
    build_migration_vectors,
    build_scenario_schedules,
    build_tfr_path,
    compute_life_expectancy_from_stock_ratios,
    derive_s_birth_from_e0,
    load_origin_cohort_state,
    project_cohorts,
    run_cohort_scenario,
    scale_survival_for_e0_delta,
    step_cohort_matrix,
)


def _stationary_state_from_life_table() -> CohortState:
    """Build a two-sex stationary population using the Gompertz-Makeham fixture (ADR-023).

    With 1.0 female birth and 1.0 male birth per year (SRB = 100.0 -> 2.0 total births/year)
    and identical stationary age profiles N^s(x) = L_x, choosing uniform ASFR across ages 15..49
    such that sum_{15..49} (ASFR/1000) * L_x == 2.0 keeps N^s_t == L_x forever to machine precision.
    """
    lt = gompertz_makeham_table()
    stock = lt.big_l.astype(np.float64).copy()

    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    closure = float(lt.t[100] / lt.t[99])
    surv[99] = closure
    surv[100] = closure

    asfr = np.zeros(101, dtype=np.float64)
    repro_stock = float(stock[15:50].sum())
    # Total births = sum_{15..49} (asfr / 1000) * stock_F = 2.0 -> 1.0 M + 1.0 F with SRB = 100.0
    asfr[15:50] = (2.0 / repro_stock) * 1000.0

    zeros = np.zeros(101, dtype=np.float64)
    return CohortState(
        pop_male=stock.copy(),
        pop_female=stock.copy(),
        asfr_per_1000=asfr,
        survival_male=surv.copy(),
        survival_female=surv.copy(),
        s_birth_male=float(lt.s_birth),
        s_birth_female=float(lt.s_birth),
        srb_males_per_100_females=100.0,
        net_migration_male=zeros.copy(),
        net_migration_female=zeros.copy(),
    )


def test_stationary_population_remains_invariant_to_1e_9_over_30_years() -> None:
    initial = _stationary_state_from_life_table()
    proj = project_cohorts(initial, horizon_years=30)

    assert proj.pop_male_by_year.shape == (31, 101)
    assert proj.pop_female_by_year.shape == (31, 101)
    assert proj.total_clamped_deficit == 0.0

    np.testing.assert_allclose(proj.pop_male_by_year[-1], initial.pop_male, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        proj.pop_female_by_year[-1], initial.pop_female, rtol=1e-9, atol=1e-12
    )
    share_65_start = float(
        (initial.pop_male[65:].sum() + initial.pop_female[65:].sum())
        / (initial.pop_male.sum() + initial.pop_female.sum())
    )
    share_65_end = float(
        (proj.pop_male_by_year[-1, 65:].sum() + proj.pop_female_by_year[-1, 65:].sum())
        / proj.total_population_by_year[-1]
    )
    assert abs(share_65_end - share_65_start) < 1e-12


def test_hand_computed_three_age_golden_step() -> None:
    """Exact hand-verified 3-age (0, 1, 2+) step exercising interior survival, closure & exposure.

    Hand derivation:
      pop_m = [100, 200, 300], pop_f = [100, 250, 350]
      S_m   = [0.90, 0.50, 0.50]   (S_0 = 0.90 interior; S_1 = S_2 = 0.50 open-age closure)
      S_f   = [0.95, 0.60, 0.60]   (S_0 = 0.95 interior; S_1 = S_2 = 0.60 open-age closure)
      mig_m = [5, 10, -20], mig_f = [4, 20, -10]
      asfr  = [0, 200, 0] (births per 1,000 women at age 1)
      SRB   = 105.0 (males per 100 females)
      s_birth_m = 0.96, s_birth_f = 0.97

    1. Ages 1 and 2+:
      surv_m[1] = 100 * 0.90 = 90.0            -> next_m[1] = 90 + 10 = 100.0
      surv_m[2] = (200 + 300) * 0.50 = 250.0   -> next_m[2] = 250 - 20 = 230.0
      surv_f[1] = 100 * 0.95 = 95.0            -> next_f[1] = 95 + 20 = 115.0
      surv_f[2] = (250 + 350) * 0.60 = 360.0   -> next_f[2] = 360 - 10 = 350.0

    2. Mid-year female exposure at age 1:
      bar_N_f[1] = 0.5 * (250.0 + 115.0) = 182.5
      births_total = (200.0 / 1000.0) * 182.5 = 36.5
      births_m = 36.5 * 105.0 / 205.0
      births_f = 36.5 * 100.0 / 205.0

    3. Age 0:
      next_m[0] = births_m * 0.96 + 5.0
      next_f[0] = births_f * 0.97 + 4.0
    """
    state = CohortState(
        pop_male=np.array([100.0, 200.0, 300.0], dtype=np.float64),
        pop_female=np.array([100.0, 250.0, 350.0], dtype=np.float64),
        asfr_per_1000=np.array([0.0, 200.0, 0.0], dtype=np.float64),
        survival_male=np.array([0.90, 0.50, 0.50], dtype=np.float64),
        survival_female=np.array([0.95, 0.60, 0.60], dtype=np.float64),
        s_birth_male=0.96,
        s_birth_female=0.97,
        srb_males_per_100_females=105.0,
        net_migration_male=np.array([5.0, 10.0, -20.0], dtype=np.float64),
        net_migration_female=np.array([4.0, 20.0, -10.0], dtype=np.float64),
    )

    step = step_cohort_matrix(state)

    expected_births_total = 36.5
    expected_births_m = expected_births_total * (105.0 / 205.0)
    expected_births_f = expected_births_total * (100.0 / 205.0)

    expected_next_m = np.array([expected_births_m * 0.96 + 5.0, 100.0, 230.0], dtype=np.float64)
    expected_next_f = np.array([expected_births_f * 0.97 + 4.0, 115.0, 350.0], dtype=np.float64)

    np.testing.assert_allclose(step.pop_male, expected_next_m, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(step.pop_female, expected_next_f, rtol=1e-12, atol=1e-12)
    assert step.births_total == pytest.approx(expected_births_total, rel=1e-12)
    assert step.births_male == pytest.approx(expected_births_m, rel=1e-12)
    assert step.births_female == pytest.approx(expected_births_f, rel=1e-12)
    assert step.clamped_deficit_total == 0.0
    assert step.clamped_cell_count == 0

    # Exact accounting identity: P(t+1) == P(t) + B - D + NM
    p_start = float(state.pop_male.sum() + state.pop_female.sum())
    p_end = step.total_population
    assert p_end == pytest.approx(
        p_start + step.births_total - step.deaths_total + step.net_migration_requested,
        rel=1e-12,
        abs=1e-12,
    )


def test_zero_fertility_zero_migration_decays_monotonically() -> None:
    base = _stationary_state_from_life_table()
    zero_fert = CohortState(
        pop_male=base.pop_male,
        pop_female=base.pop_female,
        asfr_per_1000=np.zeros(101, dtype=np.float64),
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=base.srb_males_per_100_females,
        net_migration_male=np.zeros(101, dtype=np.float64),
        net_migration_female=np.zeros(101, dtype=np.float64),
    )

    proj = project_cohorts(zero_fert, horizon_years=150)
    totals = proj.total_population_by_year
    assert np.all(np.diff(totals) < 0.0)
    assert all(s.births_total == 0.0 for s in proj.steps)
    # After 150 years with zero births and finite mortality, population shrinks dramatically.
    assert totals[-1] < 0.01 * totals[0]


def test_exact_migration_conservation_when_unclamped() -> None:
    """Adding positive or modest negative net migrants shifts next-year total by exact delta."""
    base = _stationary_state_from_life_table()
    # Zero ASFR so migration does not change births via mid-year female exposure.
    no_fert = CohortState(
        pop_male=base.pop_male * 1000.0,
        pop_female=base.pop_female * 1000.0,
        asfr_per_1000=np.zeros(101, dtype=np.float64),
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=105.0,
        net_migration_male=np.zeros(101, dtype=np.float64),
        net_migration_female=np.zeros(101, dtype=np.float64),
    )
    step_zero = step_cohort_matrix(no_fert)

    mig_m = np.zeros(101, dtype=np.float64)
    mig_f = np.zeros(101, dtype=np.float64)
    mig_m[25] = 50.0
    mig_f[25] = 40.0
    mig_m[40] = -15.0
    mig_f[40] = -10.0
    expected_delta = 50.0 + 40.0 - 15.0 - 10.0  # +65.0

    with_mig = CohortState(
        pop_male=no_fert.pop_male,
        pop_female=no_fert.pop_female,
        asfr_per_1000=no_fert.asfr_per_1000,
        survival_male=no_fert.survival_male,
        survival_female=no_fert.survival_female,
        s_birth_male=no_fert.s_birth_male,
        s_birth_female=no_fert.s_birth_female,
        srb_males_per_100_females=no_fert.srb_males_per_100_females,
        net_migration_male=mig_m,
        net_migration_female=mig_f,
    )
    step_mig = step_cohort_matrix(with_mig)

    assert step_mig.clamped_deficit_total == 0.0
    assert step_mig.net_migration_requested == pytest.approx(expected_delta, abs=1e-12)
    assert step_mig.net_migration_applied == pytest.approx(expected_delta, abs=1e-12)
    assert step_mig.total_population - step_zero.total_population == pytest.approx(
        expected_delta, abs=1e-12
    )


def test_extreme_out_migration_clamps_to_zero_and_reports_exact_deficit() -> None:
    state = CohortState(
        pop_male=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        pop_female=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        asfr_per_1000=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        survival_male=np.array([0.9, 0.5, 0.5], dtype=np.float64),
        survival_female=np.array([0.9, 0.5, 0.5], dtype=np.float64),
        s_birth_male=0.95,
        s_birth_female=0.96,
        srb_males_per_100_females=105.0,
        # Age 1 surviving males = 9.0, subtracting 25.0 -> deficit 16.0; age 0 -> deficit 5.0
        net_migration_male=np.array([-5.0, -25.0, 0.0], dtype=np.float64),
        # Age 2+ surviving females = (20+30)*0.5 = 25.0, subtracting 30.0 -> deficit 5.0
        net_migration_female=np.array([0.0, 0.0, -30.0], dtype=np.float64),
    )

    step = step_cohort_matrix(state)

    assert np.all(step.pop_male >= 0.0)
    assert np.all(step.pop_female >= 0.0)
    assert step.pop_male[0] == 0.0
    assert step.pop_male[1] == 0.0
    assert step.pop_female[2] == 0.0
    assert step.clamped_deficit_male == pytest.approx(21.0, abs=1e-12)
    assert step.clamped_deficit_female == pytest.approx(5.0, abs=1e-12)
    assert step.clamped_deficit_total == pytest.approx(26.0, abs=1e-12)
    assert step.clamped_cell_count == 3
    assert step.net_migration_requested == pytest.approx(-60.0, abs=1e-12)
    assert step.net_migration_applied == pytest.approx(-34.0, abs=1e-12)

    # Accounting identity stays exact when clamped_deficit_total is accounted for!
    p_start = float(state.pop_male.sum() + state.pop_female.sum())
    assert step.total_population == pytest.approx(
        p_start + step.births_total - step.deaths_total + step.net_migration_applied,
        abs=1e-12,
    )


def test_project_cohorts_with_explicit_step_schedules_and_input_validation() -> None:
    base = CohortState(
        pop_male=np.array([100.0, 200.0, 300.0], dtype=np.float64),
        pop_female=np.array([100.0, 200.0, 300.0], dtype=np.float64),
        asfr_per_1000=np.array([0.0, 100.0, 0.0], dtype=np.float64),
        survival_male=np.array([0.9, 0.5, 0.5], dtype=np.float64),
        survival_female=np.array([0.95, 0.6, 0.6], dtype=np.float64),
        s_birth_male=0.96,
        s_birth_female=0.97,
        srb_males_per_100_females=105.0,
        net_migration_male=np.zeros(3, dtype=np.float64),
        net_migration_female=np.zeros(3, dtype=np.float64),
    )
    sched_hi = StepRates(
        asfr_per_1000=np.array([0.0, 300.0, 0.0], dtype=np.float64),
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=105.0,
        net_migration_male=base.net_migration_male,
        net_migration_female=base.net_migration_female,
    )
    proj_hi = project_cohorts(base, horizon_years=2, step_schedules=[sched_hi, sched_hi])
    proj_base = project_cohorts(base, horizon_years=2)
    assert proj_hi.total_population_by_year[-1] > proj_base.total_population_by_year[-1]

    with pytest.raises(InvalidYearRangeError):
        project_cohorts(base, horizon_years=0)

    with pytest.raises(InputOutOfBoundsError):
        project_cohorts(base, horizon_years=2, step_schedules=[sched_hi])

    # Negative population rejected
    bad_pop = CohortState(
        pop_male=np.array([-1.0, 200.0, 300.0], dtype=np.float64),
        pop_female=base.pop_female,
        asfr_per_1000=base.asfr_per_1000,
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=base.srb_males_per_100_females,
        net_migration_male=base.net_migration_male,
        net_migration_female=base.net_migration_female,
    )
    with pytest.raises(InputOutOfBoundsError):
        step_cohort_matrix(bad_pop)

    # Survival > 1.0 rejected
    bad_surv = CohortState(
        pop_male=base.pop_male,
        pop_female=base.pop_female,
        asfr_per_1000=base.asfr_per_1000,
        survival_male=np.array([1.05, 0.5, 0.5], dtype=np.float64),
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=base.srb_males_per_100_females,
        net_migration_male=base.net_migration_male,
        net_migration_female=base.net_migration_female,
    )
    with pytest.raises(InputOutOfBoundsError):
        step_cohort_matrix(bad_surv)

    # Non-zero age-0 ASFR rejected (prevents circular self-births)
    bad_asfr = CohortState(
        pop_male=base.pop_male,
        pop_female=base.pop_female,
        asfr_per_1000=np.array([10.0, 100.0, 0.0], dtype=np.float64),
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=base.srb_males_per_100_females,
        net_migration_male=base.net_migration_male,
        net_migration_female=base.net_migration_female,
    )
    with pytest.raises(InputOutOfBoundsError):
        step_cohort_matrix(bad_asfr)


# ---------------------------------------------------------------------------
# T2.2 — Scenario mechanics, S_birth algebraic recovery, bounds & origin loader
# ---------------------------------------------------------------------------


def test_algebraic_s_birth_recovery_and_e0_identity_exact_on_life_table_fixture() -> None:
    lt = gompertz_makeham_table()
    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    closure = float(lt.t[100] / lt.t[99])
    surv[99] = closure
    surv[100] = closure

    e0_true = float(lt.t[0] / lt.l[0])
    e0_computed = compute_life_expectancy_from_stock_ratios(surv, float(lt.s_birth))
    assert e0_computed == pytest.approx(e0_true, rel=1e-12, abs=1e-12)

    s_birth_recovered = derive_s_birth_from_e0(surv, e0_true)
    assert s_birth_recovered == pytest.approx(float(lt.s_birth), rel=1e-12, abs=1e-12)

    # Fallback using IMR when e0 is None returns a sensible probability in (0, 1].
    s_birth_fb = derive_s_birth_from_e0(surv, None, fallback_imr_per_1000=40.0)
    assert s_birth_fb == pytest.approx(1.0 - 0.85 * 0.04, rel=1e-12)


def test_scale_survival_for_e0_delta_zero_short_circuit_and_extreme_shifts() -> None:
    lt = gompertz_makeham_table()
    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    closure = float(lt.t[100] / lt.t[99])
    surv[99] = closure
    surv[100] = closure
    e0_base = compute_life_expectancy_from_stock_ratios(surv, float(lt.s_birth))

    # delta == 0.0 must short-circuit with zero numerical drift
    s0, sb0, k0 = scale_survival_for_e0_delta(surv, float(lt.s_birth), 0.0)
    assert k0 == 1.0
    assert sb0 == float(lt.s_birth)
    assert np.array_equal(s0, surv)

    # Positive (+5y), negative (-5y), and extreme config-valid (+15y on high-e0 table)
    for delta in (5.0, -5.0, 15.0, -10.0):
        s_new, sb_new, k_val = scale_survival_for_e0_delta(surv, float(lt.s_birth), delta)
        assert k_val > 0.0
        assert 0.0 <= sb_new <= 1.0
        assert np.all((s_new >= 0.0) & (s_new <= 1.0))
        e0_new = compute_life_expectancy_from_stock_ratios(s_new, sb_new)
        assert e0_new == pytest.approx(e0_base + delta, abs=1e-6)

    # Impossible target e0 <= 0 raises InputOutOfBoundsError
    with pytest.raises(InputOutOfBoundsError):
        scale_survival_for_e0_delta(surv, float(lt.s_birth), -(e0_base + 1.0))


def test_linear_tfr_path_frozen_asfr_shape_and_zero_asfr_guard() -> None:
    # Moves linearly from 3.5 to 2.0 over 3 years, then holds at 2.0 for years 4 and 5
    path = build_tfr_path(tfr_0=3.5, tfr_target=2.0, horizon_years=5, convergence_years=3)
    np.testing.assert_allclose(path, np.array([3.0, 2.5, 2.0, 2.0, 2.0]), rtol=1e-12)

    # None target keeps TFR constant at tfr_0
    const_path = build_tfr_path(tfr_0=3.5, tfr_target=None, horizon_years=4, convergence_years=15)
    np.testing.assert_allclose(const_path, np.array([3.5, 3.5, 3.5, 3.5]), rtol=1e-12)

    # Zero base ASFR cannot be scaled to a strictly positive target TFR
    base = _stationary_state_from_life_table()
    zero_asfr_state = CohortState(
        pop_male=base.pop_male,
        pop_female=base.pop_female,
        asfr_per_1000=np.zeros(101, dtype=np.float64),
        survival_male=base.survival_male,
        survival_female=base.survival_female,
        s_birth_male=base.s_birth_male,
        s_birth_female=base.s_birth_female,
        srb_males_per_100_females=base.srb_males_per_100_females,
        net_migration_male=base.net_migration_male,
        net_migration_female=base.net_migration_female,
    )
    params = ScenarioParams(horizon_years=5, tfr_target=2.1)
    with pytest.raises(InputOutOfBoundsError, match="ASFR"):
        build_scenario_schedules(zero_asfr_state, params, baseline_net_migration_total=0.0)


def test_migration_vectors_and_scenario_bounds_and_assumptions() -> None:
    mig_m, mig_f = build_migration_vectors(total_net_migrants=100_000.0)
    assert mig_m.shape == (101,) and mig_f.shape == (101,)
    assert float(mig_m.sum()) == pytest.approx(50_000.0, rel=1e-12)
    assert float(mig_f.sum()) == pytest.approx(50_000.0, rel=1e-12)
    # 70% share in ages 15..39 across both sexes
    assert float(mig_m[15:40].sum() + mig_f[15:40].sum()) == pytest.approx(70_000.0, rel=1e-12)

    # Config bounds enforced via ScenarioParams
    with pytest.raises(InputOutOfBoundsError):
        ScenarioParams(horizon_years=10, tfr_target=0.2)  # below [0.5, 8.0]
    with pytest.raises(InputOutOfBoundsError):
        ScenarioParams(horizon_years=10, life_expectancy_delta_years=20.0)  # above [-10, 15]
    with pytest.raises(InputOutOfBoundsError):
        ScenarioParams(horizon_years=10, migration_multiplier=10.0)  # above [-2, 5]
    with pytest.raises(InputOutOfBoundsError):
        ScenarioParams(horizon_years=10, annual_migration_shock_persons=10_000_000.0)
    with pytest.raises(InputOutOfBoundsError):
        ScenarioParams(horizon_years=80)  # exceeds max_horizon_years=75

    # origin_year + horizon_years > 2100 rejected
    base = _stationary_state_from_life_table()
    with pytest.raises(InputOutOfBoundsError, match="2100"):
        run_cohort_scenario(
            base,
            ScenarioParams(horizon_years=50),
            origin_year=2060,
            baseline_net_migration_total=0.0,
        )

    # Valid scenario echoes frozen ASFR shape, migration schedule, mortality scaling, etc.
    result = run_cohort_scenario(
        base,
        ScenarioParams(
            horizon_years=10,
            tfr_target=1.8,
            tfr_convergence_years=5,
            life_expectancy_delta_years=2.0,
            mortality_convergence_years=5,
            migration_multiplier=1.0,
            annual_migration_shock_persons=500.0,
        ),
        origin_year=2023,
        baseline_net_migration_total=1000.0,
        migration_window_years=(2019, 2023),
        origin_observation_type="estimated",
    )
    assert result.years == tuple(range(2023, 2034))
    assert len(result.tfr_path) == 10
    assert result.tfr_path[-1] == pytest.approx(1.8, rel=1e-12)
    assert any("ASFR" in a for a in result.assumptions)
    assert any("migration" in a.lower() and "2019-2023" in a for a in result.assumptions)
    assert any("estimated" in a for a in result.assumptions)
    assert any("proportional hazard" in a.lower() for a in result.assumptions)


def test_load_origin_cohort_state_trailing_window_and_error_guards() -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2018, 2019, 2020, 2021, 2022, 2023, 2024))

        origin = load_origin_cohort_state(store, "pak", origin_year=2023)
        assert origin.iso3 == "PAK"
        assert origin.origin_year == 2023
        assert origin.origin_observation_type == "estimated"
        assert origin.migration_window_years == (2019, 2023)
        assert origin.state.pop_male.shape == (101,)
        assert origin.state.pop_female.shape == (101,)
        assert 0.0 < origin.state.s_birth_male <= 1.0
        assert 0.0 < origin.state.s_birth_female <= 1.0

        # Early origin clamps trailing window start to 1950
        early_origin = load_origin_cohort_state(store, "PAK", origin_year=2018)
        assert early_origin.migration_window_years == (2014, 2018)

        # Scenario run directly from origin bundle succeeds and records provenance assumptions
        sim = run_cohort_scenario(
            origin.state,
            ScenarioParams(horizon_years=10, tfr_target=2.5),
            origin_year=origin.origin_year,
            baseline_net_migration_total=origin.baseline_net_migration_total,
            migration_window_years=origin.migration_window_years,
            origin_observation_type=origin.origin_observation_type,
            srb_source=origin.srb_source,
            s_birth_method=origin.s_birth_method,
        )
        assert sim.projection.total_population_by_year.shape == (11,)
        assert any("2019-2023" in a for a in sim.assumptions)
        assert any("estimated" in a for a in sim.assumptions)

        # Unknown country rejected cleanly
        with pytest.raises(UnknownCountryCodeError):
            load_origin_cohort_state(store, "ZZZ", origin_year=2023)

        # Missing cohorts (year not in DB) or projected year without life-table survival rejected
        with pytest.raises(InsufficientDataError):
            load_origin_cohort_state(store, "PAK", origin_year=2000)
        with pytest.raises(InsufficientDataError):
            load_origin_cohort_state(store, "PAK", origin_year=2024)


# ---------------------------------------------------------------------------
# T2.5 — NFR-01 single-country x 50-year active scenario latency regression guard
# ---------------------------------------------------------------------------


def _is_bytecode_tracer_active() -> bool:
    """Detect active Python debug/coverage tracing (which adds ~4x overhead to tight loops)."""
    import sys

    if sys.gettrace() is not None:
        return True
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        cov_id = getattr(monitoring, "COVERAGE_ID", None)
        if cov_id is not None and monitoring.get_tool(cov_id) is not None:
            return True
    return False


def test_simulation_50y_active_scenario_latency_within_ci_guard() -> None:
    from popintel.config import load_modeling_config
    from popintel.simulation.backtest import benchmark_simulation_latency

    perf = load_modeling_config().performance
    bench = benchmark_simulation_latency(horizon_years=50, n_runs=25, warmup_runs=3)
    assert bench.horizon_years == 50
    assert bench.active_tfr_target is not None
    assert bench.active_e0_delta_years != 0.0
    assert bench.p95_ms > 0.0
    # Enforce the strict 50 ms CI guard on uninstrumented execution (coverage.py branch tracing
    # instruments every Python line inside the 50-year loop and adds ~4x synthetic overhead).
    if not _is_bytecode_tracer_active():
        assert bench.p95_ms < float(perf.sim_latency_ci_guard_ms)
        assert bench.passes_ci_guard is True
