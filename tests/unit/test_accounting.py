"""Unit tests for pure demographic accounting, growth, and dependency ratios (T1.7 / FEAT-01)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from popintel.analytics.accounting import (
    classify_growth_rate,
    compute_accounting_series,
    compute_accounting_step,
    compute_annual_growth_pct,
    compute_annualized_growth_pct,
    compute_dependency_ratios,
    compute_dependency_ratios_from_cohorts,
    compute_growth_acceleration_pp,
)
from popintel.exceptions import InputOutOfBoundsError, InsufficientDataError, InvalidYearRangeError


def test_hand_checked_1000_to_1015_accounting_identity() -> None:
    # Hand-checked acceptance example: P(2022)=1000, B=25, D=8, NM=-2 -> P(2023)=1015, A=0.
    row = compute_accounting_step(
        year=2022,
        pop_start=1000.0,
        pop_end=1015.0,
        births=25.0,
        deaths=8.0,
        net_migrations=-2.0,
        observation_type_start="estimated",
        observation_type_end="estimated",
    )
    assert row.natural_increase == pytest.approx(17.0)
    assert row.expected_pop_end == pytest.approx(1015.0)
    assert row.reconciliation_residual == pytest.approx(0.0)
    assert row.residual_pct_of_pop == pytest.approx(0.0)
    assert row.absolute_change == pytest.approx(15.0)
    assert row.annual_growth_pct == pytest.approx(1.5)
    assert row.is_fully_estimated is True

    # Non-zero reconciliation residual A(t) = P(t+1) - (P(t) + B - D + NM)
    with_residual = compute_accounting_step(
        year=2022,
        pop_start=1000.0,
        pop_end=1017.5,
        births=25.0,
        deaths=8.0,
        net_migrations=-2.0,
    )
    assert with_residual.reconciliation_residual == pytest.approx(2.5)
    assert with_residual.residual_pct_of_pop == pytest.approx(0.25)


def test_accounting_series_enforces_2022_estimated_identity_boundary() -> None:
    df = pd.DataFrame(
        {
            "year": [2021, 2022, 2023, 2024],
            "population_jan1": [985.0, 1000.0, 1015.0, 1030.0],
            "births": [24.0, 25.0, 25.0, 25.0],
            "deaths": [8.0, 8.0, 8.0, 8.0],
            "net_migrants": [-1.0, -2.0, -2.0, -2.0],
            "observation_type": ["estimated", "estimated", "estimated", "projected"],
        }
    )

    estimated_rows = compute_accounting_series(df, estimated_only=True)
    # 2023 -> 2024 uses P(2024) which is 'projected', so max estimated identity year is 2022.
    assert [r.year for r in estimated_rows] == [2021, 2022]
    assert all(r.is_fully_estimated for r in estimated_rows)

    all_rows = compute_accounting_series(df, estimated_only=False)
    assert [r.year for r in all_rows] == [2021, 2022, 2023]
    assert all_rows[2].is_fully_estimated is False
    assert all_rows[2].observation_type_end == "projected"


def test_growth_formulas_and_exact_classification_boundaries() -> None:
    assert compute_annual_growth_pct(1000.0, 1015.0) == pytest.approx(1.5)
    assert compute_annualized_growth_pct(1000.0, 1000.0 * (1.02**5), 5) == pytest.approx(2.0)
    assert compute_growth_acceleration_pp(1.8, 1.3) == pytest.approx(-0.5)

    # Exact half-open boundary checks matching configs/modeling.yaml & docs/TRD.md §3.1:
    # negative < 0.0; low [0.0, 1.0); moderate [1.0, 2.0); high >= 2.0.
    assert classify_growth_rate(-1e-9) == "negative"
    assert classify_growth_rate(-0.5) == "negative"
    assert classify_growth_rate(0.0) == "low"
    assert classify_growth_rate(1.0 - 1e-9) == "low"
    assert classify_growth_rate(1.0) == "moderate"
    assert classify_growth_rate(2.0 - 1e-9) == "moderate"
    assert classify_growth_rate(2.0) == "high"
    assert classify_growth_rate(3.5) == "high"


def test_dependency_ratios_direct_and_from_cohorts() -> None:
    dep = compute_dependency_ratios(pop_0_14=300.0, pop_15_64=600.0, pop_65_plus=100.0)
    assert dep.total_population == pytest.approx(1000.0)
    assert dep.age_0_14_pct == pytest.approx(30.0)
    assert dep.age_15_64_pct == pytest.approx(60.0)
    assert dep.age_65_plus_pct == pytest.approx(10.0)
    assert dep.dependency_ratio_youth == pytest.approx(50.0)
    assert dep.dependency_ratio_old_age == pytest.approx(100.0 / 6.0)
    assert dep.dependency_ratio_total == pytest.approx(400.0 / 6.0)

    cohorts = pd.DataFrame(
        {
            "age_year": [0, 14, 15, 64, 65, 100],
            "population": [150.0, 150.0, 300.0, 300.0, 60.0, 40.0],
        }
    )
    dep_from_cohorts = compute_dependency_ratios_from_cohorts(cohorts)
    assert dep_from_cohorts == dep


@pytest.mark.parametrize("bad_val", [0.0, -10.0, math.nan, math.inf, -math.inf])
def test_non_positive_and_non_finite_denominators_rejected(bad_val: float) -> None:
    with pytest.raises(InputOutOfBoundsError):
        compute_annual_growth_pct(bad_val, 1000.0)
    with pytest.raises(InputOutOfBoundsError):
        compute_annualized_growth_pct(bad_val, 1000.0, 5)
    with pytest.raises(InputOutOfBoundsError):
        compute_annualized_growth_pct(1000.0, bad_val, 5)
    with pytest.raises(InputOutOfBoundsError):
        compute_dependency_ratios(100.0, bad_val, 50.0)
    with pytest.raises(InputOutOfBoundsError):
        compute_accounting_step(
            year=2022,
            pop_start=bad_val,
            pop_end=1015.0,
            births=25.0,
            deaths=8.0,
            net_migrations=-2.0,
        )


def test_invalid_horizon_non_finite_and_missing_column_guards() -> None:
    with pytest.raises(InvalidYearRangeError):
        compute_annualized_growth_pct(1000.0, 1015.0, 0)
    with pytest.raises(InvalidYearRangeError):
        compute_annualized_growth_pct(1000.0, 1015.0, -5)
    with pytest.raises(InputOutOfBoundsError):
        classify_growth_rate(math.nan)
    with pytest.raises(InputOutOfBoundsError):
        classify_growth_rate(math.inf)
    with pytest.raises(InputOutOfBoundsError):
        compute_growth_acceleration_pp(math.nan, 1.0)
    with pytest.raises(InsufficientDataError):
        compute_accounting_series(pd.DataFrame({"year": [2022]}))
    with pytest.raises(InsufficientDataError):
        compute_dependency_ratios_from_cohorts(pd.DataFrame({"age_year": [], "population": []}))
