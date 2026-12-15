"""Pure demographic accounting, growth, and dependency-ratio functions (T1.7 / FEAT-01).

All functions here are pure, deterministic, side-effect-free, and operate in persons
using Jan-1 stocks and calendar-year flows per docs/TRD.md §3.1 and ADR-017.
"""

from __future__ import annotations

import math
from typing import Literal

import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import (
    GrowthClassThresholds,
    load_modeling_config,
)
from popintel.exceptions import InputOutOfBoundsError, InsufficientDataError, InvalidYearRangeError

GrowthClass = Literal["negative", "low", "moderate", "high"]


class DemographicAccountingRow(BaseModel):
    """Exact single-year Jan-1 stock / calendar-year flow accounting reconciliation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    year: int
    pop_start: float
    pop_end: float
    births: float
    deaths: float
    natural_increase: float
    net_migrations: float
    expected_pop_end: float
    reconciliation_residual: float
    residual_pct_of_pop: float
    absolute_change: float
    annual_growth_pct: float
    is_fully_estimated: bool
    observation_type_start: str | None = None
    observation_type_end: str | None = None


class DependencyRatios(BaseModel):
    """Age-group population shares (%) and youth / old-age / total dependency ratios."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pop_0_14: float
    pop_15_64: float
    pop_65_plus: float
    total_population: float
    age_0_14_pct: float
    age_15_64_pct: float
    age_65_plus_pct: float
    dependency_ratio_youth: float
    dependency_ratio_old_age: float
    dependency_ratio_total: float


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise InputOutOfBoundsError(f"{name} must be finite, got {value!r}")
    return float(value)


def _require_positive(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val <= 0.0:
        raise InputOutOfBoundsError(f"{name} must be strictly positive, got {val!r}")
    return val


def _require_non_negative(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val < 0.0:
        raise InputOutOfBoundsError(f"{name} must be non-negative, got {val!r}")
    return val


def compute_annual_growth_pct(pop_prev: float, pop_curr: float) -> float:
    """Compute annual population growth rate g_1(t) = 100 * (P(t) / P(t-1) - 1)."""
    prev = _require_positive(pop_prev, "pop_prev")
    curr = _require_non_negative(pop_curr, "pop_curr")
    return 100.0 * (curr / prev - 1.0)


def compute_annualized_growth_pct(
    pop_start: float,
    pop_end: float,
    horizon_years: int,
) -> float:
    """Compute annualized multi-year growth Y(t, h) = 100 * ((P(t+h) / P(t))^(1/h) - 1)."""
    if horizon_years <= 0:
        raise InvalidYearRangeError(f"horizon_years must be > 0, got {horizon_years}")
    start = _require_positive(pop_start, "pop_start")
    end = _require_positive(pop_end, "pop_end")
    return float(100.0 * ((end / start) ** (1.0 / float(horizon_years)) - 1.0))


def compute_growth_acceleration_pp(growth_prev_5y: float, growth_next_5y: float) -> float:
    """Compute 5-year growth acceleration in percentage points: Y(t, 5) - Y(t-5, 5)."""
    prev = _require_finite(growth_prev_5y, "growth_prev_5y")
    nxt = _require_finite(growth_next_5y, "growth_next_5y")
    return nxt - prev


def classify_growth_rate(
    annualized_growth_pct: float,
    *,
    thresholds: GrowthClassThresholds | None = None,
) -> GrowthClass:
    """Classify annualized growth using config thresholds (docs/TRD.md §3.1).

    Exact half-open boundaries:
      - negative: g < negative_lt (0.0)
      - low:      negative_lt <= g < low_lt (1.0)
      - moderate: low_lt <= g < moderate_lt (2.0)
      - high:     g >= moderate_lt (2.0)
    """
    val = _require_finite(annualized_growth_pct, "annualized_growth_pct")
    th = thresholds or load_modeling_config().targets.growth_class_thresholds
    if val < th.negative_lt:
        return "negative"
    if val < th.low_lt:
        return "low"
    if val < th.moderate_lt:
        return "moderate"
    return "high"


def compute_accounting_step(
    *,
    year: int,
    pop_start: float,
    pop_end: float,
    births: float,
    deaths: float,
    net_migrations: float,
    observation_type_start: str | None = None,
    observation_type_end: str | None = None,
    max_estimated_identity_year: int | None = None,
) -> DemographicAccountingRow:
    """Evaluate P(t+1) = P(t) + B(t) - D(t) + NM(t) + A(t) for a single calendar year t.

    Because P(2024) is tagged 'projected' in UN WPP 2024, the last fully estimated
    identity year is hard_observed_cutoff_year - 1 (2022).
    """
    p_start = _require_positive(pop_start, "pop_start")
    p_end = _require_positive(pop_end, "pop_end")
    b = _require_non_negative(births, "births")
    d = _require_non_negative(deaths, "deaths")
    nm = _require_finite(net_migrations, "net_migrations")

    max_est_year = (
        load_modeling_config().temporal_protocol.hard_observed_cutoff_year - 1
        if max_estimated_identity_year is None
        else max_estimated_identity_year
    )

    natural_increase = b - d
    expected_pop_end = p_start + natural_increase + nm
    residual = p_end - expected_pop_end
    residual_pct = 100.0 * residual / p_start
    abs_change = p_end - p_start
    annual_growth = compute_annual_growth_pct(p_start, p_end)

    obs_types_estimated = observation_type_start in (
        None,
        "observed",
        "estimated",
    ) and observation_type_end in (None, "observed", "estimated")
    is_fully_estimated = (year <= max_est_year) and obs_types_estimated

    return DemographicAccountingRow(
        year=int(year),
        pop_start=p_start,
        pop_end=p_end,
        births=b,
        deaths=d,
        natural_increase=natural_increase,
        net_migrations=nm,
        expected_pop_end=expected_pop_end,
        reconciliation_residual=residual,
        residual_pct_of_pop=residual_pct,
        absolute_change=abs_change,
        annual_growth_pct=annual_growth,
        is_fully_estimated=is_fully_estimated,
        observation_type_start=observation_type_start,
        observation_type_end=observation_type_end,
    )


def compute_accounting_series(
    df: pd.DataFrame,
    *,
    estimated_only: bool = True,
    max_estimated_identity_year: int | None = None,
) -> list[DemographicAccountingRow]:
    """Compute consecutive-year accounting rows from a single-country wide DataFrame.

    Required columns: ``year``, ``population_jan1``, ``births``, ``deaths``, ``net_migrants``.
    Optional column: ``observation_type``.

    When ``estimated_only=True`` (default), restricts output to years ``<= 2022`` whose
    both start ``P(t)`` and end ``P(t+1)`` stocks are observed/estimated (per TRD §3.1).
    """
    required = {"year", "population_jan1", "births", "deaths", "net_migrants"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise InsufficientDataError(
            f"Accounting DataFrame missing required columns: {missing_cols}"
        )
    if df.empty:
        return []

    max_est_year = (
        load_modeling_config().temporal_protocol.hard_observed_cutoff_year - 1
        if max_estimated_identity_year is None
        else max_estimated_identity_year
    )

    ordered = df.sort_values("year").reset_index(drop=True)
    has_obs = "observation_type" in ordered.columns
    rows_by_year: dict[int, dict[str, object]] = {}
    for rec in ordered.to_dict(orient="records"):
        yr = int(rec["year"])
        rows_by_year[yr] = rec

    results: list[DemographicAccountingRow] = []
    for yr in sorted(rows_by_year):
        if (yr + 1) not in rows_by_year:
            continue
        cur = rows_by_year[yr]
        nxt = rows_by_year[yr + 1]

        values = (
            cur["population_jan1"],
            nxt["population_jan1"],
            cur["births"],
            cur["deaths"],
            cur["net_migrants"],
        )
        if any(pd.isna(v) for v in values):
            continue

        obs_start = (
            str(cur["observation_type"]) if has_obs and pd.notna(cur["observation_type"]) else None
        )
        obs_end = (
            str(nxt["observation_type"]) if has_obs and pd.notna(nxt["observation_type"]) else None
        )

        step = compute_accounting_step(
            year=yr,
            pop_start=float(cur["population_jan1"]),  # type: ignore[arg-type]
            pop_end=float(nxt["population_jan1"]),  # type: ignore[arg-type]
            births=float(cur["births"]),  # type: ignore[arg-type]
            deaths=float(cur["deaths"]),  # type: ignore[arg-type]
            net_migrations=float(cur["net_migrants"]),  # type: ignore[arg-type]
            observation_type_start=obs_start,
            observation_type_end=obs_end,
            max_estimated_identity_year=max_est_year,
        )
        if estimated_only and not step.is_fully_estimated:
            continue
        results.append(step)

    return results


def compute_dependency_ratios(
    pop_0_14: float,
    pop_15_64: float,
    pop_65_plus: float,
) -> DependencyRatios:
    """Compute age-group shares (%) and youth / old-age / total dependency ratios (TRD §3.1)."""
    p_young = _require_non_negative(pop_0_14, "pop_0_14")
    p_work = _require_positive(pop_15_64, "pop_15_64")
    p_old = _require_non_negative(pop_65_plus, "pop_65_plus")

    total = p_young + p_work + p_old
    if total <= 0.0:
        raise InputOutOfBoundsError("Total population must be strictly positive")

    return DependencyRatios(
        pop_0_14=p_young,
        pop_15_64=p_work,
        pop_65_plus=p_old,
        total_population=total,
        age_0_14_pct=100.0 * p_young / total,
        age_15_64_pct=100.0 * p_work / total,
        age_65_plus_pct=100.0 * p_old / total,
        dependency_ratio_youth=100.0 * p_young / p_work,
        dependency_ratio_old_age=100.0 * p_old / p_work,
        dependency_ratio_total=100.0 * (p_young + p_old) / p_work,
    )


def compute_dependency_ratios_from_cohorts(cohorts_df: pd.DataFrame) -> DependencyRatios:
    """Aggregate single-year age cohorts (ages 0..100+) into shares and dependency ratios."""
    required = {"age_year", "population"}
    missing = sorted(required - set(cohorts_df.columns))
    if missing:
        raise InsufficientDataError(f"Cohorts DataFrame missing required columns: {missing}")
    if cohorts_df.empty:
        raise InsufficientDataError("Cannot compute dependency ratios from empty cohorts DataFrame")

    ages = cohorts_df["age_year"]
    pops = cohorts_df["population"]
    if bool(pops.isna().any()):
        raise InputOutOfBoundsError("Cohorts DataFrame contains missing population values")

    pop_0_14 = float(pops.loc[(ages >= 0) & (ages <= 14)].sum())
    pop_15_64 = float(pops.loc[(ages >= 15) & (ages <= 64)].sum())
    pop_65_plus = float(pops.loc[ages >= 65].sum())
    return compute_dependency_ratios(pop_0_14, pop_15_64, pop_65_plus)
