"""Pure vectorized NumPy Leslie cohort-component simulator & scenario engine (T2.1–T2.2 / FORE-01).

Conventions (docs/TRD.md §4 & ADR-017 / ADR-023):
  - State vectors are Jan-1 stocks in persons for single-year ages 0..A (A = 100 -> 100+).
  - Ageing uses life-table stock ratios:
      * S(x) = L(x+1) / L(x) for interior ages 0 <= x <= A - 2
      * S(A - 1) = S(A) = T(A) / T(A - 1) for the open-ended top-age closure
      * Birth survival s_birth = L(0) / l(0)
  - Births use mid-year female exposure 0.5 * (N_t^F(x) + N_{t+1}^F(x)) over ages x >= 1
    (ages 15..49 in 101-age models) with country-year SRB (males per 100 females).
  - Net migration is applied at end-of-period after survival; any negative post-migration cells
    are clamped to >= 0.0 and reported explicitly on StepResult (zero silent loss).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from popintel.config import (
    ModelingConfig,
    SourcesConfig,
    load_modeling_config,
    load_sources_config,
)
from popintel.data.adapters.un_wpp import build_migration_age_sex_weights
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    InvalidYearRangeError,
    UnknownCountryCodeError,
)

FloatArray = NDArray[np.float64]

_ISO3_RE = re.compile(r"^[A-Z]{3}$")
_MIN_HAZARD_K = 1e-4
_MAX_HAZARD_K = 20.0
_BISECTION_ITERS = 64


@dataclass(frozen=True, slots=True)
class StepRates:
    """Single-year demographic rate schedule fed into one Leslie projection step."""

    asfr_per_1000: FloatArray
    survival_male: FloatArray
    survival_female: FloatArray
    s_birth_male: float
    s_birth_female: float
    srb_males_per_100_females: float
    net_migration_male: FloatArray
    net_migration_female: FloatArray


@dataclass(frozen=True, slots=True)
class CohortState:
    """Complete single-year age-sex population state plus one-year rate schedules."""

    pop_male: FloatArray
    pop_female: FloatArray
    asfr_per_1000: FloatArray
    survival_male: FloatArray
    survival_female: FloatArray
    s_birth_male: float
    s_birth_female: float
    srb_males_per_100_females: float
    net_migration_male: FloatArray
    net_migration_female: FloatArray

    def rates(self) -> StepRates:
        """Extract the rate schedules from this CohortState."""
        return StepRates(
            asfr_per_1000=self.asfr_per_1000,
            survival_male=self.survival_male,
            survival_female=self.survival_female,
            s_birth_male=self.s_birth_male,
            s_birth_female=self.s_birth_female,
            srb_males_per_100_females=self.srb_males_per_100_females,
            net_migration_male=self.net_migration_male,
            net_migration_female=self.net_migration_female,
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    """Exact next-year age-sex stocks, demographic flows, and observable clamping diagnostics."""

    pop_male: FloatArray
    pop_female: FloatArray
    total_population: float
    births_male: float
    births_female: float
    births_total: float
    deaths_male: float
    deaths_female: float
    deaths_total: float
    net_migration_requested: float
    net_migration_applied: float
    clamped_deficit_male: float
    clamped_deficit_female: float
    clamped_deficit_total: float
    clamped_cell_count: int


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Multi-year trajectory returned by project_cohorts()."""

    pop_male_by_year: FloatArray
    pop_female_by_year: FloatArray
    total_population_by_year: FloatArray
    steps: tuple[StepResult, ...]
    total_clamped_deficit: float


@dataclass(frozen=True, slots=True)
class ScenarioParams:
    """Config-bounded scenario parameters for deterministic cohort-component projections (T2.2)."""

    horizon_years: int = 30
    tfr_target: float | None = None
    tfr_convergence_years: int = 15
    life_expectancy_delta_years: float = 0.0
    mortality_convergence_years: int = 15
    migration_multiplier: float = 1.0
    annual_migration_shock_persons: float = 0.0

    def __post_init__(self) -> None:
        cfg = load_modeling_config().cohort_simulator
        bounds = cfg.input_bounds

        if self.horizon_years < 1 or self.horizon_years > cfg.max_horizon_years:
            raise InputOutOfBoundsError(
                f"horizon_years must be in [1, {cfg.max_horizon_years}], got {self.horizon_years}"
            )
        if self.tfr_target is not None:
            lo, hi = bounds.tfr_target
            if not math.isfinite(self.tfr_target) or not (lo <= self.tfr_target <= hi):
                raise InputOutOfBoundsError(
                    f"tfr_target must lie in [{lo}, {hi}], got {self.tfr_target!r}"
                )
        tfr_c_lo, tfr_c_hi = bounds.tfr_convergence_years
        if not (tfr_c_lo <= self.tfr_convergence_years <= tfr_c_hi):
            raise InputOutOfBoundsError(
                f"tfr_convergence_years must lie in [{tfr_c_lo}, {tfr_c_hi}], "
                f"got {self.tfr_convergence_years}"
            )
        if not (tfr_c_lo <= self.mortality_convergence_years <= tfr_c_hi):
            raise InputOutOfBoundsError(
                f"mortality_convergence_years must lie in [{tfr_c_lo}, {tfr_c_hi}], "
                f"got {self.mortality_convergence_years}"
            )
        le_lo, le_hi = bounds.life_expectancy_delta_years
        if not math.isfinite(self.life_expectancy_delta_years) or not (
            le_lo <= self.life_expectancy_delta_years <= le_hi
        ):
            raise InputOutOfBoundsError(
                f"life_expectancy_delta_years must lie in [{le_lo}, {le_hi}], "
                f"got {self.life_expectancy_delta_years!r}"
            )
        mm_lo, mm_hi = bounds.migration_multiplier
        if not math.isfinite(self.migration_multiplier) or not (
            mm_lo <= self.migration_multiplier <= mm_hi
        ):
            raise InputOutOfBoundsError(
                f"migration_multiplier must lie in [{mm_lo}, {mm_hi}], "
                f"got {self.migration_multiplier!r}"
            )
        ms_lo, ms_hi = bounds.annual_migration_shock_persons
        if not math.isfinite(self.annual_migration_shock_persons) or not (
            ms_lo <= self.annual_migration_shock_persons <= ms_hi
        ):
            raise InputOutOfBoundsError(
                f"annual_migration_shock_persons must lie in [{ms_lo}, {ms_hi}], "
                f"got {self.annual_migration_shock_persons!r}"
            )


@dataclass(frozen=True, slots=True)
class OriginCohortBundle:
    """Loaded country origin state with exact provenance metadata for simulation & momentum."""

    iso3: str
    country_name: str
    origin_year: int
    origin_observation_type: str
    state: CohortState
    baseline_net_migration_total: float
    migration_window_years: tuple[int, int]
    tfr_origin: float
    nrr_origin: float | None
    srb_source: str
    s_birth_method: str
    source_id: str
    variant: str


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """Full scenario projection accompanied by echoed assumptions and year/TFR paths."""

    origin_year: int
    years: tuple[int, ...]
    tfr_path: tuple[float, ...]
    params: ScenarioParams
    projection: ProjectionResult
    assumptions: tuple[str, ...]


def _as_1d_float64(arr: FloatArray, name: str, expected_len: int | None = None) -> FloatArray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise InputOutOfBoundsError(f"{name} must be a 1D array, got ndim={out.ndim}")
    if expected_len is None:
        if out.shape[0] < 3:
            raise InputOutOfBoundsError(f"{name} must have at least 3 age bins, got {out.shape[0]}")
    elif out.shape[0] != expected_len:
        raise InputOutOfBoundsError(
            f"{name} length ({out.shape[0]}) does not match age dimension ({expected_len})"
        )
    if not bool(np.all(np.isfinite(out))):
        raise InputOutOfBoundsError(f"{name} contains non-finite values (NaN/inf)")
    return out


def _require_unit_prob(value: float, name: str) -> float:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise InputOutOfBoundsError(f"{name} must be finite in [0.0, 1.0], got {value!r}")
    return float(value)


def _validate_rates(
    rates: StepRates, n_ages: int
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    float,
    float,
    float,
    FloatArray,
    FloatArray,
]:
    asfr = _as_1d_float64(rates.asfr_per_1000, "asfr_per_1000", n_ages)
    if bool(np.any(asfr < 0.0)):
        raise InputOutOfBoundsError("asfr_per_1000 must be non-negative")
    if float(asfr[0]) != 0.0:
        raise InputOutOfBoundsError("asfr_per_1000[0] must be 0.0 (age 0 cannot bear births)")

    surv_m = _as_1d_float64(rates.survival_male, "survival_male", n_ages)
    surv_f = _as_1d_float64(rates.survival_female, "survival_female", n_ages)
    if bool(np.any((surv_m < 0.0) | (surv_m > 1.0))):
        raise InputOutOfBoundsError("survival_male values must lie in [0.0, 1.0]")
    if bool(np.any((surv_f < 0.0) | (surv_f > 1.0))):
        raise InputOutOfBoundsError("survival_female values must lie in [0.0, 1.0]")

    s_birth_m = _require_unit_prob(rates.s_birth_male, "s_birth_male")
    s_birth_f = _require_unit_prob(rates.s_birth_female, "s_birth_female")

    srb = float(rates.srb_males_per_100_females)
    if not math.isfinite(srb) or srb <= 0.0:
        raise InputOutOfBoundsError(
            f"srb_males_per_100_females must be finite and > 0, got {srb!r}"
        )

    mig_m = _as_1d_float64(rates.net_migration_male, "net_migration_male", n_ages)
    mig_f = _as_1d_float64(rates.net_migration_female, "net_migration_female", n_ages)
    return asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f


def _step_validated(
    pop_m: FloatArray,
    pop_f: FloatArray,
    asfr: FloatArray,
    surv_m: FloatArray,
    surv_f: FloatArray,
    s_birth_m: float,
    s_birth_f: float,
    srb: float,
    mig_m: FloatArray,
    mig_f: FloatArray,
) -> StepResult:
    n_ages = pop_m.shape[0]
    top = n_ages - 1

    # 1. Age stocks from Jan-1(t) to Jan-1(t+1) using stock-to-stock survival ratios (ADR-023).
    survived_m = np.empty(n_ages, dtype=np.float64)
    survived_f = np.empty(n_ages, dtype=np.float64)
    survived_m[0] = 0.0
    survived_f[0] = 0.0
    survived_m[1:top] = pop_m[: top - 1] * surv_m[: top - 1]
    survived_f[1:top] = pop_f[: top - 1] * surv_f[: top - 1]
    survived_m[top] = pop_m[top - 1] * surv_m[top - 1] + pop_m[top] * surv_m[top]
    survived_f[top] = pop_f[top - 1] * surv_f[top - 1] + pop_f[top] * surv_f[top]

    # 2. Apply end-of-period migration for ages 1..top and clamp at >= 0.0.
    raw_m = np.empty(n_ages, dtype=np.float64)
    raw_f = np.empty(n_ages, dtype=np.float64)
    next_m = np.empty(n_ages, dtype=np.float64)
    next_f = np.empty(n_ages, dtype=np.float64)

    raw_m[1:] = survived_m[1:] + mig_m[1:]
    raw_f[1:] = survived_f[1:] + mig_f[1:]
    next_m[1:] = np.maximum(raw_m[1:], 0.0)
    next_f[1:] = np.maximum(raw_f[1:], 0.0)

    # 3. Compute calendar-year births from mid-year female exposure over ages 1..top.
    exposure_f = 0.5 * (pop_f[1:] + next_f[1:])
    births_total = float(np.dot(asfr[1:] * 1e-3, exposure_f))
    denom = 100.0 + srb
    births_m = births_total * (srb / denom)
    births_f = births_total * (100.0 / denom)

    # 4. Populate age-0 stocks from survived births + age-0 end-of-period migrants, clamped >= 0.
    raw_m[0] = births_m * s_birth_m + mig_m[0]
    raw_f[0] = births_f * s_birth_f + mig_f[0]
    next_m[0] = max(float(raw_m[0]), 0.0)
    next_f[0] = max(float(raw_f[0]), 0.0)

    # 5. Observable clamping diagnostics and exact flow accounting.
    clamped_m = float(np.sum(np.maximum(-raw_m, 0.0)))
    clamped_f = float(np.sum(np.maximum(-raw_f, 0.0)))
    clamped_total = clamped_m + clamped_f
    clamped_cells = int(np.count_nonzero(raw_m < 0.0) + np.count_nonzero(raw_f < 0.0))

    deaths_m = float(pop_m.sum() - survived_m[1:].sum() + births_m * (1.0 - s_birth_m))
    deaths_f = float(pop_f.sum() - survived_f[1:].sum() + births_f * (1.0 - s_birth_f))
    deaths_total = deaths_m + deaths_f

    mig_req = float(mig_m.sum() + mig_f.sum())
    mig_applied = mig_req + clamped_total
    total_pop = float(next_m.sum() + next_f.sum())

    return StepResult(
        pop_male=next_m,
        pop_female=next_f,
        total_population=total_pop,
        births_male=births_m,
        births_female=births_f,
        births_total=births_total,
        deaths_male=deaths_m,
        deaths_female=deaths_f,
        deaths_total=deaths_total,
        net_migration_requested=mig_req,
        net_migration_applied=mig_applied,
        clamped_deficit_male=clamped_m,
        clamped_deficit_female=clamped_f,
        clamped_deficit_total=clamped_total,
        clamped_cell_count=clamped_cells,
    )


def step_cohort_matrix(state: CohortState) -> StepResult:
    """Advance an age-sex population state by exactly one year (Jan-1 t -> Jan-1 t+1)."""
    pop_m = _as_1d_float64(state.pop_male, "pop_male")
    n_ages = pop_m.shape[0]
    pop_f = _as_1d_float64(state.pop_female, "pop_female", n_ages)
    if bool(np.any(pop_m < 0.0)):
        raise InputOutOfBoundsError("pop_male must be non-negative")
    if bool(np.any(pop_f < 0.0)):
        raise InputOutOfBoundsError("pop_female must be non-negative")

    asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f = _validate_rates(
        state.rates(), n_ages
    )
    return _step_validated(
        pop_m, pop_f, asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f
    )


def project_cohorts(
    initial_state: CohortState,
    horizon_years: int,
    *,
    step_schedules: Sequence[StepRates] | None = None,
) -> ProjectionResult:
    """Project single-year age-sex cohorts over horizon_years steps (pure NumPy).

    When step_schedules is None, holds the initial state's rates frozen across all steps.
    When supplied, len(step_schedules) must equal horizon_years.
    """
    if horizon_years <= 0:
        raise InvalidYearRangeError(f"horizon_years must be > 0, got {horizon_years}")

    pop_m = _as_1d_float64(initial_state.pop_male, "pop_male")
    n_ages = pop_m.shape[0]
    pop_f = _as_1d_float64(initial_state.pop_female, "pop_female", n_ages)
    if bool(np.any(pop_m < 0.0)):
        raise InputOutOfBoundsError("pop_male must be non-negative")
    if bool(np.any(pop_f < 0.0)):
        raise InputOutOfBoundsError("pop_female must be non-negative")

    if step_schedules is not None and len(step_schedules) != horizon_years:
        raise InputOutOfBoundsError(
            f"step_schedules length ({len(step_schedules)}) must match "
            f"horizon_years ({horizon_years})"
        )

    pop_m_hist = np.empty((horizon_years + 1, n_ages), dtype=np.float64)
    pop_f_hist = np.empty((horizon_years + 1, n_ages), dtype=np.float64)
    totals = np.empty(horizon_years + 1, dtype=np.float64)

    pop_m_hist[0] = pop_m
    pop_f_hist[0] = pop_f
    totals[0] = float(pop_m.sum() + pop_f.sum())

    frozen_rates = (
        _validate_rates(initial_state.rates(), n_ages) if step_schedules is None else None
    )
    steps: list[StepResult] = []
    cur_m = pop_m
    cur_f = pop_f
    total_clamped = 0.0

    for t in range(horizon_years):
        if frozen_rates is not None:
            asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f = frozen_rates
        else:
            assert step_schedules is not None
            asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f = _validate_rates(
                step_schedules[t], n_ages
            )
        step = _step_validated(
            cur_m, cur_f, asfr, surv_m, surv_f, s_birth_m, s_birth_f, srb, mig_m, mig_f
        )
        steps.append(step)
        cur_m = step.pop_male
        cur_f = step.pop_female
        pop_m_hist[t + 1] = cur_m
        pop_f_hist[t + 1] = cur_f
        totals[t + 1] = step.total_population
        total_clamped += step.clamped_deficit_total

    return ProjectionResult(
        pop_male_by_year=pop_m_hist,
        pop_female_by_year=pop_f_hist,
        total_population_by_year=totals,
        steps=tuple(steps),
        total_clamped_deficit=total_clamped,
    )


# ---------------------------------------------------------------------------
# T2.2 — Life-table e0 / S_birth algebra, hazard scaling & scenario builders
# ---------------------------------------------------------------------------


def compute_life_expectancy_from_stock_ratios(
    survival_ratios: FloatArray,
    s_birth: float,
) -> float:
    """Compute e0 from stock ratios S(0..A-2)=L(x+1)/L(x), r=T(A)/T(A-1), and s_birth=L(0)/l(0)."""
    surv = _as_1d_float64(survival_ratios, "survival_ratios")
    if bool(np.any((surv < 0.0) | (surv > 1.0))):
        raise InputOutOfBoundsError("survival_ratios must lie in [0.0, 1.0]")
    sb = _require_unit_prob(s_birth, "s_birth")
    r = float(surv[-1])
    if r >= 1.0:
        raise InputOutOfBoundsError(f"Open-age closure ratio r must be < 1.0, got {r!r}")

    cum_prod = np.cumprod(surv[:-2])
    c_factor = 1.0 + float(np.sum(cum_prod)) + float(cum_prod[-1]) * (r / (1.0 - r))
    return float(sb * c_factor)


def derive_s_birth_from_e0(
    survival_ratios: FloatArray,
    e0: float | None,
    *,
    fallback_imr_per_1000: float | None = None,
) -> float:
    """Recover exact S_birth = L(0)/l(0) = e0 / C(S) from stock ratios + sex-specific e0.

    Falls back to 1 - 0.85 * (IMR / 1000) only if sex-specific e0 is missing.
    """
    if e0 is not None:
        if not math.isfinite(e0) or e0 <= 0.0:
            raise InputOutOfBoundsError(f"e0 must be finite and > 0, got {e0!r}")
        c_factor = compute_life_expectancy_from_stock_ratios(survival_ratios, 1.0)
        if c_factor <= 0.0:
            raise InputOutOfBoundsError("Invalid survival schedule yielded non-positive C(S)")
        return float(min(1.0, max(0.0, float(e0) / c_factor)))

    if fallback_imr_per_1000 is not None:
        imr = float(fallback_imr_per_1000)
        if not math.isfinite(imr) or not (0.0 <= imr <= 1000.0):
            raise InputOutOfBoundsError(f"fallback_imr_per_1000 must lie in [0, 1000], got {imr!r}")
        return float(min(1.0, max(0.0, 1.0 - 0.85 * (imr / 1000.0))))

    raise InsufficientDataError(
        "Cannot derive s_birth: both sex-specific e0 and infant_mortality_per_1000 are missing"
    )


def scale_survival_for_e0_delta(
    survival_ratios: FloatArray,
    s_birth: float,
    delta_years: float,
) -> tuple[FloatArray, float, float]:
    """Scale stock survival ratios via proportional hazards S'(x)=S(x)^k to shift e0 by delta.

    Short-circuits delta_years == 0.0 with zero numerical drift, dynamically expands the
    bisection bracket within [1e-4, 20.0] if needed, and rejects impossible targets e0+delta <= 0.
    """
    surv = _as_1d_float64(survival_ratios, "survival_ratios")
    sb = _require_unit_prob(s_birth, "s_birth")
    if not math.isfinite(delta_years):
        raise InputOutOfBoundsError(f"delta_years must be finite, got {delta_years!r}")

    if delta_years == 0.0:
        return surv.copy(), sb, 1.0

    e0_base = compute_life_expectancy_from_stock_ratios(surv, sb)
    target_e0 = e0_base + float(delta_years)
    if target_e0 <= 0.0:
        raise InputOutOfBoundsError(
            f"Requested life expectancy shift ({delta_years:+.2f}y) produces non-positive "
            f"target e0 ({target_e0:.2f}y from base {e0_base:.2f}y)"
        )

    # Precompute log survival once so bisection evaluates exp(k * log_s) with zero re-validation.
    pos_mask = surv > 0.0
    log_surv = np.zeros_like(surv)
    log_surv[pos_mask] = np.log(surv[pos_mask])
    log_sb = math.log(sb) if sb > 0.0 else -math.inf

    def _scaled_fast(k_val: float) -> tuple[FloatArray, float]:
        s_k = np.zeros_like(surv)
        s_k[pos_mask] = np.exp(k_val * log_surv[pos_mask])
        if float(s_k[-1]) >= 1.0 - 1e-12:
            s_k[-1] = 1.0 - 1e-12
            s_k[-2] = 1.0 - 1e-12
        sb_k = math.exp(k_val * log_sb) if sb > 0.0 else 0.0
        return s_k, sb_k

    def _eval_e0_fast(k_val: float) -> float:
        s_k, sb_k = _scaled_fast(k_val)
        r = float(s_k[-1])
        cum_prod = np.cumprod(s_k[:-2])
        c_factor = 1.0 + float(np.sum(cum_prod)) + float(cum_prod[-1]) * (r / (1.0 - r))
        return sb_k * c_factor

    # e0(k) is strictly decreasing in k: smaller k -> higher survival -> higher e0.
    k_lo, k_hi = 0.05, 5.0
    e0_hi_bound = _eval_e0_fast(k_lo)
    while e0_hi_bound < target_e0 and k_lo > _MIN_HAZARD_K:
        k_lo = max(_MIN_HAZARD_K, k_lo * 0.5)
        e0_hi_bound = _eval_e0_fast(k_lo)

    e0_lo_bound = _eval_e0_fast(k_hi)
    while e0_lo_bound > target_e0 and k_hi < _MAX_HAZARD_K:
        k_hi = min(_MAX_HAZARD_K, k_hi * 2.0)
        e0_lo_bound = _eval_e0_fast(k_hi)

    if not (e0_lo_bound <= target_e0 <= e0_hi_bound):
        raise InputOutOfBoundsError(
            f"Target e0 ({target_e0:.2f}y) cannot be bracketed within hazard scale "
            f"[{_MIN_HAZARD_K}, {_MAX_HAZARD_K}] "
            f"(reachable: [{e0_lo_bound:.2f}, {e0_hi_bound:.2f}])"
        )

    k_mid = 1.0
    for _ in range(_BISECTION_ITERS):
        k_mid = 0.5 * (k_lo + k_hi)
        e0_mid = _eval_e0_fast(k_mid)
        if abs(e0_mid - target_e0) <= 1e-7:
            break
        if e0_mid > target_e0:
            k_lo = k_mid
        else:
            k_hi = k_mid

    final_surv, final_sb = _scaled_fast(k_mid)
    return final_surv, final_sb, float(k_mid)


def build_tfr_path(
    *,
    tfr_0: float,
    tfr_target: float | None,
    horizon_years: int,
    convergence_years: int,
) -> FloatArray:
    """Build annual TFR path moving linearly from tfr_0 to tfr_target over convergence_years."""
    if horizon_years <= 0:
        raise InvalidYearRangeError(f"horizon_years must be > 0, got {horizon_years}")
    if convergence_years <= 0:
        raise InputOutOfBoundsError(f"convergence_years must be > 0, got {convergence_years}")
    if not math.isfinite(tfr_0) or tfr_0 < 0.0:
        raise InputOutOfBoundsError(f"tfr_0 must be finite and >= 0, got {tfr_0!r}")

    if tfr_target is None:
        return np.full(horizon_years, float(tfr_0), dtype=np.float64)

    if not math.isfinite(tfr_target) or tfr_target < 0.0:
        raise InputOutOfBoundsError(f"tfr_target must be finite and >= 0, got {tfr_target!r}")

    steps = np.arange(1, horizon_years + 1, dtype=np.float64)
    frac = np.minimum(steps / float(convergence_years), 1.0)
    return float(tfr_0) + frac * (float(tfr_target) - float(tfr_0))


def build_migration_vectors(
    total_net_migrants: float,
    *,
    modeling_cfg: ModelingConfig | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Distribute total annual net migrants across ages 0..age_max x M/F via config schedule."""
    if not math.isfinite(total_net_migrants):
        raise InputOutOfBoundsError(
            f"total_net_migrants must be finite, got {total_net_migrants!r}"
        )
    cfg = modeling_cfg or load_modeling_config()
    n_ages = cfg.cohort_simulator.age_max + 1
    weights = build_migration_age_sex_weights(cfg)

    mig_m = np.zeros(n_ages, dtype=np.float64)
    mig_f = np.zeros(n_ages, dtype=np.float64)
    for age, sex, weight in weights:
        if sex == "M":
            mig_m[age] = total_net_migrants * weight
        else:
            mig_f[age] = total_net_migrants * weight
    return mig_m, mig_f


def build_scenario_schedules(
    base_state: CohortState,
    params: ScenarioParams,
    *,
    baseline_net_migration_total: float,
    modeling_cfg: ModelingConfig | None = None,
) -> tuple[list[StepRates], FloatArray]:
    """Generate year-by-year StepRates and TFR path for a ScenarioParams configuration."""
    cfg = modeling_cfg or load_modeling_config()
    base_asfr = _as_1d_float64(base_state.asfr_per_1000, "asfr_per_1000")
    tfr_0 = float(np.sum(base_asfr) / 1000.0)

    if tfr_0 == 0.0 and params.tfr_target is not None and params.tfr_target > 0.0:
        raise InputOutOfBoundsError(
            "Cannot scale frozen ASFR age shape when base sum(ASFR) == 0.0 and tfr_target > 0"
        )

    tfr_path = build_tfr_path(
        tfr_0=tfr_0,
        tfr_target=params.tfr_target,
        horizon_years=params.horizon_years,
        convergence_years=params.tfr_convergence_years,
    )

    scenario_total_mig = float(params.migration_multiplier) * float(
        baseline_net_migration_total
    ) + float(params.annual_migration_shock_persons)
    mig_m, mig_f = build_migration_vectors(scenario_total_mig, modeling_cfg=cfg)

    schedules: list[StepRates] = []
    cached_m: dict[float, tuple[FloatArray, float]] = {}
    cached_f: dict[float, tuple[FloatArray, float]] = {}
    for step_idx in range(params.horizon_years):
        tfr_t = float(tfr_path[step_idx])
        asfr_t = np.zeros_like(base_asfr) if tfr_0 == 0.0 else base_asfr * (tfr_t / tfr_0)

        mort_frac = min(float(step_idx + 1) / float(params.mortality_convergence_years), 1.0)
        delta_t = float(params.life_expectancy_delta_years) * mort_frac
        if delta_t not in cached_m:
            sm, sbm, _ = scale_survival_for_e0_delta(
                base_state.survival_male, base_state.s_birth_male, delta_t
            )
            sf, sbf, _ = scale_survival_for_e0_delta(
                base_state.survival_female, base_state.s_birth_female, delta_t
            )
            cached_m[delta_t] = (sm, sbm)
            cached_f[delta_t] = (sf, sbf)
        surv_m_t, sb_m_t = cached_m[delta_t]
        surv_f_t, sb_f_t = cached_f[delta_t]

        schedules.append(
            StepRates(
                asfr_per_1000=asfr_t,
                survival_male=surv_m_t,
                survival_female=surv_f_t,
                s_birth_male=sb_m_t,
                s_birth_female=sb_f_t,
                srb_males_per_100_females=base_state.srb_males_per_100_females,
                net_migration_male=mig_m,
                net_migration_female=mig_f,
            )
        )
    return schedules, tfr_path


def run_cohort_scenario(
    base_state: CohortState,
    params: ScenarioParams,
    *,
    origin_year: int,
    baseline_net_migration_total: float,
    migration_window_years: tuple[int, int] | None = None,
    origin_observation_type: str = "estimated",
    srb_source: str = "country_year_un_srb",
    s_birth_method: str = "exact_e0_over_C(S)",
    modeling_cfg: ModelingConfig | None = None,
    sources_cfg: SourcesConfig | None = None,
) -> ScenarioResult:
    """Execute a full bounded cohort-component scenario and echo all modeling assumptions."""
    mod_cfg = modeling_cfg or load_modeling_config()
    src_cfg = sources_cfg or load_sources_config()

    proj_end = src_cfg.un_wpp_2024.projection_end_year
    if origin_year + params.horizon_years > proj_end:
        raise InputOutOfBoundsError(
            f"origin_year ({origin_year}) + horizon_years ({params.horizon_years}) = "
            f"{origin_year + params.horizon_years} exceeds UN projection end ({proj_end})"
        )

    schedules, tfr_path = build_scenario_schedules(
        base_state,
        params,
        baseline_net_migration_total=baseline_net_migration_total,
        modeling_cfg=mod_cfg,
    )
    projection = project_cohorts(
        base_state,
        params.horizon_years,
        step_schedules=schedules,
    )

    tfr_0 = float(np.sum(base_state.asfr_per_1000) / 1000.0)
    mig_win_str = (
        f"{migration_window_years[0]}-{migration_window_years[1]}"
        if migration_window_years is not None
        else f"trailing {mod_cfg.cohort_simulator.migration_baseline_window_years}y"
    )
    mig_shares = mod_cfg.cohort_simulator.migration_age_schedule.band_shares
    assumptions = (
        f"Origin year {origin_year} stock observation_type='{origin_observation_type}' "
        f"(Jan-1 stocks in persons; open-age 100+ closure T100/T99, ADR-023).",
        f"Fertility: frozen origin ASFR age shape (no tempo shifts); TFR moves linearly from "
        f"{tfr_0:.3f} to "
        f"{params.tfr_target if params.tfr_target is not None else tfr_0:.3f} over "
        f"{params.tfr_convergence_years}y then holds.",
        f"Mortality: proportional hazard scaling S'(x)=S(x)^k by bisection targeting "
        f"e0 delta={params.life_expectancy_delta_years:+.2f}y over "
        f"{params.mortality_convergence_years}y; S_birth derived via {s_birth_method}.",
        f"Births sex split: SRB={base_state.srb_males_per_100_females:.2f} males per 100 females "
        f"({srb_source}).",
        f"Migration: baseline trailing mean over {mig_win_str} "
        f"({baseline_net_migration_total:,.0f} persons/yr) x {params.migration_multiplier:.2f} "
        f"+ shock {params.annual_migration_shock_persons:+,.0f} persons/yr, split end-of-period "
        f"across ages using configured piecewise schedule {mig_shares} (50/50 M/F; assumption, "
        f"not UN age-specific migration data).",
    )

    return ScenarioResult(
        origin_year=origin_year,
        years=tuple(range(origin_year, origin_year + params.horizon_years + 1)),
        tfr_path=tuple(float(v) for v in tfr_path),
        params=params,
        projection=projection,
        assumptions=assumptions,
    )


def load_origin_cohort_state(
    store: PopIntelStore,
    iso3: str,
    origin_year: int,
    *,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
    modeling_cfg: ModelingConfig | None = None,
) -> OriginCohortBundle:
    """Load an origin country-year CohortState + metadata from DuckDB via parameterized SQL."""
    code = iso3.strip().upper()
    if not _ISO3_RE.match(code):
        raise UnknownCountryCodeError(f"Invalid ISO-3 country code: {iso3!r}")

    country_row = store.execute(
        "SELECT country_name FROM countries WHERE iso3 = ?",
        [code],
    ).fetchone()
    if country_row is None:
        raise UnknownCountryCodeError(f"Unknown country code: {code!r}", details={"iso3": code})
    country_name = str(country_row[0])

    mod_cfg = modeling_cfg or load_modeling_config()
    age_max = mod_cfg.cohort_simulator.age_max
    n_ages = age_max + 1

    cohort_rows = store.execute(
        """
        SELECT age_year, sex, population, asfr_per_1000, survival_ratio, observation_type
        FROM country_age_sex_cohorts
        WHERE iso3 = ?
          AND year = ?
          AND source_id = ?
          AND variant = ?
        ORDER BY sex, age_year
        """,
        [code, origin_year, source_id, variant],
    ).fetchall()

    if len(cohort_rows) != 2 * n_ages:
        raise InsufficientDataError(
            f"Incomplete origin cohorts for {code} in {origin_year}: "
            f"expected {2 * n_ages} rows, found {len(cohort_rows)}",
            details={"iso3": code, "origin_year": origin_year},
        )

    pop_m = np.zeros(n_ages, dtype=np.float64)
    pop_f = np.zeros(n_ages, dtype=np.float64)
    asfr = np.zeros(n_ages, dtype=np.float64)
    surv_m = np.full(n_ages, np.nan, dtype=np.float64)
    surv_f = np.full(n_ages, np.nan, dtype=np.float64)
    obs_types: set[str] = set()

    for age_yr, sex, pop_val, asfr_val, surv_val, obs_val in cohort_rows:
        age = int(age_yr)
        obs_types.add(str(obs_val))
        if sex == "M":
            pop_m[age] = float(pop_val)
            if surv_val is not None:
                surv_m[age] = float(surv_val)
        elif sex == "F":
            pop_f[age] = float(pop_val)
            if asfr_val is not None:
                asfr[age] = float(asfr_val)
            if surv_val is not None:
                surv_f[age] = float(surv_val)

    if bool(np.any(np.isnan(surv_m))) or bool(np.any(np.isnan(surv_f))):
        raise InsufficientDataError(
            f"Missing survival_ratio schedule for {code} in {origin_year} "
            f"(complete life tables cover historical years <= 2023 only).",
            details={"iso3": code, "origin_year": origin_year},
        )

    # Fetch origin demographic indicators (sex-specific e0, IMR, SRB, NRR, TFR).
    ind_rows = store.execute(
        """
        SELECT indicator_id, value
        FROM country_demographics
        WHERE iso3 = ?
          AND year = ?
          AND source_id = ?
          AND variant = ?
          AND indicator_id IN (
              'life_expectancy_male',
              'life_expectancy_female',
              'infant_mortality_per_1000',
              'srb',
              'nrr',
              'tfr'
          )
        """,
        [code, origin_year, source_id, variant],
    ).fetchall()
    ind_map = {str(r[0]): (None if r[1] is None else float(r[1])) for r in ind_rows}

    e0_m = ind_map.get("life_expectancy_male")
    e0_f = ind_map.get("life_expectancy_female")
    imr = ind_map.get("infant_mortality_per_1000")

    if e0_m is not None and e0_f is not None:
        s_birth_m = derive_s_birth_from_e0(surv_m, e0_m)
        s_birth_f = derive_s_birth_from_e0(surv_f, e0_f)
        s_birth_method = "exact_e0_over_C(S)"
    else:
        # Synthetic fixtures or partial datasets may carry life_expectancy_both or IMR only.
        both_row = store.execute(
            """
            SELECT value FROM country_demographics
            WHERE iso3 = ? AND year = ? AND source_id = ? AND variant = ?
              AND indicator_id = 'life_expectancy_both'
            """,
            [code, origin_year, source_id, variant],
        ).fetchone()
        e0_both = None if (both_row is None or both_row[0] is None) else float(both_row[0])
        if e0_both is not None:
            s_birth_m = derive_s_birth_from_e0(surv_m, e0_m if e0_m is not None else e0_both)
            s_birth_f = derive_s_birth_from_e0(surv_f, e0_f if e0_f is not None else e0_both)
            s_birth_method = "e0_both_over_C(S)"
        else:
            s_birth_m = derive_s_birth_from_e0(surv_m, None, fallback_imr_per_1000=imr)
            s_birth_f = derive_s_birth_from_e0(surv_f, None, fallback_imr_per_1000=imr)
            s_birth_method = "fallback_imr_approximation"

    srb_val = ind_map.get("srb")
    if mod_cfg.cohort_simulator.use_country_srb and srb_val is not None and srb_val > 0.0:
        srb_used = float(srb_val)
        srb_source = "country_year_un_srb"
    else:
        srb_used = float(mod_cfg.cohort_simulator.sex_ratio_at_birth_default) * 100.0
        srb_source = "config_default_srb"

    # Exact trailing 5-year net migration baseline window: [max(1950, origin_year - 4), origin_year]
    win_len = mod_cfg.cohort_simulator.migration_baseline_window_years
    win_start = max(1950, origin_year - (win_len - 1))
    win_end = origin_year
    mig_row = store.execute(
        """
        SELECT AVG(value)
        FROM country_demographics
        WHERE iso3 = ?
          AND year BETWEEN ? AND ?
          AND indicator_id = 'net_migrants'
          AND source_id = ?
          AND variant = ?
          AND value IS NOT NULL
        """,
        [code, win_start, win_end, source_id, variant],
    ).fetchone()
    baseline_mig = float(mig_row[0]) if (mig_row is not None and mig_row[0] is not None) else 0.0
    mig_m, mig_f = build_migration_vectors(baseline_mig, modeling_cfg=mod_cfg)

    origin_obs_type = sorted(obs_types)[0] if len(obs_types) == 1 else ",".join(sorted(obs_types))
    tfr_origin = float(np.sum(asfr) / 1000.0)
    state = CohortState(
        pop_male=pop_m,
        pop_female=pop_f,
        asfr_per_1000=asfr,
        survival_male=surv_m,
        survival_female=surv_f,
        s_birth_male=s_birth_m,
        s_birth_female=s_birth_f,
        srb_males_per_100_females=srb_used,
        net_migration_male=mig_m,
        net_migration_female=mig_f,
    )
    return OriginCohortBundle(
        iso3=code,
        country_name=country_name,
        origin_year=origin_year,
        origin_observation_type=origin_obs_type,
        state=state,
        baseline_net_migration_total=baseline_mig,
        migration_window_years=(win_start, win_end),
        tfr_origin=tfr_origin,
        nrr_origin=ind_map.get("nrr"),
        srb_source=srb_source,
        s_birth_method=s_birth_method,
        source_id=source_id,
        variant=variant,
    )
