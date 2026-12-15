"""Multi-country demographic comparison engine (T1.7 / FEAT-02).

Always reports BOTH percentage growth (total % and annualized %) AND absolute population
change in persons over identical year windows, and explicitly flags age-structure caveats
on crude death/birth rates plus estimated-vs-projected provenance disclosures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from popintel.analytics.accounting import (
    GrowthClass,
    classify_growth_rate,
    compute_annualized_growth_pct,
    compute_dependency_ratios,
)
from popintel.config import (
    GrowthClassThresholds,
    load_modeling_config,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    InvalidYearRangeError,
    UnknownCountryCodeError,
)

_ISO3_RE = re.compile(r"^[A-Z]{3}$")

CRUDE_RATE_AGE_STRUCTURE_CAVEAT = (
    "Crude birth and death rates (CBR, CDR) are unstandardized and heavily influenced by "
    "age structure: older populations can show higher crude death rates than younger "
    "populations even when life expectancy is substantially higher. Compare life expectancy, "
    "TFR, and age-specific rates rather than raw CBR/CDR alone."
)


class CountryComparisonInput(BaseModel):
    """Normalized per-country inputs for pure comparison computation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    country_name: str
    pop_start: float
    pop_end: float
    start_observation_type: str
    end_observation_type: str
    source_id: str = "un_wpp_2024"
    tfr_start: float | None = None
    tfr_end: float | None = None
    median_age_start: float | None = None
    median_age_end: float | None = None
    cdr_end: float | None = None
    cbr_end: float | None = None
    life_expectancy_end: float | None = None
    dependency_ratio_total_end: float | None = None


class CountryComparisonEntry(BaseModel):
    """Per-country comparison metrics reporting both % and absolute change (FEAT-02)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    country_name: str
    start_year: int
    end_year: int
    horizon_years: int
    pop_start: float
    pop_end: float
    absolute_change_persons: float
    total_pct_change: float
    annualized_growth_pct: float
    growth_class: GrowthClass
    start_observation_type: str
    end_observation_type: str
    tfr_start: float | None = None
    tfr_end: float | None = None
    median_age_start: float | None = None
    median_age_end: float | None = None
    cdr_end: float | None = None
    cbr_end: float | None = None
    life_expectancy_end: float | None = None
    dependency_ratio_total_end: float | None = None


class PairwiseComparisonDelta(BaseModel):
    """Pre-computed pairwise difference (left minus right) for AGENT-05 readiness."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    left_iso3: str
    right_iso3: str
    absolute_change_diff_persons: float
    annualized_growth_diff_pp: float
    total_pct_change_diff_pp: float


class CountryComparisonResult(BaseModel):
    """Structured multi-country comparison with provenance and age-structure caveats."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_year: int
    end_year: int
    horizon_years: int
    entries: tuple[CountryComparisonEntry, ...]
    pairwise_deltas: tuple[PairwiseComparisonDelta, ...]
    source_ids: tuple[str, ...]
    observation_types: tuple[str, ...]
    caveats: tuple[str, ...]


def _validate_positive_finite(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise InputOutOfBoundsError(f"{label} must be finite and > 0, got {value!r}")
    return float(value)


def _normalize_iso3_list(iso3_codes: Sequence[str]) -> list[str]:
    """Deduplicate ISO-3 codes while preserving caller order."""
    if not iso3_codes:
        raise InputOutOfBoundsError("At least one ISO-3 country code is required for comparison")
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in iso3_codes:
        code = raw.strip().upper()
        if not _ISO3_RE.match(code):
            raise UnknownCountryCodeError(
                f"Invalid ISO-3 country code: {raw!r}",
                details={"iso3": raw},
            )
        if code not in seen:
            seen.add(code)
            deduped.append(code)
    return deduped


def build_country_comparison(
    records: Sequence[CountryComparisonInput],
    *,
    start_year: int,
    end_year: int,
    thresholds: GrowthClassThresholds | None = None,
    hard_observed_cutoff_year: int | None = None,
) -> CountryComparisonResult:
    """Pure multi-country comparison reporting both % and absolute population change."""
    if start_year >= end_year:
        raise InvalidYearRangeError(
            f"start_year ({start_year}) must be strictly less than end_year ({end_year})",
            details={"start_year": start_year, "end_year": end_year},
        )
    if not records:
        raise InputOutOfBoundsError("At least one country record is required for comparison")

    horizon = end_year - start_year
    modeling_cfg = load_modeling_config()
    th = thresholds or modeling_cfg.targets.growth_class_thresholds
    cutoff = (
        modeling_cfg.temporal_protocol.hard_observed_cutoff_year
        if hard_observed_cutoff_year is None
        else hard_observed_cutoff_year
    )

    entries: list[CountryComparisonEntry] = []
    source_ids: set[str] = set()
    obs_types: set[str] = set()

    for rec in records:
        p_start = _validate_positive_finite(rec.pop_start, f"{rec.iso3}.pop_start")
        p_end = _validate_positive_finite(rec.pop_end, f"{rec.iso3}.pop_end")
        abs_change = p_end - p_start
        total_pct = 100.0 * (abs_change / p_start)
        ann_growth = compute_annualized_growth_pct(p_start, p_end, horizon)
        growth_cls = classify_growth_rate(ann_growth, thresholds=th)

        source_ids.add(rec.source_id)
        obs_types.add(rec.start_observation_type)
        obs_types.add(rec.end_observation_type)

        entries.append(
            CountryComparisonEntry(
                iso3=rec.iso3,
                country_name=rec.country_name,
                start_year=start_year,
                end_year=end_year,
                horizon_years=horizon,
                pop_start=p_start,
                pop_end=p_end,
                absolute_change_persons=abs_change,
                total_pct_change=total_pct,
                annualized_growth_pct=ann_growth,
                growth_class=growth_cls,
                start_observation_type=rec.start_observation_type,
                end_observation_type=rec.end_observation_type,
                tfr_start=rec.tfr_start,
                tfr_end=rec.tfr_end,
                median_age_start=rec.median_age_start,
                median_age_end=rec.median_age_end,
                cdr_end=rec.cdr_end,
                cbr_end=rec.cbr_end,
                life_expectancy_end=rec.life_expectancy_end,
                dependency_ratio_total_end=rec.dependency_ratio_total_end,
            )
        )

    pairwise: list[PairwiseComparisonDelta] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            left, right = entries[i], entries[j]
            pairwise.append(
                PairwiseComparisonDelta(
                    left_iso3=left.iso3,
                    right_iso3=right.iso3,
                    absolute_change_diff_persons=(
                        left.absolute_change_persons - right.absolute_change_persons
                    ),
                    annualized_growth_diff_pp=(
                        left.annualized_growth_pct - right.annualized_growth_pct
                    ),
                    total_pct_change_diff_pp=(left.total_pct_change - right.total_pct_change),
                )
            )

    caveats: list[str] = [CRUDE_RATE_AGE_STRUCTURE_CAVEAT]

    # Flag concrete age-structure paradox if an older country has higher CDR + higher life exp.
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            if (
                a.cdr_end is not None
                and b.cdr_end is not None
                and a.life_expectancy_end is not None
                and b.life_expectancy_end is not None
                and (
                    (a.cdr_end > b.cdr_end and a.life_expectancy_end > b.life_expectancy_end)
                    or (b.cdr_end > a.cdr_end and b.life_expectancy_end > a.life_expectancy_end)
                )
            ):
                older, younger = (a, b) if a.cdr_end > b.cdr_end else (b, a)
                caveats.append(
                    f"Age-structure effect observed ({end_year}): {older.iso3} has a higher "
                    f"crude death rate ({older.cdr_end:.2f} vs {younger.cdr_end:.2f} per "
                    f"1,000) despite higher life expectancy ({older.life_expectancy_end:.1f} "
                    f"vs {younger.life_expectancy_end:.1f} years)."
                )

    if end_year > cutoff or "projected" in obs_types:
        caveats.append(
            f"Window includes projected data after the {cutoff} UN WPP 2024 historical cutoff "
            f"(observation_types={sorted(obs_types)})."
        )

    return CountryComparisonResult(
        start_year=start_year,
        end_year=end_year,
        horizon_years=horizon,
        entries=tuple(entries),
        pairwise_deltas=tuple(pairwise),
        source_ids=tuple(sorted(source_ids)),
        observation_types=tuple(sorted(obs_types)),
        caveats=tuple(caveats),
    )


def compare_countries_from_store(
    store: PopIntelStore,
    iso3_codes: Sequence[str],
    *,
    start_year: int,
    end_year: int,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
) -> CountryComparisonResult:
    """Query DuckDB via parameterized SQL and compare countries over [start_year, end_year].

    Preserves caller order while deduplicating ISO-3 codes. Raises UnknownCountryCodeError
    for unknown codes, InvalidYearRangeError if start_year >= end_year, and
    InsufficientDataError if any requested country lacks population_jan1 at either endpoint.
    """
    if start_year >= end_year:
        raise InvalidYearRangeError(
            f"start_year ({start_year}) must be strictly less than end_year ({end_year})",
            details={"start_year": start_year, "end_year": end_year},
        )

    ordered_iso3 = _normalize_iso3_list(iso3_codes)
    ph = ", ".join("?" for _ in ordered_iso3)

    country_rows = store.execute(
        f"SELECT iso3, country_name FROM countries WHERE iso3 IN ({ph})",
        ordered_iso3,
    ).fetchall()
    name_by_iso3 = {str(r[0]): str(r[1]) for r in country_rows}
    unknown = [code for code in ordered_iso3 if code not in name_by_iso3]
    if unknown:
        raise UnknownCountryCodeError(
            f"Unknown country code(s): {unknown}",
            details={"unknown_iso3": unknown},
        )

    needed_indicators = (
        "population_jan1",
        "tfr",
        "median_age",
        "crude_death_rate",
        "crude_birth_rate",
        "life_expectancy_both",
    )
    ind_ph = ", ".join("?" for _ in needed_indicators)
    demo_rows = store.execute(
        f"""
        SELECT iso3, year, indicator_id, value, observation_type
        FROM country_demographics
        WHERE iso3 IN ({ph})
          AND year IN (?, ?)
          AND indicator_id IN ({ind_ph})
          AND source_id = ?
          AND variant = ?
        """,
        [*ordered_iso3, start_year, end_year, *needed_indicators, source_id, variant],
    ).fetchall()

    values_map: dict[tuple[str, int, str], tuple[float | None, str]] = {}
    for iso3, yr, ind_id, val, obs in demo_rows:
        values_map[(str(iso3), int(yr), str(ind_id))] = (
            None if val is None else float(val),
            str(obs),
        )

    # Fetch age-group sums at end_year to attach total dependency ratio when cohorts exist.
    cohort_rows = store.execute(
        f"""
        SELECT
            iso3,
            SUM(CASE WHEN age_year BETWEEN 0 AND 14 THEN population ELSE 0.0 END) AS p_young,
            SUM(CASE WHEN age_year BETWEEN 15 AND 64 THEN population ELSE 0.0 END) AS p_work,
            SUM(CASE WHEN age_year >= 65 THEN population ELSE 0.0 END) AS p_old
        FROM country_age_sex_cohorts
        WHERE iso3 IN ({ph})
          AND year = ?
          AND source_id = ?
          AND variant = ?
        GROUP BY iso3
        """,
        [*ordered_iso3, end_year, source_id, variant],
    ).fetchall()
    dep_ratio_by_iso3: dict[str, float] = {}
    for iso3, p_young, p_work, p_old in cohort_rows:
        if p_work is not None and float(p_work) > 0.0:
            dep = compute_dependency_ratios(float(p_young), float(p_work), float(p_old))
            dep_ratio_by_iso3[str(iso3)] = dep.dependency_ratio_total

    def _opt_val(iso3: str, yr: int, ind_id: str) -> float | None:
        entry = values_map.get((iso3, yr, ind_id))
        return None if entry is None else entry[0]

    records: list[CountryComparisonInput] = []
    for iso3 in ordered_iso3:
        start_entry = values_map.get((iso3, start_year, "population_jan1"))
        end_entry = values_map.get((iso3, end_year, "population_jan1"))
        if (
            start_entry is None
            or start_entry[0] is None
            or end_entry is None
            or end_entry[0] is None
        ):
            raise InsufficientDataError(
                f"Country '{iso3}' is missing population_jan1 at start_year={start_year} "
                f"or end_year={end_year} for source_id='{source_id}', variant='{variant}'",
                details={"iso3": iso3, "start_year": start_year, "end_year": end_year},
            )
        records.append(
            CountryComparisonInput(
                iso3=iso3,
                country_name=name_by_iso3[iso3],
                pop_start=start_entry[0],
                pop_end=end_entry[0],
                start_observation_type=start_entry[1],
                end_observation_type=end_entry[1],
                source_id=source_id,
                tfr_start=_opt_val(iso3, start_year, "tfr"),
                tfr_end=_opt_val(iso3, end_year, "tfr"),
                median_age_start=_opt_val(iso3, start_year, "median_age"),
                median_age_end=_opt_val(iso3, end_year, "median_age"),
                cdr_end=_opt_val(iso3, end_year, "crude_death_rate"),
                cbr_end=_opt_val(iso3, end_year, "crude_birth_rate"),
                life_expectancy_end=_opt_val(iso3, end_year, "life_expectancy_both"),
                dependency_ratio_total_end=dep_ratio_by_iso3.get(iso3),
            )
        )

    return build_country_comparison(records, start_year=start_year, end_year=end_year)
