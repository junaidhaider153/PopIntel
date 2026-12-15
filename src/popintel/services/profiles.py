"""Country demographic profile and time-series trends services (T3.1 / ADR-019)."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from popintel.analytics.accounting import compute_dependency_ratios
from popintel.config import load_modeling_config, load_sources_config
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InsufficientDataError,
    InvalidYearRangeError,
    UnknownCountryCodeError,
    UnknownIndicatorError,
)
from popintel.models import (
    AgeSexBucket,
    CountryProfileData,
    CountryTrendsData,
    Envelope,
    IndicatorTrendSeries,
    TrendPoint,
)
from popintel.services.catalog import (
    build_provenance,
    fetch_lineage_warnings,
    resolve_indicator_alias,
)
from popintel.simulation.leslie import FloatArray

_ISO3_RE = re.compile(r"^[A-Z]{3}$")
DEFAULT_TREND_INDICATORS: tuple[str, ...] = ("population_jan1", "tfr", "median_age")


def aggregate_pyramid_5y(pop_male: FloatArray, pop_female: FloatArray) -> tuple[AgeSexBucket, ...]:
    """Aggregate 101 single-year age stocks (0..100+) into 21 standard 5-year pyramid buckets."""
    pm = np.asarray(pop_male, dtype=np.float64)
    pf = np.asarray(pop_female, dtype=np.float64)
    buckets: list[AgeSexBucket] = []
    for start in range(0, 100, 5):
        end = start + 4
        m_val = float(np.sum(pm[start : end + 1]))
        f_val = float(np.sum(pf[start : end + 1]))
        buckets.append(
            AgeSexBucket(
                age_group=f"{start}-{end}",
                male=m_val,
                female=f_val,
                total=m_val + f_val,
            )
        )
    m_100 = float(pm[100])
    f_100 = float(pf[100])
    buckets.append(AgeSexBucket(age_group="100+", male=m_100, female=f_100, total=m_100 + f_100))
    return tuple(buckets)


def _validate_iso3_in_store(
    store: PopIntelStore,
    iso3: str,
) -> tuple[str, str | None, str, str, str | None, str | None, bool]:
    code = iso3.strip().upper()
    if not _ISO3_RE.match(code):
        raise UnknownCountryCodeError(
            f"Invalid ISO-3 country code: {iso3!r}", details={"iso3": iso3}
        )
    row = store.execute(
        """
        SELECT iso3, iso2, country_name, region, subregion, income_group, is_sovereign_entity
        FROM countries
        WHERE iso3 = ?
        """,
        [code],
    ).fetchone()
    if row is None:
        raise UnknownCountryCodeError(f"Unknown country code: {code!r}", details={"iso3": code})
    return (
        str(row[0]),
        None if row[1] is None else str(row[1]),
        str(row[2]),
        str(row[3]),
        None if row[4] is None else str(row[4]),
        None if row[5] is None else str(row[5]),
        bool(row[6]),
    )


def get_country_profile(
    store: PopIntelStore,
    iso3: str,
    *,
    year: int | None = None,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
) -> Envelope[CountryProfileData]:
    """Fetch a country's demographic profile and 5-year age-sex pyramid for a given year."""
    cutoff = load_modeling_config().temporal_protocol.hard_observed_cutoff_year
    proj_end = load_sources_config().un_wpp_2024.projection_end_year
    target_year = cutoff if year is None else int(year)
    if target_year < 1950 or target_year > proj_end:
        raise InvalidYearRangeError(
            f"year ({target_year}) must lie within [1950, {proj_end}]",
            details={"year": target_year},
        )

    code, iso2, name, region, subregion, income_group, is_sov = _validate_iso3_in_store(store, iso3)

    profile_indicators = (
        "population_jan1",
        "tfr",
        "median_age",
        "life_expectancy_both",
        "life_expectancy_male",
        "life_expectancy_female",
        "crude_birth_rate",
        "crude_death_rate",
        "net_migration_rate_per_1000",
        "un_pop_growth_rate_pct",
    )
    ph = ", ".join("?" for _ in profile_indicators)
    rows = store.execute(
        f"""
        SELECT indicator_id, value, observation_type, source_id
        FROM country_demographics
        WHERE iso3 = ?
          AND year = ?
          AND indicator_id IN ({ph})
          AND source_id = ?
          AND variant = ?
        """,
        [code, target_year, *profile_indicators, source_id, variant],
    ).fetchall()

    val_map: dict[str, float | None] = {}
    obs_types: set[str] = set()
    src_ids: set[str] = set()
    for ind_id, val, obs, src in rows:
        val_map[str(ind_id)] = None if val is None else float(val)
        obs_types.add(str(obs))
        src_ids.add(str(src))

    pop_total = val_map.get("population_jan1")
    if pop_total is None:
        raise InsufficientDataError(
            f"Country '{code}' is missing population_jan1 in {target_year}",
            details={"iso3": code, "year": target_year},
        )

    cohort_rows = store.execute(
        """
        SELECT age_year, sex, population, observation_type
        FROM country_age_sex_cohorts
        WHERE iso3 = ?
          AND year = ?
          AND source_id = ?
          AND variant = ?
        ORDER BY sex, age_year
        """,
        [code, target_year, source_id, variant],
    ).fetchall()

    age_0_14_pct: float | None = None
    age_15_64_pct: float | None = None
    age_65_plus_pct: float | None = None
    dr_youth: float | None = None
    dr_old: float | None = None
    dr_total: float | None = None
    pyramid: tuple[AgeSexBucket, ...] = ()

    if len(cohort_rows) == 202:
        pop_m = np.zeros(101, dtype=np.float64)
        pop_f = np.zeros(101, dtype=np.float64)
        for age_yr, sex, pop_v, obs in cohort_rows:
            obs_types.add(str(obs))
            if sex == "M":
                pop_m[int(age_yr)] = float(pop_v)
            elif sex == "F":
                pop_f[int(age_yr)] = float(pop_v)
        tot_age = pop_m + pop_f
        dep = compute_dependency_ratios(
            float(np.sum(tot_age[:15])),
            float(np.sum(tot_age[15:65])),
            float(np.sum(tot_age[65:])),
        )
        age_0_14_pct = dep.age_0_14_pct
        age_15_64_pct = dep.age_15_64_pct
        age_65_plus_pct = dep.age_65_plus_pct
        dr_youth = dep.dependency_ratio_youth
        dr_old = dep.dependency_ratio_old_age
        dr_total = dep.dependency_ratio_total
        pyramid = aggregate_pyramid_5y(pop_m, pop_f)

    obs_label = sorted(obs_types)[0] if len(obs_types) == 1 else ",".join(sorted(obs_types))
    data = CountryProfileData(
        iso3=code,
        iso2=iso2,
        country_name=name,
        region=region,
        subregion=subregion,
        income_group=income_group,
        is_sovereign_entity=is_sov,
        year=target_year,
        observation_type=obs_label,
        total_population=pop_total,
        tfr=val_map.get("tfr"),
        median_age=val_map.get("median_age"),
        life_expectancy_both=val_map.get("life_expectancy_both"),
        life_expectancy_male=val_map.get("life_expectancy_male"),
        life_expectancy_female=val_map.get("life_expectancy_female"),
        crude_birth_rate=val_map.get("crude_birth_rate"),
        crude_death_rate=val_map.get("crude_death_rate"),
        net_migration_rate_per_1000=val_map.get("net_migration_rate_per_1000"),
        annual_growth_rate_pct=val_map.get("un_pop_growth_rate_pct"),
        age_0_14_pct=age_0_14_pct,
        age_15_64_pct=age_15_64_pct,
        age_65_plus_pct=age_65_plus_pct,
        dependency_ratio_youth=dr_youth,
        dependency_ratio_old_age=dr_old,
        dependency_ratio_total=dr_total,
        age_sex_pyramid=pyramid,
    )
    provenance = build_provenance(
        store,
        source_ids=sorted(src_ids) or [source_id],
        year_range=(target_year, target_year),
        observation_types=sorted(obs_types),
        lineage_warnings=fetch_lineage_warnings(store, profile_indicators),
    )
    return Envelope(data=data, provenance=provenance)


def get_country_trends(
    store: PopIntelStore,
    iso3: str,
    *,
    indicators: Sequence[str] | None = None,
    start_year: int = 1980,
    end_year: int = 2050,
    include_projected: bool = True,
    source_id: str | None = None,
    variant: str = "medium",
) -> Envelope[CountryTrendsData]:
    """Fetch annual country indicator time series with explicit observation_type tags."""
    cutoff = load_modeling_config().temporal_protocol.hard_observed_cutoff_year
    proj_end = load_sources_config().un_wpp_2024.projection_end_year

    if start_year > end_year or start_year < 1950 or end_year > proj_end:
        raise InvalidYearRangeError(
            f"Invalid year range [{start_year}, {end_year}]; "
            f"must satisfy 1950 <= start <= end <= {proj_end}",
            details={"start_year": start_year, "end_year": end_year},
        )

    code, _, name, _, _, _, _ = _validate_iso3_in_store(store, iso3)

    raw_inds = list(DEFAULT_TREND_INDICATORS if indicators is None else indicators)
    if not raw_inds:
        raise UnknownIndicatorError("At least one indicator_id must be specified")

    ordered_inds: list[str] = []
    seen: set[str] = set()
    for raw in raw_inds:
        resolved = resolve_indicator_alias(raw)
        if resolved not in seen:
            seen.add(resolved)
            ordered_inds.append(resolved)

    ind_ph = ", ".join("?" for _ in ordered_inds)
    ind_rows = store.execute(
        f"SELECT indicator_id, unit, source_id FROM indicators WHERE indicator_id IN ({ind_ph})",
        ordered_inds,
    ).fetchall()
    unit_by_ind = {str(r[0]): str(r[1]) for r in ind_rows}
    registered_src_by_ind = {str(r[0]): str(r[2]) for r in ind_rows}
    unknown_inds = [i for i in ordered_inds if i not in unit_by_ind]
    if unknown_inds:
        raise UnknownIndicatorError(
            f"Unknown indicator_id(s): {unknown_inds}",
            details={"unknown_indicators": unknown_inds},
        )

    effective_end = min(end_year, cutoff) if not include_projected else end_year
    obs_clause = "" if include_projected else "AND observation_type IN ('observed', 'estimated')"
    src_clause = "AND source_id = ?" if source_id is not None else ""
    query_params: list[object] = [code, *ordered_inds, start_year, effective_end]
    if source_id is not None:
        query_params.append(source_id)
    query_params.append(variant)

    rows = store.execute(
        f"""
        SELECT indicator_id, year, value, observation_type, source_id
        FROM country_demographics
        WHERE iso3 = ?
          AND indicator_id IN ({ind_ph})
          AND year BETWEEN ? AND ?
          {src_clause}
          AND variant = ?
          {obs_clause}
        ORDER BY indicator_id, year
        """,
        query_params,
    ).fetchall()

    points_by_ind: dict[str, list[TrendPoint]] = {i: [] for i in ordered_inds}
    obs_types: set[str] = set()
    src_ids: set[str] = set()
    years_seen: list[int] = []

    for ind_id, yr, val, obs, src in rows:
        y_int = int(yr)
        years_seen.append(y_int)
        obs_types.add(str(obs))
        src_ids.add(str(src))
        points_by_ind[str(ind_id)].append(
            TrendPoint(
                year=y_int,
                value=None if val is None else float(val),
                observation_type=str(obs),
                source_id=str(src),
            )
        )

    series = tuple(
        IndicatorTrendSeries(
            indicator_id=ind_id,
            unit=unit_by_ind[ind_id],
            points=tuple(points_by_ind[ind_id]),
        )
        for ind_id in ordered_inds
    )

    fallback_sources = (
        [source_id]
        if source_id is not None
        else sorted({registered_src_by_ind[i] for i in ordered_inds})
    )
    yr_range = (min(years_seen), max(years_seen)) if years_seen else (start_year, effective_end)
    provenance = build_provenance(
        store,
        source_ids=sorted(src_ids) or fallback_sources,
        year_range=yr_range,
        observation_types=sorted(obs_types) or ["estimated"],
        lineage_warnings=fetch_lineage_warnings(store, ordered_inds),
    )
    return Envelope(
        data=CountryTrendsData(
            iso3=code,
            country_name=name,
            start_year=start_year,
            end_year=effective_end,
            include_projected=include_projected,
            series=series,
        ),
        provenance=provenance,
    )
