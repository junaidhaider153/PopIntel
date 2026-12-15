"""Pandera DataFrame contracts for PopIntel ingestion boundaries (DATA-04)."""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]
import pandera.pandas as pa

from popintel.config import load_modeling_config, load_sources_config

_SOURCES_CFG = load_sources_config()
_MODELING_CFG = load_modeling_config()
_UN_SOURCE_ID = _SOURCES_CFG.un_wpp_2024.source_id
_UN_CUTOFF_YEAR = _SOURCES_CFG.un_wpp_2024.historical_cutoff_year
_UN_PROJECTION_END_YEAR = _SOURCES_CFG.un_wpp_2024.projection_end_year
_WB_SOURCE_ID = _SOURCES_CFG.world_bank_wdi.source_id
_WB_EXCLUDE_REGION_ID = _SOURCES_CFG.world_bank_wdi.exclude_aggregate_region_id
_WB_EXCLUDE_REGION_VALUE = _SOURCES_CFG.world_bank_wdi.exclude_aggregate_region_value
_HARD_CUTOFF_YEAR = _MODELING_CFG.temporal_protocol.hard_observed_cutoff_year

ISO3_PATTERN = r"^[A-Z]{3}$"
ISO2_PATTERN = r"^[A-Z]{2}$"

# Authoritative set of World Bank API v2 regional/income aggregate codes that must never enter
# country-level tables alongside sovereign/country entities.
WORLD_BANK_AGGREGATE_CODES: frozenset[str] = frozenset(
    {
        "AFE",
        "AFW",
        "ARB",
        "CEB",
        "CSS",
        "EAP",
        "EAR",
        "EAS",
        "ECA",
        "ECS",
        "EMU",
        "EUU",
        "FCS",
        "HIC",
        "HPC",
        "IBD",
        "IBT",
        "IDA",
        "IDB",
        "IDX",
        "INX",
        "LAC",
        "LCN",
        "LDC",
        "LIC",
        "LMC",
        "LMY",
        "LTE",
        "MEA",
        "MIC",
        "MNA",
        "NAC",
        "OED",
        "OSS",
        "PRE",
        "PSS",
        "PST",
        "SAS",
        "SSA",
        "SSF",
        "SST",
        "TEA",
        "TEC",
        "TLA",
        "TMN",
        "TSA",
        "TSS",
        "UMC",
        "WLD",
    }
)

# Indicators whose observed/estimated/projected values cannot legitimately be negative.
NON_NEGATIVE_INDICATORS: frozenset[str] = frozenset(
    {
        "population_jan1",
        "population_july1",
        "births",
        "deaths",
        "tfr",
        "nrr",
        "srb",
        "crude_birth_rate",
        "crude_death_rate",
        "median_age",
        "life_expectancy_both",
        "life_expectancy_male",
        "life_expectancy_female",
        "infant_mortality_per_1000",
        "age_0_14_pct",
        "age_15_64_pct",
        "age_65_plus_pct",
        "dependency_ratio_total",
        "dependency_ratio_youth",
        "dependency_ratio_old_age",
        "adolescent_fertility_rate",
        "gdp_per_capita_ppp_const",
        "urban_population_pct",
        "secondary_enrollment_gross_pct",
        "youth_literacy_rate_pct",
        "under5_mortality_per_1000",
        "maternal_mortality_per_100k",
        "health_exp_per_capita_usd",
        "labor_force_participation_pct",
        "unemployment_rate_pct",
        "wb_population_total",
        "wb_tfr",
    }
)

# Indicators where 0.0 is demographically impossible at country scale and indicates silent
# zero-imputation of missing values (DATA-04). Missing values must remain NaN/NULL.
STRICTLY_POSITIVE_INDICATORS: frozenset[str] = frozenset(
    {
        "population_jan1",
        "population_july1",
        "life_expectancy_both",
        "life_expectancy_male",
        "life_expectancy_female",
        "median_age",
        "srb",
        "wb_population_total",
    }
)

DEMOGRAPHIC_OBSERVATION_TYPES: tuple[str, ...] = ("observed", "estimated", "projected", "derived")
COHORT_OBSERVATION_TYPES: tuple[str, ...] = ("observed", "estimated", "projected")


def _check_nullable_string_series(series: pd.Series) -> bool:
    """Allow pandas 3.x string/object columns with None/pd.NA while rejecting non-string values."""
    non_null = series.dropna()
    if non_null.empty:
        return True
    return bool(non_null.map(lambda v: isinstance(v, str)).all())


def _check_nullable_int_range(series: pd.Series, *, min_val: int, max_val: int) -> bool:
    """Allow nullable integer/float-NA columns whose non-null entries are integral and in-range."""
    non_null = series.dropna()
    if non_null.empty:
        return True
    numeric = pd.to_numeric(non_null, errors="coerce")
    if bool(numeric.isna().any()):
        return False
    is_integral = bool((numeric % 1 == 0).all())
    in_bounds = bool(((numeric >= min_val) & (numeric <= max_val)).all())
    return is_integral and in_bounds


def _check_un_cutoff_bidirectional(df: pd.DataFrame) -> bool:
    """UN WPP 2024 cutoff: year >= 2024 must be 'projected'; year <= 2023 must not."""
    if df.empty:
        return True
    un_mask = df["source_id"] == _UN_SOURCE_ID
    if not bool(un_mask.any()):
        return True
    un_rows = df.loc[un_mask]
    post_cutoff = un_rows["year"] > _UN_CUTOFF_YEAR
    pre_or_at_cutoff = un_rows["year"] <= _UN_CUTOFF_YEAR
    post_ok = bool((un_rows.loc[post_cutoff, "observation_type"] == "projected").all())
    pre_ok = bool((un_rows.loc[pre_or_at_cutoff, "observation_type"] != "projected").all())
    return post_ok and pre_ok


def _check_wb_cutoff_and_observation_type(df: pd.DataFrame) -> bool:
    """World Bank WDI rows must be historical observed values within [1950, 2023]."""
    if df.empty:
        return True
    wb_mask = df["source_id"] == _WB_SOURCE_ID
    if not bool(wb_mask.any()):
        return True
    wb_rows = df.loc[wb_mask]
    year_ok = bool(((wb_rows["year"] >= 1950) & (wb_rows["year"] <= _HARD_CUTOFF_YEAR)).all())
    obs_ok = bool((wb_rows["observation_type"] == "observed").all())
    return year_ok and obs_ok


def _check_non_negative_indicators(df: pd.DataFrame) -> bool:
    """Reject negative values on strictly non-negative demographic/socioeconomic indicators."""
    if df.empty:
        return True
    mask = df["indicator_id"].isin(NON_NEGATIVE_INDICATORS) & df["value"].notna()
    if not bool(mask.any()):
        return True
    return bool((df.loc[mask, "value"] >= 0.0).all())


def _check_no_zero_imputed_positive_indicators(df: pd.DataFrame) -> bool:
    """Reject 0.0 on strictly positive indicators (catches silent fillna(0.0) corruption)."""
    if df.empty:
        return True
    mask = df["indicator_id"].isin(STRICTLY_POSITIVE_INDICATORS) & df["value"].notna()
    if not bool(mask.any()):
        return True
    return bool((df.loc[mask, "value"] > 0.0).all())


def _check_asfr_female_reproductive_ages(df: pd.DataFrame) -> bool:
    """asfr_per_1000 may only be populated for sex == 'F' and ages 15..49 (sql/schema.sql)."""
    if df.empty:
        return True
    mask = df["asfr_per_1000"].notna()
    if not bool(mask.any()):
        return True
    populated = df.loc[mask]
    sex_ok = bool((populated["sex"] == "F").all())
    age_ok = bool(((populated["age_year"] >= 15) & (populated["age_year"] <= 49)).all())
    return sex_ok and age_ok


def _check_country_year_cohort_population_positive(df: pd.DataFrame) -> bool:
    """Every (iso3, year, variant, source_id) cohort slice must sum to strictly positive total."""
    if df.empty:
        return True
    totals = df.groupby(["iso3", "year", "variant", "source_id"], dropna=False)["population"].sum()
    return bool((totals > 0.0).all())


COUNTRIES_SCHEMA = pa.DataFrameSchema(
    columns={
        "iso3": pa.Column(
            str,
            nullable=False,
            unique=True,
            checks=[
                pa.Check.str_matches(ISO3_PATTERN, error="iso3 must be 3 uppercase ASCII letters"),
                pa.Check.notin(
                    WORLD_BANK_AGGREGATE_CODES,
                    error="iso3 must not be a World Bank regional/income aggregate code",
                ),
            ],
        ),
        "iso2": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    _check_nullable_string_series,
                    error="iso2 must contain strings or null",
                ),
                pa.Check.str_matches(
                    ISO2_PATTERN,
                    ignore_na=True,
                    error="iso2 must be 2 uppercase ASCII letters when present",
                ),
            ],
        ),
        "un_m49_code": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    lambda s: _check_nullable_int_range(s, min_val=1, max_val=999),
                    error="un_m49_code must be an integer in [1, 999] when present",
                )
            ],
        ),
        "country_name": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1, error="country_name must be non-empty")],
        ),
        "region": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1, error="region must be non-empty")],
        ),
        "subregion": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    _check_nullable_string_series,
                    error="subregion must contain strings or null",
                )
            ],
        ),
        "income_group": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    _check_nullable_string_series,
                    error="income_group must contain strings or null",
                )
            ],
        ),
        "is_sovereign_entity": pa.Column(bool, nullable=False),
        "valid_from_year": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    lambda s: _check_nullable_int_range(s, min_val=1900, max_val=2100),
                    error="valid_from_year must be an integer in [1900, 2100]",
                )
            ],
        ),
        "valid_to_year": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    lambda s: _check_nullable_int_range(s, min_val=1900, max_val=2100),
                    error="valid_to_year must be an integer in [1900, 2100]",
                )
            ],
        ),
    },
    strict=True,
    name="countries",
)


COUNTRY_DEMOGRAPHICS_SCHEMA = pa.DataFrameSchema(
    columns={
        "iso3": pa.Column(
            str,
            nullable=False,
            checks=[
                pa.Check.str_matches(ISO3_PATTERN, error="iso3 must be 3 uppercase ASCII letters"),
                pa.Check.notin(
                    WORLD_BANK_AGGREGATE_CODES,
                    error="iso3 must not be a World Bank regional/income aggregate code",
                ),
            ],
        ),
        "year": pa.Column(
            int,
            nullable=False,
            checks=[pa.Check.in_range(1950, _UN_PROJECTION_END_YEAR)],
        ),
        "indicator_id": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
        ),
        "value": pa.Column(
            float,
            nullable=True,
            coerce=False,
        ),
        "observation_type": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.isin(DEMOGRAPHIC_OBSERVATION_TYPES)],
        ),
        "variant": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
        ),
        "source_id": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
        ),
        "ingested_at_utc": pa.Column(
            "datetime64[ns]",
            nullable=False,
            coerce=True,
        ),
    },
    unique=["iso3", "year", "indicator_id", "variant", "source_id"],
    checks=[
        pa.Check(
            _check_un_cutoff_bidirectional,
            error=(
                f"UN WPP 2024 cutoff violated: year > {_UN_CUTOFF_YEAR} must be 'projected' "
                f"and year <= {_UN_CUTOFF_YEAR} must not be 'projected'"
            ),
        ),
        pa.Check(
            _check_wb_cutoff_and_observation_type,
            error=(
                f"World Bank WDI rows must satisfy 1950 <= year <= {_HARD_CUTOFF_YEAR} "
                "and observation_type == 'observed'"
            ),
        ),
        pa.Check(
            _check_non_negative_indicators,
            error="Strictly non-negative indicator contains negative value",
        ),
        pa.Check(
            _check_no_zero_imputed_positive_indicators,
            error="Strictly positive indicator contains 0.0 (possible silent zero-imputation)",
        ),
    ],
    strict=True,
    name="country_demographics",
)


COUNTRY_AGE_SEX_COHORTS_SCHEMA = pa.DataFrameSchema(
    columns={
        "iso3": pa.Column(
            str,
            nullable=False,
            checks=[
                pa.Check.str_matches(ISO3_PATTERN, error="iso3 must be 3 uppercase ASCII letters"),
                pa.Check.notin(
                    WORLD_BANK_AGGREGATE_CODES,
                    error="iso3 must not be a World Bank regional/income aggregate code",
                ),
            ],
        ),
        "year": pa.Column(
            int,
            nullable=False,
            checks=[pa.Check.in_range(1950, _UN_PROJECTION_END_YEAR)],
        ),
        "age_year": pa.Column(
            int,
            nullable=False,
            checks=[pa.Check.in_range(0, 100)],
        ),
        "sex": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.isin(("M", "F"))],
        ),
        "population": pa.Column(
            float,
            nullable=False,
            checks=[pa.Check.greater_than_or_equal_to(0.0)],
        ),
        "asfr_per_1000": pa.Column(
            float,
            nullable=True,
            checks=[pa.Check.greater_than_or_equal_to(0.0, ignore_na=True)],
        ),
        "survival_ratio": pa.Column(
            float,
            nullable=True,
            checks=[pa.Check.in_range(0.0, 1.0, ignore_na=True)],
        ),
        "net_migrants": pa.Column(
            float,
            nullable=True,
        ),
        "observation_type": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.isin(COHORT_OBSERVATION_TYPES)],
        ),
        "variant": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
        ),
        "source_id": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
        ),
    },
    unique=["iso3", "year", "age_year", "sex", "variant", "source_id"],
    checks=[
        pa.Check(
            _check_un_cutoff_bidirectional,
            error=(
                f"UN WPP 2024 cutoff violated: year > {_UN_CUTOFF_YEAR} must be 'projected' "
                f"and year <= {_UN_CUTOFF_YEAR} must not be 'projected'"
            ),
        ),
        pa.Check(
            _check_asfr_female_reproductive_ages,
            error="asfr_per_1000 may only be non-null for sex='F' and 15 <= age_year <= 49",
        ),
        pa.Check(
            _check_country_year_cohort_population_positive,
            error="Cohort slice total population must be strictly > 0.0",
        ),
    ],
    strict=True,
    name="country_age_sex_cohorts",
)


WORLD_BANK_COUNTRY_METADATA_SCHEMA = pa.DataFrameSchema(
    columns={
        "iso3": pa.Column(
            str,
            nullable=False,
            unique=True,
            checks=[
                pa.Check.str_matches(ISO3_PATTERN, error="iso3 must be 3 uppercase ASCII letters"),
                pa.Check.notin(
                    WORLD_BANK_AGGREGATE_CODES,
                    error="iso3 must not be a World Bank regional/income aggregate code",
                ),
            ],
        ),
        "iso2": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    _check_nullable_string_series,
                    error="iso2 must contain strings or null",
                ),
                pa.Check.str_matches(
                    ISO2_PATTERN,
                    ignore_na=True,
                    error="iso2 must be 2 uppercase ASCII letters when present",
                ),
            ],
        ),
        "country_name": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1, error="country_name must be non-empty")],
        ),
        "region_id": pa.Column(
            str,
            nullable=False,
            checks=[
                pa.Check.str_length(min_value=1),
                pa.Check.not_equal_to(
                    _WB_EXCLUDE_REGION_ID,
                    error="World Bank aggregate entities (region.id == 'NA') must be excluded",
                ),
            ],
        ),
        "region_value": pa.Column(
            str,
            nullable=False,
            checks=[
                pa.Check.str_length(min_value=1),
                pa.Check.not_equal_to(
                    _WB_EXCLUDE_REGION_VALUE,
                    error=(
                        "World Bank aggregate entities (region.value == 'Aggregates') "
                        "must be excluded"
                    ),
                ),
            ],
        ),
        "income_group": pa.Column(
            nullable=True,
            checks=[
                pa.Check(
                    _check_nullable_string_series,
                    error="income_group must contain strings or null",
                )
            ],
        ),
    },
    strict=True,
    name="world_bank_country_metadata",
)


def validate_countries(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a countries DataFrame against COUNTRIES_SCHEMA (lazy=True)."""
    return COUNTRIES_SCHEMA.validate(df, lazy=True)


def validate_world_bank_countries(df: pd.DataFrame) -> pd.DataFrame:
    """Validate filtered World Bank /v2/country metadata against aggregate-exclusion rules."""
    return WORLD_BANK_COUNTRY_METADATA_SCHEMA.validate(df, lazy=True)


def validate_country_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a country_demographics DataFrame against COUNTRY_DEMOGRAPHICS_SCHEMA."""
    return COUNTRY_DEMOGRAPHICS_SCHEMA.validate(df, lazy=True)


def validate_country_age_sex_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a country_age_sex_cohorts DataFrame against COUNTRY_AGE_SEX_COHORTS_SCHEMA."""
    return COUNTRY_AGE_SEX_COHORTS_SCHEMA.validate(df, lazy=True)


def assert_no_zero_imputation(
    raw_series: pd.Series,
    cleaned_series: pd.Series,
    *,
    label: str = "value",
) -> None:
    """Fail if any originally missing (NaN/NA) entry was silently imputed to 0.0 (DATA-04)."""
    if len(raw_series) != len(cleaned_series):
        raise ValueError(
            f"Series length mismatch for '{label}': raw={len(raw_series)} vs "
            f"cleaned={len(cleaned_series)}"
        )
    if not raw_series.index.equals(cleaned_series.index):
        raise ValueError(f"Series index mismatch for '{label}'")
    was_missing = raw_series.isna()
    if not bool(was_missing.any()):
        return
    zero_imputed = was_missing & cleaned_series.notna() & (cleaned_series == 0.0)
    count = int(zero_imputed.sum())
    if count > 0:
        raise ValueError(
            f"Detected {count} silently zero-imputed missing value(s) in '{label}' (DATA-04)"
        )
