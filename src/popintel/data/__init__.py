"""Data contracts and ingestion adapters for PopIntel."""

from __future__ import annotations

from popintel.data.contracts import (
    COUNTRIES_SCHEMA,
    COUNTRY_AGE_SEX_COHORTS_SCHEMA,
    COUNTRY_DEMOGRAPHICS_SCHEMA,
    WORLD_BANK_AGGREGATE_CODES,
    assert_no_zero_imputation,
    validate_countries,
    validate_country_age_sex_cohorts,
    validate_country_demographics,
)

__all__ = [
    "COUNTRIES_SCHEMA",
    "COUNTRY_AGE_SEX_COHORTS_SCHEMA",
    "COUNTRY_DEMOGRAPHICS_SCHEMA",
    "WORLD_BANK_AGGREGATE_CODES",
    "assert_no_zero_imputation",
    "validate_countries",
    "validate_country_age_sex_cohorts",
    "validate_country_demographics",
]
