"""Unit tests for Pandera ingestion data contracts (T1.3 / DATA-04)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.errors as pa_errors
import pytest

from popintel.data.contracts import (
    assert_no_zero_imputation,
    validate_countries,
    validate_country_age_sex_cohorts,
    validate_country_demographics,
)


def _valid_countries_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "iso3": ["PAK", "NAM", "PRI"],
            "iso2": ["PK", "NA", None],
            "un_m49_code": [586, 516, 630],
            "country_name": ["Pakistan", "Namibia", "Puerto Rico"],
            "region": ["Asia", "Africa", "Americas"],
            "subregion": ["Southern Asia", pd.NA, None],
            "income_group": ["Lower middle income", None, pd.NA],
            "is_sovereign_entity": [True, True, False],
            "valid_from_year": [1950, 1950, 1950],
            "valid_to_year": [None, None, None],
        }
    )


def _valid_demographics_df() -> pd.DataFrame:
    ts = pd.Timestamp("2026-12-14T00:00:00")
    return pd.DataFrame(
        {
            "iso3": ["PAK", "PAK", "PAK", "JPN"],
            "year": [2023, 2024, 2023, 2023],
            "indicator_id": ["population_jan1", "population_jan1", "net_migrants", "tfr"],
            "value": [240_485_658.0, 245_209_815.0, -165_000.0, np.nan],
            "observation_type": ["estimated", "projected", "estimated", "estimated"],
            "variant": ["medium", "medium", "medium", "medium"],
            "source_id": ["un_wpp_2024", "un_wpp_2024", "un_wpp_2024", "un_wpp_2024"],
            "ingested_at_utc": [ts, ts, ts, ts],
        }
    )


def _valid_cohorts_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "iso3": ["PAK", "PAK", "PAK", "PAK"],
            "year": [2023, 2023, 2024, 2024],
            "age_year": [25, 100, 25, 0],
            "sex": ["F", "M", "F", "M"],
            "population": [2_100_000.0, 0.0, 2_150_000.0, 3_000_000.0],
            "asfr_per_1000": [175.4, np.nan, 170.0, np.nan],
            "survival_ratio": [0.9985, 0.45, 0.9986, 0.96],
            "net_migrants": [-1200.0, 0.0, -1100.0, 500.0],
            "observation_type": ["estimated", "estimated", "projected", "projected"],
            "variant": ["medium", "medium", "medium", "medium"],
            "source_id": ["un_wpp_2024", "un_wpp_2024", "un_wpp_2024", "un_wpp_2024"],
        }
    )


def test_valid_dataframes_pass_including_namibia_na_and_nullable_strings() -> None:
    countries = validate_countries(_valid_countries_df())
    assert countries.loc[countries["iso3"] == "NAM", "iso2"].iloc[0] == "NA"
    assert pd.isna(countries.loc[countries["iso3"] == "NAM", "subregion"].iloc[0])
    assert pd.isna(countries.loc[countries["iso3"] == "PRI", "income_group"].iloc[0])

    # Explicit all-null nullable string columns (None and pd.NA) must also pass under pandas 3.x
    all_null_nullable = _valid_countries_df().assign(
        iso2=[None, None, None],
        subregion=pd.Series([pd.NA, pd.NA, pd.NA], dtype="string"),
        income_group=[None, pd.NA, None],
    )
    validate_countries(all_null_nullable)

    demographics = validate_country_demographics(_valid_demographics_df())
    assert len(demographics) == 4
    assert pd.isna(demographics.loc[demographics["iso3"] == "JPN", "value"].iloc[0])

    cohorts = validate_country_age_sex_cohorts(_valid_cohorts_df())
    assert len(cohorts) == 4


def test_empty_dataframes_pass_strict_schemas() -> None:
    validate_countries(_valid_countries_df().iloc[0:0])
    validate_country_demographics(_valid_demographics_df().iloc[0:0])
    validate_country_age_sex_cohorts(_valid_cohorts_df().iloc[0:0])


def test_strict_schemas_reject_unexpected_extra_columns() -> None:
    with pytest.raises(pa_errors.SchemaErrors):
        validate_countries(_valid_countries_df().assign(extra_col=1))
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(_valid_demographics_df().assign(extra_col=1))
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(_valid_cohorts_df().assign(extra_col=1))


def test_rejects_bad_iso3_and_world_bank_aggregate_codes() -> None:
    for bad_code in ("PK", "pak", "123", "WLD", "SSF", "HIC"):
        bad_countries = _valid_countries_df()
        bad_countries.loc[0, "iso3"] = bad_code
        with pytest.raises(pa_errors.SchemaErrors):
            validate_countries(bad_countries)

        bad_demo = _valid_demographics_df()
        bad_demo.loc[0, "iso3"] = bad_code
        with pytest.raises(pa_errors.SchemaErrors):
            validate_country_demographics(bad_demo)

        bad_cohorts = _valid_cohorts_df()
        bad_cohorts.loc[0, "iso3"] = bad_code
        with pytest.raises(pa_errors.SchemaErrors):
            validate_country_age_sex_cohorts(bad_cohorts)


def test_rejects_duplicate_composite_keys() -> None:
    dup_countries = pd.concat(
        [_valid_countries_df(), _valid_countries_df().iloc[[0]]], ignore_index=True
    )
    with pytest.raises(pa_errors.SchemaErrors):
        validate_countries(dup_countries)

    dup_demo = pd.concat(
        [_valid_demographics_df(), _valid_demographics_df().iloc[[0]]], ignore_index=True
    )
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(dup_demo)

    dup_cohorts = pd.concat([_valid_cohorts_df(), _valid_cohorts_df().iloc[[0]]], ignore_index=True)
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(dup_cohorts)


def test_rejects_negative_populations_and_zero_imputed_positive_indicators() -> None:
    neg_demo = _valid_demographics_df()
    neg_demo.loc[0, "value"] = -10.0
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(neg_demo)

    zero_demo = _valid_demographics_df()
    zero_demo.loc[0, "value"] = 0.0
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(zero_demo)

    neg_cohort = _valid_cohorts_df()
    neg_cohort.loc[0, "population"] = -1.0
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(neg_cohort)

    zero_slice_cohort = _valid_cohorts_df()
    zero_slice_cohort.loc[zero_slice_cohort["year"] == 2023, "population"] = 0.0
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(zero_slice_cohort)


def test_un_2023_cutoff_guard_is_bidirectional() -> None:
    # year >= 2024 mislabeled as 'estimated' must fail
    post_mislabeled = _valid_demographics_df()
    post_mislabeled.loc[1, "observation_type"] = "estimated"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(post_mislabeled)

    # year <= 2023 mislabeled as 'projected' must also fail
    pre_mislabeled = _valid_demographics_df()
    pre_mislabeled.loc[0, "observation_type"] = "projected"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(pre_mislabeled)

    # Bidirectional check applies identically to cohorts
    cohort_post_bad = _valid_cohorts_df()
    cohort_post_bad.loc[2, "observation_type"] = "estimated"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(cohort_post_bad)

    cohort_pre_bad = _valid_cohorts_df()
    cohort_pre_bad.loc[0, "observation_type"] = "projected"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(cohort_pre_bad)


def test_cohort_age_sex_asfr_and_survival_bounds() -> None:
    bad_age = _valid_cohorts_df()
    bad_age.loc[1, "age_year"] = 101
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(bad_age)

    bad_sex = _valid_cohorts_df()
    bad_sex.loc[0, "sex"] = "X"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(bad_sex)

    bad_surv = _valid_cohorts_df()
    bad_surv.loc[0, "survival_ratio"] = 1.05
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(bad_surv)

    male_asfr = _valid_cohorts_df()
    male_asfr.loc[1, "asfr_per_1000"] = 12.0
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(male_asfr)

    out_of_range_female_asfr = _valid_cohorts_df()
    out_of_range_female_asfr.loc[0, "age_year"] = 50
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_age_sex_cohorts(out_of_range_female_asfr)


def test_assert_no_zero_imputation_helper() -> None:
    raw = pd.Series([10.0, np.nan, 0.0, np.nan])
    preserved = pd.Series([10.0, np.nan, 0.0, np.nan])
    assert_no_zero_imputation(raw, preserved, label="tfr")

    corrupted = pd.Series([10.0, 0.0, 0.0, np.nan])
    with pytest.raises(ValueError, match="zero-imputed"):
        assert_no_zero_imputation(raw, corrupted, label="tfr")
