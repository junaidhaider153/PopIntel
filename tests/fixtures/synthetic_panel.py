"""Deterministic, license-free synthetic demographic panel fixtures for offline unit tests."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from popintel.db.store import PopIntelStore
from tests.fixtures.life_table import gompertz_makeham_table

SYNTHETIC_TIMESTAMP = datetime(2026, 12, 14, 12, 0, 0)

SYNTHETIC_COUNTRIES: tuple[tuple[object, ...], ...] = (
    ("PAK", "PK", 586, "Pakistan", "Asia", "Southern Asia", None, True, 1950, None),
    ("JPN", "JP", 392, "Japan", "Asia", "Eastern Asia", None, True, 1950, None),
    ("NAM", "NA", 516, "Namibia", "Africa", "Southern Africa", None, True, 1950, None),
)


def seed_synthetic_store(
    store: PopIntelStore,
    *,
    years: tuple[int, ...] = (2022, 2023, 2024),
    include_nulls: bool = True,
) -> None:
    """Populate a PopIntelStore with deterministic synthetic countries, demographics, and cohorts.

    Includes explicit NULL values (when ``include_nulls=True``) and Namibia ``iso2='NA'`` so
    downstream tests verify missingness honesty and zero-imputation prevention offline.
    """
    store.bootstrap_schema(schema_version="1.3", dataset_version="2026.12", ingest_mode="sample")
    store.register_data_source(
        source_id="un_wpp_2024",
        publisher="Synthetic Fixture",
        dataset_name="Synthetic UN-like Demographic Panel",
        release_version="synthetic-v1",
        source_url="https://example.invalid/synthetic",
        license_name="MIT",
        file_sha256="0" * 64,
        notes="Deterministic offline synthetic fixture (DATA-03)",
        retrieved_at_utc=SYNTHETIC_TIMESTAMP,
    )

    store.connection.executemany(
        """
        INSERT INTO countries (
            iso3, iso2, un_m49_code, country_name, region, subregion,
            income_group, is_sovereign_entity, valid_from_year, valid_to_year
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        list(SYNTHETIC_COUNTRIES),
    )

    indicators = [
        (
            "population_jan1",
            "un_wpp_2024",
            "TPopulation1Jan",
            "Population Jan 1",
            "population",
            "persons",
        ),
        ("births", "un_wpp_2024", "Births", "Births", "fertility", "persons"),
        ("deaths", "un_wpp_2024", "Deaths", "Deaths", "mortality", "persons"),
        ("net_migrants", "un_wpp_2024", "NetMigrations", "Net Migrants", "migration", "persons"),
        ("tfr", "un_wpp_2024", "TFR", "Total Fertility Rate", "fertility", "births_per_woman"),
        ("median_age", "un_wpp_2024", "MedianAgePop", "Median Age", "age_structure", "years"),
        ("life_expectancy_both", "un_wpp_2024", "LEx", "Life Expectancy", "mortality", "years"),
    ]
    store.connection.executemany(
        """
        INSERT INTO indicators (
            indicator_id, source_id, source_code, indicator_name,
            domain, unit, frequency, is_derived
        )
        VALUES (?, ?, ?, ?, ?, ?, 'annual', FALSE)
        """,
        indicators,
    )

    lt = gompertz_makeham_table()
    demo_rows: list[tuple[object, ...]] = []
    cohort_rows: list[tuple[object, ...]] = []

    base_profiles: dict[str, tuple[float, float, float, float, float]] = {
        # (base_pop_persons, growth_rate, tfr, median_age, life_exp)
        "PAK": (202_000_000.0, 0.018, 3.4, 21.0, 67.5),
        "JPN": (121_200_000.0, -0.005, 1.25, 49.0, 84.5),
        "NAM": (2_626_000.0, 0.015, 3.1, 22.5, 65.0),
    }

    for iso3, (base_pop, rate, tfr, med_age, lex) in base_profiles.items():
        for idx, year in enumerate(years):
            obs_type = "estimated" if year <= 2023 else "projected"
            pop = base_pop * ((1.0 + rate) ** idx)
            births = pop * (0.025 if tfr > 2.0 else 0.007)
            deaths = pop * (0.007 if tfr > 2.0 else 0.012)
            net_mig = pop * rate - (births - deaths)

            # Inject an explicit NULL value on NAM's 2022 tfr when include_nulls=True
            tfr_val: float | None = (
                None if (include_nulls and iso3 == "NAM" and year == years[0]) else tfr
            )
            for ind_id, val in (
                ("population_jan1", pop),
                ("births", births),
                ("deaths", deaths),
                ("net_migrants", net_mig),
                ("tfr", tfr_val),
                ("median_age", med_age + 0.2 * idx),
                ("life_expectancy_both", lex + 0.1 * idx),
            ):
                demo_rows.append(
                    (
                        iso3,
                        year,
                        ind_id,
                        val,
                        obs_type,
                        "medium",
                        "un_wpp_2024",
                        SYNTHETIC_TIMESTAMP,
                    )
                )

            per_bin = pop / 202.0
            for sex in ("M", "F"):
                for age in range(101):
                    asfr: float | None = None
                    if sex == "F" and 15 <= age <= 49:
                        asfr = (tfr * 1000.0) / 35.0
                    surv: float | None = None
                    if year <= 2023:
                        if age <= 98:
                            surv = float(lt.big_l[age + 1] / lt.big_l[age])
                        else:
                            surv = float(lt.t[100] / lt.t[99])
                    mig_cell: float | None = (
                        None
                        if (include_nulls and iso3 == "NAM" and age == 100)
                        else net_mig / 202.0
                    )
                    cohort_rows.append(
                        (
                            iso3,
                            year,
                            age,
                            sex,
                            per_bin,
                            asfr,
                            surv,
                            mig_cell,
                            obs_type,
                            "medium",
                            "un_wpp_2024",
                        )
                    )

    demo_df = pd.DataFrame(
        demo_rows,
        columns=[
            "iso3",
            "year",
            "indicator_id",
            "value",
            "observation_type",
            "variant",
            "source_id",
            "ingested_at_utc",
        ],
    )
    cohort_df = pd.DataFrame(
        cohort_rows,
        columns=[
            "iso3",
            "year",
            "age_year",
            "sex",
            "population",
            "asfr_per_1000",
            "survival_ratio",
            "net_migrants",
            "observation_type",
            "variant",
            "source_id",
        ],
    )

    conn = store.connection
    conn.register("_synth_demo_df", demo_df)
    conn.register("_synth_cohort_df", cohort_df)
    try:
        conn.execute(
            """
            INSERT INTO country_demographics (
                iso3, year, indicator_id, value, observation_type,
                variant, source_id, ingested_at_utc
            )
            SELECT
                iso3, year, indicator_id, value, observation_type,
                variant, source_id, ingested_at_utc
            FROM _synth_demo_df
            """
        )
        conn.execute(
            """
            INSERT INTO country_age_sex_cohorts (
                iso3, year, age_year, sex, population, asfr_per_1000,
                survival_ratio, net_migrants, observation_type, variant, source_id
            )
            SELECT
                iso3, year, age_year, sex, population, asfr_per_1000,
                survival_ratio, net_migrants, observation_type, variant, source_id
            FROM _synth_cohort_df
            """
        )
    finally:
        conn.unregister("_synth_demo_df")
        conn.unregister("_synth_cohort_df")
