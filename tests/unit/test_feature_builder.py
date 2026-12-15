"""Unit tests for the leakage-safe ML feature builder and VIF audit (T4.1 / FEAT-03 / FEAT-04)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError
from popintel.features.builder import (
    build_feature_matrix_from_frames,
    build_ml_feature_panel,
    run_vif_audit,
)


def _make_synthetic_frames(
    *,
    years: range = range(1995, 2024),
    drop_pak_year: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic multi-country frames (1995..2023) with realistic covariates & nulls."""
    countries_df = pd.DataFrame(
        [
            {
                "iso3": "PAK",
                "country_name": "Pakistan",
                "region": "Asia",
                "income_group": "Lower middle income",
                "is_sovereign_entity": True,
            },
            {
                "iso3": "JPN",
                "country_name": "Japan",
                "region": "Asia",
                "income_group": "High income",
                "is_sovereign_entity": True,
            },
            {
                "iso3": "BRA",
                "country_name": "Brazil",
                "region": "Latin America",
                "income_group": "Upper middle income",
                "is_sovereign_entity": True,
            },
            {
                "iso3": "HKG",
                "country_name": "Hong Kong SAR",
                "region": "Asia",
                "income_group": "High income",
                "is_sovereign_entity": False,
            },
            {
                "iso3": "ISL",
                "country_name": "Iceland",
                "region": "Europe",
                "income_group": "High income",
                "is_sovereign_entity": True,
            },
        ]
    )

    base_pop = {
        "PAK": 120_000_000.0,
        "JPN": 125_000_000.0,
        "BRA": 160_000_000.0,
        "HKG": 6_500_000.0,
        "ISL": 280_000.0,
    }
    growth = {"PAK": 1.022, "JPN": 0.998, "BRA": 1.011, "HKG": 1.006, "ISL": 1.010}
    base_tfr = {"PAK": 5.2, "JPN": 1.45, "BRA": 2.4, "HKG": 1.1, "ISL": 2.0}

    demo_rows: list[dict[str, Any]] = []
    cohort_rows: list[dict[str, Any]] = []

    for idx_c, iso3 in enumerate(["PAK", "JPN", "BRA", "HKG", "ISL"]):
        for yr in years:
            if iso3 == "PAK" and drop_pak_year is not None and yr == drop_pak_year:
                continue
            dt = yr - years.start
            pop = base_pop[iso3] * (growth[iso3] ** dt)
            tfr = max(0.8, base_tfr[iso3] - 0.05 * dt + 0.02 * np.sin(dt + idx_c))
            med_age = 18.0 + 7.0 * idx_c + 0.25 * dt
            e0 = 61.0 + 4.5 * idx_c + 0.22 * dt
            nmr = -1.5 + 0.8 * idx_c + 0.15 * np.cos(dt)
            cbr = 8.0 + 6.5 * tfr
            cdr = 12.0 - 0.1 * (e0 - 60.0)
            urb = min(98.0, 30.0 + 14.0 * idx_c + 0.4 * dt)
            u5 = max(2.0, 90.0 - 15.0 * idx_c - 1.2 * dt)
            gdp_g = 3.2 - 0.4 * idx_c + 0.5 * np.sin(dt * 0.7)
            # Intentional sparse missingness on youth_literacy_rate_pct (must stay NaN, never 0.0)
            youth_lit = np.nan if (yr % 2 == 0) else 85.0 - 5.0 * idx_c + 0.2 * dt

            ind_map: dict[str, tuple[float, str, str]] = {
                "population_jan1": (pop, "estimated", "un_wpp_2024"),
                "tfr": (tfr, "estimated", "un_wpp_2024"),
                "nrr": (tfr * 0.47, "estimated", "un_wpp_2024"),
                "srb": (105.0, "estimated", "un_wpp_2024"),
                "crude_birth_rate": (cbr, "estimated", "un_wpp_2024"),
                "crude_death_rate": (cdr, "estimated", "un_wpp_2024"),
                "median_age": (med_age, "estimated", "un_wpp_2024"),
                "life_expectancy_both": (e0, "estimated", "un_wpp_2024"),
                "life_expectancy_male": (e0 - 2.0, "estimated", "un_wpp_2024"),
                "life_expectancy_female": (e0 + 2.2, "estimated", "un_wpp_2024"),
                "infant_mortality_per_1000": (u5 * 0.75, "estimated", "un_wpp_2024"),
                "net_migration_rate_per_1000": (nmr, "estimated", "un_wpp_2024"),
                "urban_population_pct": (urb, "observed", "world_bank_wdi"),
                "under5_mortality_per_1000": (u5, "observed", "world_bank_wdi"),
                "gdp_growth_annual_pct": (gdp_g, "observed", "world_bank_wdi"),
                "gdp_per_capita_ppp_const": (
                    4000.0 * (idx_c + 1) + 120.0 * dt,
                    "observed",
                    "world_bank_wdi",
                ),
                "youth_literacy_rate_pct": (youth_lit, "observed", "world_bank_wdi"),
                # Upstream-duplicated WB indicators that MUST be excluded from feature_columns
                "wb_population_total": (pop * 1.001, "observed", "world_bank_wdi"),
                "wb_tfr": (tfr + 0.01, "observed", "world_bank_wdi"),
            }
            for ind_id, (val, obs_t, src_id) in ind_map.items():
                demo_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "indicator_id": ind_id,
                        "value": val,
                        "observation_type": obs_t,
                        "source_id": src_id,
                    }
                )

            # Minimal cohort age-bands summing to exact pop (exact collinearity: shares sum to 100)
            s_young = max(0.12, 0.36 - 0.05 * idx_c - 0.002 * dt)
            s_old = min(0.32, 0.05 + 0.04 * idx_c + 0.003 * dt)
            s_work = 1.0 - s_young - s_old
            cohort_rows.extend(
                [
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": 8,
                        "sex": "M",
                        "population": pop * s_young,
                        "asfr_per_1000": np.nan,
                        "observation_type": "estimated",
                    },
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": 17,
                        "sex": "F",
                        "population": pop * s_work,
                        "asfr_per_1000": 45.0 - 8.0 * idx_c - 0.4 * dt,
                        "observation_type": "estimated",
                    },
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": 72,
                        "sex": "F",
                        "population": pop * s_old,
                        "asfr_per_1000": np.nan,
                        "observation_type": "estimated",
                    },
                ]
            )

    return countries_df, pd.DataFrame(demo_rows), pd.DataFrame(cohort_rows)


def test_mutating_future_rows_leaves_origin_features_bit_for_bit_identical() -> None:
    """Core FEAT-03 acceptance test: mutating t+1..2023 must NOT alter ANY feature at origin t."""
    countries_df, demo_df, cohorts_df = _make_synthetic_frames()
    pivot_origin = 2015

    panel_base = build_feature_matrix_from_frames(
        countries_df,
        demo_df,
        cohorts_df,
        first_origin_year=2000,
    )

    demo_mut = demo_df.copy()
    cohorts_mut = cohorts_df.copy()
    demo_mut.loc[demo_mut["year"] > pivot_origin, "value"] = (
        demo_mut.loc[demo_mut["year"] > pivot_origin, "value"] * 10.0 + 777.0
    )
    cohorts_mut.loc[cohorts_mut["year"] > pivot_origin, "population"] *= 5.0
    cohorts_mut.loc[cohorts_mut["year"] > pivot_origin, "asfr_per_1000"] = 250.0

    panel_mut = build_feature_matrix_from_frames(
        countries_df,
        demo_mut,
        cohorts_mut,
        first_origin_year=2000,
    )

    feat_cols = list(panel_base.feature_columns)
    base_slice = panel_base.df.loc[
        panel_base.df["year"] <= pivot_origin, ["iso3", "year", *feat_cols]
    ].reset_index(drop=True)
    mut_slice = panel_mut.df.loc[
        panel_mut.df["year"] <= pivot_origin, ["iso3", "year", *feat_cols]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_slice, mut_slice, check_exact=True)

    # Confirm the future mutation actually changed the forward target at origin 2015
    base_target = panel_base.df.loc[
        (panel_base.df["iso3"] == "PAK") & (panel_base.df["year"] == pivot_origin),
        "annualized_5y_growth_pct",
    ].iloc[0]
    mut_target = panel_mut.df.loc[
        (panel_mut.df["iso3"] == "PAK") & (panel_mut.df["year"] == pivot_origin),
        "annualized_5y_growth_pct",
    ].iloc[0]
    assert abs(float(mut_target) - float(base_target)) > 1.0


def test_calendar_exact_lags_and_rollings_never_drift_on_missing_year() -> None:
    """Dropping year 2012 must make 2013 lag_1y NaN and 2013 lag_5y equal 2008 (zero row drift)."""
    countries_df, demo_df, cohorts_df = _make_synthetic_frames(drop_pak_year=2012)
    panel = build_feature_matrix_from_frames(
        countries_df,
        demo_df,
        cohorts_df,
        first_origin_year=2005,
    )

    pak = panel.df.loc[panel.df["iso3"] == "PAK"].set_index("year")
    assert 2012 not in pak.index

    # 2013 - 1 = 2012 (missing) -> MUST be NaN, never 2011
    assert np.isnan(float(pak.loc[2013, "tfr_lag_1y"]))
    # 2013 - 5 = 2008 (present) -> MUST equal exact 2008 TFR
    assert float(pak.loc[2013, "tfr_lag_5y"]) == pytest.approx(float(pak.loc[2008, "tfr"]))
    # 5-year rolling window [2009..2013] includes missing 2012 -> MUST be NaN
    assert np.isnan(float(pak.loc[2013, "tfr_roll_mean_5y"]))
    # 2018 window [2014..2018] is contiguous -> exact mean of those 5 years
    expected_2018_roll = float(pak.loc[[2014, 2015, 2016, 2017, 2018], "tfr"].mean())
    assert float(pak.loc[2018, "tfr_roll_mean_5y"]) == pytest.approx(expected_2018_roll)


def test_rejects_post_2023_and_projected_rows() -> None:
    countries_df, demo_df, cohorts_df = _make_synthetic_frames(years=range(2010, 2024))

    # Post-cutoff year 2024 in demographics
    demo_2024 = pd.concat(
        [
            demo_df,
            pd.DataFrame(
                [
                    {
                        "iso3": "PAK",
                        "year": 2024,
                        "indicator_id": "tfr",
                        "value": 3.1,
                        "observation_type": "projected",
                        "source_id": "un_wpp_2024",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ProjectedDataForbiddenError):
        build_feature_matrix_from_frames(countries_df, demo_2024, cohorts_df)

    # Disallowed observation_type even at year <= 2023
    cohorts_proj = cohorts_df.copy()
    cohorts_proj.loc[cohorts_proj.index[0], "observation_type"] = "projected"
    with pytest.raises(ProjectedDataForbiddenError):
        build_feature_matrix_from_frames(countries_df, demo_df, cohorts_proj)

    # Origin 2019 + horizon 5 = 2024 > 2023 when target is required
    with pytest.raises(ProjectedDataForbiddenError):
        build_feature_matrix_from_frames(
            countries_df,
            demo_df,
            cohorts_df,
            max_origin_year=2019,
            require_target=True,
        )


def test_column_separation_lineage_exclusion_country_filters_and_nan_preservation() -> None:
    countries_df, demo_df, cohorts_df = _make_synthetic_frames()
    panel = build_feature_matrix_from_frames(
        countries_df,
        demo_df,
        cohorts_df,
        first_origin_year=2005,
    )

    # Explicit column separation
    id_set = set(panel.id_columns)
    feat_set = set(panel.feature_columns)
    tgt_set = set(panel.target_columns)
    assert id_set.isdisjoint(feat_set)
    assert id_set.isdisjoint(tgt_set)
    assert feat_set.isdisjoint(tgt_set)
    assert list(panel.df.columns) == [
        *panel.id_columns,
        *panel.feature_columns,
        *panel.target_columns,
    ]

    # Upstream-duplicated WB indicators strictly excluded from feature_columns
    assert "wb_population_total" not in feat_set
    assert "wb_tfr" not in feat_set
    assert set(panel.excluded_lineage_indicators) == {"wb_population_total", "wb_tfr"}

    # Non-sovereign (HKG) and below 1M floor (ISL) excluded
    assert set(panel.df["iso3"].unique()) == {"BRA", "JPN", "PAK"}
    assert int(panel.df["year"].max()) == 2018

    # Missingness preserved as NaN (never zero-imputed)
    even_lit = panel.df.loc[panel.df["year"] % 2 == 0, "youth_literacy_rate_pct"]
    assert bool(even_lit.isna().all())


def test_vif_audit_pre_holdout_exact_collinearity_json_safe_and_non_mutating(
    tmp_path: Path,
) -> None:
    countries_df, demo_df, cohorts_df = _make_synthetic_frames()
    panel = build_feature_matrix_from_frames(
        countries_df,
        demo_df,
        cohorts_df,
        first_origin_year=2000,
    )

    nan_mask_before = panel.df[list(panel.feature_columns)].isna().copy()
    out_json = tmp_path / "feature_collinearity.json"

    audit = run_vif_audit(
        panel,
        feature_columns=(
            "age_0_14_pct",
            "age_15_64_pct",
            "age_65_plus_pct",
            "tfr",
            "median_age",
            "youth_literacy_rate_pct",
        ),
        output_path=out_json,
    )

    # Defaults to pre-holdout screening ceiling (2013), never touching fold_3_holdout (2018)
    assert audit.max_origin_year_audited == 2013
    expected_rows = int((panel.df["year"] <= 2013).sum())
    assert audit.rows_audited == expected_rows

    # Exact collinearity (age_0_14_pct + age_15_64_pct + age_65_plus_pct == 100) flagged safely
    by_feat = {item.feature: item for item in audit.features}
    for share_col in ("age_0_14_pct", "age_15_64_pct", "age_65_plus_pct"):
        assert by_feat[share_col].is_exact_collinear is True
        assert by_feat[share_col].flagged_high_vif is True
        assert by_feat[share_col].vif is None

    # High-missing feature (> 0.40) flagged honestly
    assert by_feat["youth_literacy_rate_pct"].flagged_high_missing is True
    assert "youth_literacy_rate_pct" in audit.high_missing_features

    # Strict JSON check: zero bare Infinity or NaN tokens allowed
    raw_text = out_json.read_text(encoding="utf-8")

    def _reject_non_finite_constant(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token!r}")

    parsed = json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    assert parsed["max_origin_year_audited"] == 2013

    # Original panel.df NaNs were NEVER mutated by run_vif_audit()
    nan_mask_after = panel.df[list(panel.feature_columns)].isna()
    pd.testing.assert_frame_equal(nan_mask_before, nan_mask_after)


def test_build_ml_feature_panel_queries_store_cleanly(tmp_path: Path) -> None:
    countries_df, demo_df, cohorts_df = _make_synthetic_frames(years=range(2005, 2024))
    db_path = tmp_path / "feat_store.duckdb"
    with PopIntelStore(db_path) as store:
        store.bootstrap_schema(ingest_mode="sample")
        store.register_data_source(
            source_id="un_wpp_2024",
            publisher="Test",
            dataset_name="UN",
            release_version="test",
            source_url="https://example.invalid/un",
            license_name="MIT",
        )
        store.register_data_source(
            source_id="world_bank_wdi",
            publisher="Test",
            dataset_name="WB",
            release_version="test",
            source_url="https://example.invalid/wb",
            license_name="MIT",
        )
        for rec in countries_df.to_dict(orient="records"):
            store.execute(
                "INSERT INTO countries "
                "(iso3, country_name, region, income_group, is_sovereign_entity) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    rec["iso3"],
                    rec["country_name"],
                    rec["region"],
                    rec["income_group"],
                    bool(rec["is_sovereign_entity"]),
                ],
            )
        for ind_id, src_id in (
            demo_df[["indicator_id", "source_id"]].drop_duplicates().itertuples(index=False)
        ):
            store.execute(
                "INSERT INTO indicators "
                "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
                "VALUES (?, ?, ?, ?, 'test', 'unit')",
                [ind_id, src_id, ind_id, ind_id],
            )
        demo_insert = demo_df.copy()
        demo_insert["variant"] = "medium"
        demo_insert["ingested_at_utc"] = pd.Timestamp("2026-12-14 00:00:00")
        store.connection.register("_tmp_demo", demo_insert)
        store.execute(
            "INSERT INTO country_demographics (iso3, year, indicator_id, value, observation_type, "
            "variant, source_id, ingested_at_utc) "
            "SELECT iso3, year, indicator_id, value, observation_type, variant, source_id, "
            "ingested_at_utc FROM _tmp_demo"
        )
        store.connection.unregister("_tmp_demo")

        coh_insert = cohorts_df.copy()
        coh_insert["survival_ratio"] = np.nan
        coh_insert["net_migrants"] = np.nan
        coh_insert["variant"] = "medium"
        coh_insert["source_id"] = "un_wpp_2024"
        store.connection.register("_tmp_coh", coh_insert)
        store.execute(
            "INSERT INTO country_age_sex_cohorts (iso3, year, age_year, sex, population, "
            "asfr_per_1000, survival_ratio, net_migrants, observation_type, variant, source_id) "
            "SELECT iso3, year, age_year, sex, population, asfr_per_1000, survival_ratio, "
            "net_migrants, observation_type, variant, source_id FROM _tmp_coh"
        )
        store.connection.unregister("_tmp_coh")

        panel = build_ml_feature_panel(store, first_origin_year=2010)
        assert not panel.df.empty
        assert set(panel.df["iso3"].unique()) == {"BRA", "JPN", "PAK"}
        assert int(panel.df["year"].min()) == 2010
        assert int(panel.df["year"].max()) == 2018
        assert "wb_population_total" not in panel.feature_columns
        assert "wb_tfr" not in panel.feature_columns
