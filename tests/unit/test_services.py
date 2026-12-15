"""Unit tests for the transport-agnostic shared service layer (T3.1 / ADR-019)."""

from __future__ import annotations

import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InvalidYearRangeError,
    NotReadyError,
    UnknownCountryCodeError,
    UnknownIndicatorError,
)
from popintel.models import CompareRequest, SimulateCohortRequest
from popintel.services import (
    compare_countries,
    get_country_profile,
    get_country_trends,
    get_health,
    list_countries,
    simulate_cohort,
)


def test_health_and_list_countries_catalog_services() -> None:
    with PopIntelStore(":memory:") as empty_store:
        empty_store.bootstrap_schema()
        with pytest.raises(NotReadyError) as exc:
            get_health(empty_store)
        assert exc.value.error_code == "not_ready"

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2022, 2023, 2024))
        health = get_health(store)
        assert health.status == "ok"
        assert health.schema_version == "1.3"
        assert health.ingest_mode == "sample"
        assert health.countries_count == 3

        all_c = list_countries(store)
        assert all_c.data.total == 3
        assert {c.iso3 for c in all_c.data.countries} == {"PAK", "JPN", "NAM"}
        assert all_c.provenance.dataset_version == "2026.12"

        asia = list_countries(store, region="Asia")
        assert asia.data.total == 2
        assert {c.iso3 for c in asia.data.countries} == {"PAK", "JPN"}


def test_country_profile_and_trends_with_aliases_and_projected_toggle() -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2022, 2023, 2024))

        profile_env = get_country_profile(store, "pak", year=2023)
        prof = profile_env.data
        assert prof.iso3 == "PAK"
        assert prof.year == 2023
        assert prof.observation_type == "estimated"
        assert prof.total_population > 0.0
        assert len(prof.age_sex_pyramid) == 21
        assert prof.age_sex_pyramid[0].age_group == "0-4"
        assert prof.age_sex_pyramid[-1].age_group == "100+"
        assert sum(b.total for b in prof.age_sex_pyramid) == pytest.approx(
            prof.total_population, rel=1e-9
        )
        assert profile_env.provenance.year_range == (2023, 2023)
        assert profile_env.provenance.observation_types == ("estimated",)

        # Trends with documented 'population_total' alias and include_projected=True
        trends_all = get_country_trends(
            store,
            "PAK",
            indicators=("population_total", "tfr"),
            start_year=2022,
            end_year=2024,
            include_projected=True,
        )
        assert [s.indicator_id for s in trends_all.data.series] == ["population_jan1", "tfr"]
        pop_pts = trends_all.data.series[0].points
        assert [(p.year, p.observation_type) for p in pop_pts] == [
            (2022, "estimated"),
            (2023, "estimated"),
            (2024, "projected"),
        ]
        assert set(trends_all.provenance.observation_types) == {"estimated", "projected"}

        # include_projected=False seals out 2024+
        trends_est = get_country_trends(
            store,
            "PAK",
            indicators=("population_total",),
            start_year=2022,
            end_year=2024,
            include_projected=False,
        )
        assert [p.year for p in trends_est.data.series[0].points] == [2022, 2023]
        assert trends_est.provenance.observation_types == ("estimated",)

        with pytest.raises(UnknownCountryCodeError):
            get_country_profile(store, "ZZZ")
        with pytest.raises(UnknownIndicatorError):
            get_country_trends(store, "PAK", indicators=("does_not_exist",))
        with pytest.raises(InvalidYearRangeError):
            get_country_trends(store, "PAK", start_year=2025, end_year=2020)


def test_compare_countries_service_provenance_and_lineage_warnings() -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2022, 2023, 2024))
        store.register_indicator_lineage(
            indicator_id="tfr",
            upstream_source_id="un_wpp_2024",
            relationship_type="republished",
        )

        env = compare_countries(
            store,
            CompareRequest(
                iso3_codes=("PAK", "JPN"),
                start_year=2022,
                end_year=2023,
                indicators=("population_total", "tfr"),
            ),
        )
        assert [e.iso3 for e in env.data.entries] == ["PAK", "JPN"]
        assert env.provenance.year_range == (2022, 2023)
        assert env.provenance.observation_types == ("estimated",)
        assert any("tfr" in w and "un_wpp_2024" in w for w in env.provenance.lineage_warnings)

        with pytest.raises(UnknownIndicatorError):
            compare_countries(
                store,
                CompareRequest(
                    iso3_codes=("PAK", "JPN"),
                    start_year=2022,
                    end_year=2023,
                    indicators=("bogus_indicator",),
                ),
            )


@pytest.mark.parametrize(
    ("horizon", "expected_offsets"),
    [
        (5, (0, 5)),
        (15, (0, 15)),
        (20, (0, 15, 20)),
        (30, (0, 15, 30)),
        (50, (0, 15, 30, 50)),
    ],
)
def test_simulate_cohort_short_and_long_horizon_pyramid_snapshots_and_contract(
    horizon: int,
    expected_offsets: tuple[int, ...],
) -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2019, 2020, 2021, 2022, 2023))

        env = simulate_cohort(
            store,
            SimulateCohortRequest(
                iso3="PAK",
                origin_year=2023,
                horizon_years=horizon,
                tfr_target=2.1,
                life_expectancy_delta_years=1.5,
                annual_migration_shock=-10_000.0,
            ),
        )
        data = env.data
        assert data.iso3 == "PAK"
        assert data.target_year == 2023 + horizon
        assert len(data.trajectory) == horizon + 1
        assert data.trajectory[0].observation_type == "estimated"
        assert all(pt.observation_type == "simulated" for pt in data.trajectory[1:])
        assert tuple(s.offset_years for s in data.pyramid_snapshots) == expected_offsets
        assert all(len(s.buckets) == 21 for s in data.pyramid_snapshots)
        assert data.momentum_decomposition is not None
        assert abs(data.momentum_decomposition.reconciliation_error) < 1e-6
        assert data.dividend_window is not None
        assert env.provenance.source_ids == ("leslie_cohort_sim", "un_wpp_2024")
        assert env.provenance.observation_types == ("estimated", "simulated")
        assert env.provenance.year_range == (2023, 2023 + horizon)

        with pytest.raises(InputOutOfBoundsError):
            simulate_cohort(
                store,
                SimulateCohortRequest(iso3="PAK", origin_year=2023, horizon_years=80),
            )
