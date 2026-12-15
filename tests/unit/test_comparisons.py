"""Unit tests for multi-country demographic comparisons (T1.7 / FEAT-02)."""

from __future__ import annotations

import math

import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.analytics.comparisons import (
    CRUDE_RATE_AGE_STRUCTURE_CAVEAT,
    CountryComparisonInput,
    build_country_comparison,
    compare_countries_from_store,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    InvalidYearRangeError,
    UnknownCountryCodeError,
)


def test_pure_comparison_reports_both_pct_and_absolute_change_with_age_structure_caveat() -> None:
    records = [
        CountryComparisonInput(
            iso3="PAK",
            country_name="Pakistan",
            pop_start=154_000_000.0,
            pop_end=245_673_401.0,
            start_observation_type="estimated",
            end_observation_type="estimated",
            tfr_start=5.0,
            tfr_end=3.6,
            median_age_start=17.5,
            median_age_end=20.6,
            cdr_end=6.4,
            cbr_end=27.5,
            life_expectancy_end=67.6,
        ),
        CountryComparisonInput(
            iso3="JPN",
            country_name="Japan",
            pop_start=126_800_000.0,
            pop_end=124_370_947.0,
            start_observation_type="estimated",
            end_observation_type="estimated",
            tfr_start=1.35,
            tfr_end=1.22,
            median_age_start=41.2,
            median_age_end=49.5,
            cdr_end=12.6,
            cbr_end=6.1,
            life_expectancy_end=84.7,
        ),
    ]

    result = build_country_comparison(records, start_year=2000, end_year=2023)
    assert result.horizon_years == 23
    assert [e.iso3 for e in result.entries] == ["PAK", "JPN"]

    pak, jpn = result.entries
    assert pak.absolute_change_persons == pytest.approx(245_673_401.0 - 154_000_000.0)
    assert pak.total_pct_change > 59.0
    assert pak.annualized_growth_pct > 2.0
    assert pak.growth_class == "high"

    assert jpn.absolute_change_persons < 0.0
    assert jpn.annualized_growth_pct < 0.0
    assert jpn.growth_class == "negative"

    # Pre-computed pairwise delta (PAK - JPN)
    assert len(result.pairwise_deltas) == 1
    delta = result.pairwise_deltas[0]
    assert (delta.left_iso3, delta.right_iso3) == ("PAK", "JPN")
    assert delta.absolute_change_diff_persons == pytest.approx(
        pak.absolute_change_persons - jpn.absolute_change_persons
    )
    assert delta.annualized_growth_diff_pp == pytest.approx(
        pak.annualized_growth_pct - jpn.annualized_growth_pct
    )

    # Mandatory crude-rate age-structure caveat + Japan-vs-Pakistan paradox disclosure.
    assert CRUDE_RATE_AGE_STRUCTURE_CAVEAT in result.caveats
    assert any("Age-structure effect observed" in c and "JPN" in c for c in result.caveats)
    assert not any("projected data" in c for c in result.caveats)


def test_comparison_flags_projected_window_and_rejects_bad_inputs() -> None:
    rec = CountryComparisonInput(
        iso3="PAK",
        country_name="Pakistan",
        pop_start=240_000_000.0,
        pop_end=260_000_000.0,
        start_observation_type="estimated",
        end_observation_type="projected",
    )
    res = build_country_comparison([rec], start_year=2023, end_year=2025)
    assert any("projected data" in c for c in res.caveats)

    with pytest.raises(InvalidYearRangeError):
        build_country_comparison([rec], start_year=2023, end_year=2023)

    bad_pop = CountryComparisonInput(
        iso3="PAK",
        country_name="Pakistan",
        pop_start=math.nan,
        pop_end=260_000_000.0,
        start_observation_type="estimated",
        end_observation_type="projected",
    )
    with pytest.raises(InputOutOfBoundsError):
        build_country_comparison([bad_pop], start_year=2023, end_year=2025)


def test_compare_countries_from_store_order_dedup_and_error_guards() -> None:
    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store, years=(2022, 2023, 2024))

        # Preserves caller order while deduplicating & normalizing case.
        res = compare_countries_from_store(
            store,
            ["nam", "PAK", "NAM", "jpn"],
            start_year=2022,
            end_year=2023,
        )
        assert [e.iso3 for e in res.entries] == ["NAM", "PAK", "JPN"]
        assert res.source_ids == ("un_wpp_2024",)
        assert res.observation_types == ("estimated",)
        assert all(e.dependency_ratio_total_end is not None for e in res.entries)
        assert len(res.pairwise_deltas) == 3

        # Invalid year range rejected
        with pytest.raises(InvalidYearRangeError):
            compare_countries_from_store(store, ["PAK", "JPN"], start_year=2023, end_year=2022)

        # Unknown country rejected
        with pytest.raises(UnknownCountryCodeError):
            compare_countries_from_store(store, ["PAK", "ZZZ"], start_year=2022, end_year=2023)

        # Missing endpoint year for a valid country raises InsufficientDataError
        with pytest.raises(InsufficientDataError):
            compare_countries_from_store(store, ["PAK", "JPN"], start_year=2000, end_year=2023)

        # NULL population_jan1 at endpoint also raises InsufficientDataError
        store.execute(
            "UPDATE country_demographics SET value = NULL "
            "WHERE iso3 = 'NAM' AND year = 2023 AND indicator_id = 'population_jan1'"
        )
        with pytest.raises(InsufficientDataError):
            compare_countries_from_store(store, ["PAK", "NAM"], start_year=2022, end_year=2023)
