"""Unit tests for the World Bank WDI API v2 async adapter and contracts (T4.0 / DATA-02)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd  # type: ignore[import-untyped]
import pandera.errors as pa_errors
import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.config import load_sources_config
from popintel.data.adapters.sample_builder import build_sample_bundle, load_sample_bundle
from popintel.data.adapters.world_bank import WorldBankAdapter
from popintel.data.contracts import (
    validate_country_demographics,
    validate_world_bank_countries,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError


def _make_mock_wb_transport(
    *,
    retry_failures_for_code: dict[str, list[int]] | None = None,
) -> tuple[httpx.MockTransport, dict[str, list[int]]]:
    """Build a multi-page MockTransport serving /v2/country and all configured WB indicators."""
    cfg = load_sources_config().world_bank_wdi
    seen_pages: dict[str, list[int]] = {}
    remaining_failures = {k: list(v) for k, v in (retry_failures_for_code or {}).items()}

    country_page_1 = [
        {
            "id": "WLD",
            "iso2Code": "1W",
            "name": "World",
            "region": {"id": "NA", "value": "Aggregates"},
            "incomeLevel": {"id": "NA", "value": "Aggregates"},
        },
        {
            "id": "SSF",
            "iso2Code": "ZG",
            "name": "Sub-Saharan Africa",
            "region": {"id": "NA", "value": "Aggregates"},
            "incomeLevel": {"id": "NA", "value": "Aggregates"},
        },
        {
            "id": "PAK",
            "iso2Code": "PK",
            "name": "Pakistan",
            "region": {"id": "SAS", "value": "South Asia"},
            "incomeLevel": {"id": "LMC", "value": "Lower middle income"},
        },
        {
            "id": "JPN",
            "iso2Code": "JP",
            "name": "Japan",
            "region": {"id": "EAS", "value": "East Asia & Pacific"},
            "incomeLevel": {"id": "HIC", "value": "High income"},
        },
    ]
    country_page_2 = [
        {
            "id": "HIC",
            "iso2Code": "XD",
            "name": "High income",
            "region": {"id": "NA", "value": "Aggregates"},
            "incomeLevel": {"id": "NA", "value": "Aggregates"},
        },
        {
            "id": "EAS",
            "iso2Code": "Z4",
            "name": "East Asia & Pacific",
            "region": {"id": "NA", "value": "Aggregates"},
            "incomeLevel": {"id": "NA", "value": "Aggregates"},
        },
        {
            "id": "NAM",
            "iso2Code": "NA",
            "name": "Namibia",
            "region": {"id": "SSF", "value": "Sub-Saharan Africa"},
            "incomeLevel": {"id": "UMC", "value": "Upper middle income"},
        },
    ]

    indicator_values: dict[str, float] = {
        "NY.GDP.PCAP.PP.KD": 5800.0,
        "NY.GDP.MKTP.KD.ZG": -1.25,  # legitimately negative GDP growth
        "SP.URB.TOTL.IN.ZS": 38.0,
        "SE.SEC.ENRR": 45.0,
        "SE.ADT.1524.LT.ZS": 74.0,
        "SH.DYN.MORT": 58.0,
        "SH.STA.MMRT": 154.0,
        "SH.XPD.CHEX.PC.CD": 42.0,
        "SL.TLF.CACT.ZS": 52.0,
        "SL.UEM.TOTL.ZS": 5.5,
        "SP.POP.TOTL": 240_000_000.0,
        "SP.DYN.TFRT.IN": 3.4,
    }
    valid_codes = {spec.code for spec in cfg.indicators}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        page = int(request.url.params.get("page", "1"))

        if path.endswith("/country"):
            seen_pages.setdefault("/country", []).append(page)
            rows = country_page_1 if page == 1 else country_page_2
            return httpx.Response(200, json=[{"page": page, "pages": 2, "total": 7}, rows])

        if "/indicator/" in path:
            code = path.rsplit("/indicator/", maxsplit=1)[-1]
            if code not in valid_codes:
                return httpx.Response(404, json=[{"message": [{"id": "120", "value": "bad code"}]}])

            fail_queue = remaining_failures.get(code)
            if fail_queue:
                status = fail_queue.pop(0)
                return httpx.Response(status, text="Transient error", headers={"Retry-After": "0"})

            seen_pages.setdefault(code, []).append(page)
            val = indicator_values[code]
            if page == 1:
                rows = [
                    # Aggregates that MUST be excluded
                    {"countryiso3code": "WLD", "date": "2023", "value": val * 20.0},
                    {"countryiso3code": "SSF", "date": "2023", "value": val * 5.0},
                    {"countryiso3code": "HIC", "date": "2023", "value": val * 3.0},
                    # Out-of-range years that MUST be dropped
                    {"countryiso3code": "PAK", "date": "2024", "value": val + 1.0},
                    {"countryiso3code": "PAK", "date": "1949", "value": val - 1.0},
                    # Valid observed + explicit NULL (must NOT become 0.0)
                    {"countryiso3code": "PAK", "date": "2023", "value": val},
                    {"countryiso3code": "PAK", "date": "2022", "value": None},
                ]
            else:
                rows = [
                    {"countryiso3code": "JPN", "date": "2023", "value": val * 1.1},
                    {"countryiso3code": "NAM", "date": "2023", "value": val * 0.9},
                    {"countryiso3code": "NAM", "date": "2022", "value": None},
                ]
            return httpx.Response(200, json=[{"page": page, "pages": 2, "total": 10}, rows])

        return httpx.Response(404, text="Not Found")

    return httpx.MockTransport(handler), seen_pages


def test_wb_adapter_paginates_excludes_aggregates_preserves_namibia_and_nulls() -> None:
    transport, seen_pages = _make_mock_wb_transport()
    adapter = WorldBankAdapter(transport=transport, backoff_base_seconds=0.0)

    result = asyncio.run(adapter.fetch_all_async())

    # Both pages fetched for /country and every configured indicator
    assert seen_pages["/country"] == [1, 2]
    for spec in adapter.wb_cfg.indicators:
        assert seen_pages[spec.code] == [1, 2]
        assert result.indicator_pages_fetched[spec.canonical_id] == 2

    # Aggregates excluded; PAK, JPN, NAM retained with Namibia iso2='NA' intact
    iso3_set = set(result.countries_df["iso3"].tolist())
    assert iso3_set == {"PAK", "JPN", "NAM"}
    assert result.excluded_aggregates_count == 4
    nam_row = result.countries_df.loc[result.countries_df["iso3"] == "NAM"].iloc[0]
    assert nam_row["iso2"] == "NA"
    assert nam_row["income_group"] == "Upper middle income"

    # Demographics: zero aggregate rows, hard <=2023 & >=1950 cutoff, NULLs preserved (never 0.0)
    demo = result.demographics_df
    assert set(demo["iso3"].unique()) == {"PAK", "JPN", "NAM"}
    assert int(demo["year"].min()) >= 1950
    assert int(demo["year"].max()) <= 2023
    assert set(demo["observation_type"].unique()) == {"observed"}

    pak_2022 = demo.loc[(demo["iso3"] == "PAK") & (demo["year"] == 2022)]
    assert len(pak_2022) == len(adapter.wb_cfg.indicators)
    assert bool(pak_2022["value"].isna().all())

    # Negative GDP growth preserved cleanly
    gdp_growth = demo.loc[
        (demo["iso3"] == "PAK")
        & (demo["year"] == 2023)
        & (demo["indicator_id"] == "gdp_growth_annual_pct")
    ]
    assert float(gdp_growth["value"].iloc[0]) == pytest.approx(-1.25)


def test_wb_adapter_retries_transient_429_and_503_with_backoff() -> None:
    transport, _ = _make_mock_wb_transport(
        retry_failures_for_code={"NY.GDP.PCAP.PP.KD": [429, 503]},
    )
    adapter = WorldBankAdapter(transport=transport, backoff_base_seconds=0.0, max_retries=4)

    result = asyncio.run(adapter.fetch_all_async())
    gdp_rows = result.demographics_df.loc[
        result.demographics_df["indicator_id"] == "gdp_per_capita_ppp_const"
    ]
    assert len(gdp_rows) == 5  # PAK 2022/2023, JPN 2023, NAM 2022/2023


def test_wb_adapter_ingest_idempotent_lineage_income_and_sample_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "wb_test.duckdb"
    manifests_dir = tmp_path / "manifests"
    with PopIntelStore(db_path) as store:
        # Empty DB must raise NotReadyError (UN country spine required first)
        store.bootstrap_schema(ingest_mode="empty")
        transport_empty, _ = _make_mock_wb_transport()
        with pytest.raises(NotReadyError):
            WorldBankAdapter(
                transport=transport_empty,
                backoff_base_seconds=0.0,
            ).ingest_to_store(store)

        # Seed UN WPP synthetic spine (PAK, JPN, NAM)
        seed_synthetic_store(store, years=(2022, 2023))
        un_rows_before = int(
            store.execute(
                "SELECT COUNT(*) FROM country_demographics WHERE source_id = 'un_wpp_2024'"
            ).fetchone()[0]  # type: ignore[index]
        )

        # Ingest WB twice to verify idempotency and zero PK collisions
        for _ in range(2):
            transport, _ = _make_mock_wb_transport()
            manifest = WorldBankAdapter(
                transport=transport,
                backoff_base_seconds=0.0,
            ).ingest_to_store(store, manifests_dir=manifests_dir)

        assert manifest.source_id == "world_bank_wdi"
        assert manifest.metrics.row_counts["wb_indicators"] == 12
        assert manifest.metrics.row_counts["wb_indicator_lineage"] == 2
        assert manifest.metrics.row_counts["wb_country_demographics"] == 12 * 5
        assert manifest.metrics.diagnostics["excluded_aggregates_count"] == 4
        assert manifest.metrics.diagnostics["namibia_iso2_preserved"] is True

        # UN WPP rows untouched
        un_rows_after = int(
            store.execute(
                "SELECT COUNT(*) FROM country_demographics WHERE source_id = 'un_wpp_2024'"
            ).fetchone()[0]  # type: ignore[index]
        )
        assert un_rows_after == un_rows_before

        # Income groups updated on countries table without breaking Namibia iso2='NA'
        country_meta = {
            str(r[0]): (r[1], r[2])
            for r in store.execute("SELECT iso3, iso2, income_group FROM countries").fetchall()
        }
        assert country_meta["PAK"][1] == "Lower middle income"
        assert country_meta["JPN"][1] == "High income"
        assert country_meta["NAM"] == ("NA", "Upper middle income")

        # Mandatory upstream lineage rows registered
        lineage_rows = store.execute(
            "SELECT indicator_id, upstream_source_id, relationship_type "
            "FROM indicator_lineage ORDER BY indicator_id"
        ).fetchall()
        assert lineage_rows == [
            ("wb_population_total", "un_wpp_2024", "republished"),
            ("wb_tfr", "un_wpp_2024", "republished"),
        ]

        # Build sample bundle and verify WB + lineage + NULL round-trip into a fresh DB
        sample_pq = tmp_path / "sample.parquet"
        sample_mf = tmp_path / "sample.manifest.json"
        built = build_sample_bundle(
            store,
            output_parquet=sample_pq,
            manifest_path=sample_mf,
            countries_iso3=("PAK", "JPN", "NAM"),
        )
        assert built.row_counts["indicator_lineage"] == 2
        assert {lin.indicator_id for lin in built.indicator_lineage} == {
            "wb_population_total",
            "wb_tfr",
        }

    reloaded_db = tmp_path / "reloaded.duckdb"
    with PopIntelStore(reloaded_db) as rstore:
        load_res = load_sample_bundle(rstore, parquet_path=sample_pq, manifest_path=sample_mf)
        assert load_res.row_counts["indicator_lineage"] == 2
        null_wb = int(
            rstore.execute(
                "SELECT COUNT(*) FROM country_demographics "
                "WHERE source_id = 'world_bank_wdi' AND value IS NULL"
            ).fetchone()[0]  # type: ignore[index]
        )
        assert null_wb == 12 * 2  # PAK 2022 + NAM 2022 across 12 indicators


def test_wb_contracts_reject_aggregates_and_post_cutoff_rows() -> None:
    bad_meta = pd.DataFrame(
        [
            {
                "iso3": "XYZ",
                "iso2": "XY",
                "country_name": "Fake Aggregate",
                "region_id": "NA",
                "region_value": "Aggregates",
                "income_group": None,
            }
        ]
    )
    with pytest.raises(pa_errors.SchemaErrors):
        validate_world_bank_countries(bad_meta)

    bad_wb_demo = pd.DataFrame(
        [
            {
                "iso3": "PAK",
                "year": 2024,
                "indicator_id": "gdp_per_capita_ppp_const",
                "value": 6000.0,
                "observation_type": "observed",
                "variant": "medium",
                "source_id": "world_bank_wdi",
                "ingested_at_utc": datetime.now(UTC).replace(tzinfo=None),
            }
        ]
    )
    with pytest.raises(pa_errors.SchemaErrors):
        validate_country_demographics(bad_wb_demo)
