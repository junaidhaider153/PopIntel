"""Unit tests for DuckDB store bootstrap, read-only mode, provenance, and ML cutoff guards."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from popintel.db.store import ML_PANEL_COLUMNS, PopIntelStore
from popintel.exceptions import (
    NotReadyError,
    ProjectedDataForbiddenError,
    ReadOnlyStoreError,
)


def _seed_sample_panel(store: PopIntelStore) -> None:
    store.bootstrap_schema(ingest_mode="sample")
    store.register_data_source(
        source_id="un_wpp_2024",
        publisher="UN DESA",
        dataset_name="World Population Prospects 2024",
        release_version="2024",
        source_url="https://population.un.org/wpp/",
        license_name="CC BY 3.0 IGO",
        file_sha256="abc123",
    )
    store.execute(
        "INSERT INTO countries (iso3, country_name, region, is_sovereign_entity) "
        "VALUES ('PAK', 'Pakistan', 'Asia', TRUE), "
        "('JPN', 'Japan', 'Asia', TRUE), "
        "('PRI', 'Puerto Rico', 'Americas', FALSE)"
    )
    store.execute(
        "INSERT INTO indicators "
        "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
        "VALUES "
        "('tfr', 'un_wpp_2024', 'TFR', 'Total Fertility Rate', 'fertility', 'births_per_woman'), "
        "('population_jan1', 'un_wpp_2024', 'TPopulation1Jan', "
        "'Population Jan 1', 'population', 'persons')"
    )
    rows = [
        ("PAK", 2022, "tfr", 3.5, "estimated"),
        ("PAK", 2023, "tfr", 3.4, "estimated"),
        ("PAK", 2024, "tfr", 3.3, "projected"),
        ("PAK", 2023, "population_jan1", 240_000_000.0, "derived"),
        ("JPN", 2023, "tfr", 1.2, "estimated"),
        ("JPN", 2023, "population_jan1", 123_000_000.0, "observed"),
        ("PRI", 2023, "tfr", 1.0, "estimated"),
    ]
    for iso3, year, indicator_id, value, obs_type in rows:
        store.execute(
            "INSERT INTO country_demographics "
            "(iso3, year, indicator_id, value, observation_type, "
            "variant, source_id, ingested_at_utc) "
            "VALUES (?, ?, ?, ?, ?, 'medium', 'un_wpp_2024', now())",
            [iso3, year, indicator_id, value, obs_type],
        )


def test_bootstrap_schema_is_idempotent_and_populates_schema_meta(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "popintel.duckdb"
    with PopIntelStore(db_file) as store:
        store.bootstrap_schema(ingest_mode="sample")
        meta_first = store.get_schema_meta()
        assert meta_first["schema_version"] == "1.3"
        assert meta_first["dataset_version"] == "2026.12"
        assert meta_first["ingest_mode"] == "sample"
        assert "built_at_utc" in meta_first

        # Re-running bootstrap_schema must succeed and update ingest_mode cleanly.
        store.bootstrap_schema(ingest_mode="full")
        meta_second = store.get_schema_meta()
        assert meta_second["ingest_mode"] == "full"


def test_close_is_idempotent_and_releases_file_lock_even_on_exception(tmp_path: Path) -> None:
    db_file = tmp_path / "locks.duckdb"
    with pytest.raises(ValueError, match="boom"), PopIntelStore(db_file) as store:
        store.bootstrap_schema()
        raise ValueError("boom")

    assert store.is_closed is True
    store.close()  # second close must be a no-op
    with pytest.raises(RuntimeError, match="closed"):
        _ = store.connection

    # Reopening in read-only and then writable mode proves file lock was released.
    with PopIntelStore(db_file, read_only=True) as ro_store:
        assert ro_store.get_schema_meta()["schema_version"] == "1.3"
    with PopIntelStore(db_file, read_only=False) as rw_store:
        rw_store.set_schema_meta("ingest_mode", "sample")
        assert rw_store.get_schema_meta()["ingest_mode"] == "sample"


def test_read_only_mode_guards_missing_file_and_writes(tmp_path: Path) -> None:
    with pytest.raises(NotReadyError) as missing_exc:
        PopIntelStore(tmp_path / "does_not_exist.duckdb", read_only=True)
    assert missing_exc.value.error_code == "not_ready"

    with pytest.raises(ValueError, match="in-memory"):
        PopIntelStore(":memory:", read_only=True)

    db_file = tmp_path / "serving.duckdb"
    with PopIntelStore(db_file) as rw:
        _seed_sample_panel(rw)

    with PopIntelStore(db_file, read_only=True) as ro:
        assert ro.read_only is True
        assert ro.get_schema_meta()["ingest_mode"] == "sample"
        panel = ro.fetch_ml_panel()
        assert len(panel) == 4
        with pytest.raises(ReadOnlyStoreError) as ro_exc:
            ro.bootstrap_schema()
        assert ro_exc.value.error_code == "read_only_store"
        with pytest.raises(ReadOnlyStoreError):
            ro.set_schema_meta("ingest_mode", "full")
        with pytest.raises(duckdb.Error):
            ro.execute("INSERT INTO schema_meta VALUES ('x', 'y')")


def test_fetch_ml_panel_enforces_2023_cutoff_and_filters() -> None:
    with PopIntelStore(":memory:") as store:
        _seed_sample_panel(store)

        with pytest.raises(ProjectedDataForbiddenError) as exc_info:
            store.fetch_ml_panel(cutoff_year=2024)
        assert exc_info.value.error_code == "projected_data_forbidden"

        # Default cutoff_year=None uses hard_observed_cutoff_year (2023)
        full_panel = store.fetch_ml_panel()
        assert tuple(full_panel.columns) == ML_PANEL_COLUMNS
        assert int(full_panel["year"].max()) == 2023
        assert set(full_panel["iso3"]) == {"PAK", "JPN"}
        assert set(full_panel["observation_type"]) == {"estimated", "observed"}
        assert len(full_panel) == 4

        # Earlier cutoff_year restricts rows further
        panel_2022 = store.fetch_ml_panel(cutoff_year=2022)
        assert list(panel_2022["year"]) == [2022]
        assert list(panel_2022["iso3"]) == ["PAK"]

        # Parameterized indicator and iso3 filters
        filtered = store.fetch_ml_panel(indicators=["tfr"], iso3_codes=["JPN"])
        assert len(filtered) == 1
        assert filtered.iloc[0]["iso3"] == "JPN"
        assert filtered.iloc[0]["indicator_id"] == "tfr"

        # SQL-injection-like literal in filter value stays safely parameterized
        injected = store.fetch_ml_panel(iso3_codes=["PAK' OR '1'='1"])
        assert injected.empty
        assert tuple(injected.columns) == ML_PANEL_COLUMNS


def test_fetch_ml_panel_handles_explicit_empty_filter_lists() -> None:
    with PopIntelStore(":memory:") as store:
        _seed_sample_panel(store)

        empty_ind = store.fetch_ml_panel(indicators=[])
        assert empty_ind.empty
        assert tuple(empty_ind.columns) == ML_PANEL_COLUMNS

        empty_iso = store.fetch_ml_panel(iso3_codes=[])
        assert empty_iso.empty
        assert tuple(empty_iso.columns) == ML_PANEL_COLUMNS


def test_store_rejects_cutoff_above_2023_at_init() -> None:
    with pytest.raises(ProjectedDataForbiddenError):
        PopIntelStore(":memory:", hard_observed_cutoff_year=2024)


def test_data_source_and_indicator_lineage_provenance_upserts() -> None:
    with PopIntelStore(":memory:") as store:
        store.bootstrap_schema()
        store.register_data_source(
            source_id="un_wpp_2024",
            publisher="UN DESA",
            dataset_name="WPP 2024",
            release_version="2024",
            source_url="https://population.un.org/wpp/",
            license_name="CC BY 3.0 IGO",
            file_sha256="sha-v1",
        )
        store.register_data_source(
            source_id="world_bank_wdi",
            publisher="World Bank Group",
            dataset_name="WDI",
            release_version="2026.12",
            source_url="https://api.worldbank.org/v2",
            license_name="CC BY 4.0",
        )
        # Upsert existing source with updated hash and notes
        store.register_data_source(
            source_id="un_wpp_2024",
            publisher="UN DESA",
            dataset_name="WPP 2024",
            release_version="2024-rev1",
            source_url="https://population.un.org/wpp/",
            license_name="CC BY 3.0 IGO",
            file_sha256="sha-v2",
            notes="Includes Togo Jan 2026 interim update",
        )
        src_row = store.execute(
            "SELECT release_version, file_sha256, notes FROM data_sources WHERE source_id = ?",
            ["un_wpp_2024"],
        ).fetchone()
        assert src_row == ("2024-rev1", "sha-v2", "Includes Togo Jan 2026 interim update")

        store.execute(
            "INSERT INTO indicators "
            "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
            "VALUES ('wb_population_total', 'world_bank_wdi', 'SP.POP.TOTL', 'Total Population', "
            "'population_crosscheck', 'persons')"
        )
        store.register_indicator_lineage(
            indicator_id="wb_population_total",
            upstream_source_id="un_wpp_2024",
            relationship_type="derived_from",
            notes="World Bank total population republishes UN WPP",
        )
        lineage = store.get_indicator_lineage("wb_population_total")
        assert len(lineage) == 1
        assert lineage.iloc[0]["upstream_source_id"] == "un_wpp_2024"
        assert lineage.iloc[0]["relationship_type"] == "derived_from"

        all_lineage = store.get_indicator_lineage()
        assert len(all_lineage) == 1
