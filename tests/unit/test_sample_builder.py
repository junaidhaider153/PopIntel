"""Unit tests for the offline 15-country sample bundle builder and loader (T1.6 / DATA-03)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from tests.fixtures.synthetic_panel import SYNTHETIC_TIMESTAMP, seed_synthetic_store

from popintel.config import load_sources_config
from popintel.data.adapters.sample_builder import (
    BYTES_PER_MIB,
    SampleBundleManifest,
    build_sample_bundle,
    load_sample_bundle,
)
from popintel.data.base import sha256_file
from popintel.db.store import PopIntelStore
from popintel.exceptions import InsufficientDataError, NotReadyError

ROOT = Path(__file__).resolve().parents[2]


def test_sample_round_trip_preserves_exact_dtypes_nulls_and_timestamps(tmp_path: Path) -> None:
    parquet_path = tmp_path / "synthetic_sample.parquet"
    manifest_path = tmp_path / "synthetic_sample.manifest.json"

    with PopIntelStore(tmp_path / "src.duckdb") as src_store:
        seed_synthetic_store(src_store, include_nulls=True)
        expected_demo = src_store.query_df(
            "SELECT * FROM country_demographics ORDER BY iso3, year, indicator_id"
        )
        expected_cohorts = src_store.query_df(
            "SELECT * FROM country_age_sex_cohorts ORDER BY iso3, year, age_year, sex"
        )
        manifest = build_sample_bundle(
            src_store,
            output_parquet=parquet_path,
            manifest_path=manifest_path,
            countries_iso3=("PAK", "JPN", "NAM"),
        )

    assert manifest.countries_iso3 == ("JPN", "NAM", "PAK")
    assert manifest.row_counts["countries"] == 3
    assert manifest.row_counts["country_demographics"] == len(expected_demo)
    assert manifest.row_counts["country_age_sex_cohorts"] == len(expected_cohorts)
    assert manifest.parquet_sha256 == sha256_file(parquet_path)

    with PopIntelStore(tmp_path / "dst.duckdb") as dst_store:
        result = load_sample_bundle(
            dst_store,
            parquet_path=parquet_path,
            manifest_path=manifest_path,
        )
        assert result.row_counts["countries"] == 3
        assert result.row_counts["country_demographics"] == len(expected_demo)
        assert result.row_counts["country_age_sex_cohorts"] == len(expected_cohorts)
        assert dst_store.get_schema_meta()["ingest_mode"] == "sample"
        assert dst_store.get_schema_meta()["sample_bundle_sha256"] == manifest.parquet_sha256

        # Namibia ISO2='NA' preserved through manifest JSON round-trip.
        nam_iso2 = dst_store.execute("SELECT iso2 FROM countries WHERE iso3 = 'NAM'").fetchone()
        assert nam_iso2 == ("NA",)

        # Exact NULL, NaN, dtype, and timestamp preservation (zero silent coercion/zero-imputation).
        reloaded_demo = dst_store.query_df(
            "SELECT * FROM country_demographics ORDER BY iso3, year, indicator_id"
        )
        reloaded_cohorts = dst_store.query_df(
            "SELECT * FROM country_age_sex_cohorts ORDER BY iso3, year, age_year, sex"
        )
        pd.testing.assert_frame_equal(reloaded_demo, expected_demo, check_dtype=True)
        pd.testing.assert_frame_equal(reloaded_cohorts, expected_cohorts, check_dtype=True)

        # Spot-check injected NULLs explicitly remained NULL (never 0.0) and timestamp exact.
        nam_tfr = dst_store.execute(
            "SELECT value, ingested_at_utc FROM country_demographics "
            "WHERE iso3 = 'NAM' AND year = 2022 AND indicator_id = 'tfr'"
        ).fetchone()
        assert nam_tfr == (None, SYNTHETIC_TIMESTAMP)

        nam_mig_100 = dst_store.execute(
            "SELECT net_migrants FROM country_age_sex_cohorts "
            "WHERE iso3 = 'NAM' AND year = 2022 AND age_year = 100 AND sex = 'M'"
        ).fetchone()
        assert nam_mig_100 == (None,)

        # Idempotent second load succeeds with identical row counts.
        second = load_sample_bundle(
            dst_store,
            parquet_path=parquet_path,
            manifest_path=manifest_path,
        )
        assert second.row_counts == result.row_counts


def test_sample_loader_rejects_missing_and_tampered_files(tmp_path: Path) -> None:
    with PopIntelStore(tmp_path / "empty.duckdb") as store:
        with pytest.raises(NotReadyError) as exc:
            load_sample_bundle(
                store,
                parquet_path=tmp_path / "missing.parquet",
                manifest_path=tmp_path / "missing.json",
            )
        assert exc.value.error_code == "not_ready"

    parquet_path = tmp_path / "sample.parquet"
    manifest_path = tmp_path / "sample.manifest.json"
    with PopIntelStore(tmp_path / "src.duckdb") as src:
        seed_synthetic_store(src)
        build_sample_bundle(
            src,
            output_parquet=parquet_path,
            manifest_path=manifest_path,
            countries_iso3=("PAK", "JPN", "NAM"),
        )

    # Corrupt one byte in the parquet file; loader MUST fail before reading rows.
    raw = bytearray(parquet_path.read_bytes())
    raw[-1] ^= 0xFF
    parquet_path.write_bytes(bytes(raw))

    with (
        PopIntelStore(tmp_path / "tampered.duckdb") as dst,
        pytest.raises(ValueError, match="SHA-256 mismatch"),
    ):
        load_sample_bundle(dst, parquet_path=parquet_path, manifest_path=manifest_path)


def test_build_sample_rejects_missing_countries(tmp_path: Path) -> None:
    with PopIntelStore(tmp_path / "src.duckdb") as src:
        seed_synthetic_store(src)
        with pytest.raises(InsufficientDataError, match="missing configured country"):
            build_sample_bundle(
                src,
                output_parquet=tmp_path / "out.parquet",
                manifest_path=tmp_path / "out.json",
                countries_iso3=("PAK", "ZZZ"),
            )


def test_committed_v1_sample_bundle_size_checksum_and_fast_offline_load(tmp_path: Path) -> None:
    cfg = load_sources_config().sample_bundle
    parquet_path = ROOT / cfg.path
    manifest_path = ROOT / cfg.manifest_path

    assert parquet_path.is_file(), f"Missing committed sample parquet: {parquet_path}"
    assert manifest_path.is_file(), f"Missing committed sample manifest: {manifest_path}"

    size_bytes = parquet_path.stat().st_size
    assert size_bytes <= cfg.max_size_mb * BYTES_PER_MIB

    manifest = SampleBundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert manifest.parquet_sha256 == sha256_file(parquet_path)
    assert set(manifest.countries_iso3) == set(cfg.countries_iso3)
    assert len(manifest.countries_iso3) == 15

    with PopIntelStore(tmp_path / "offline_sample.duckdb") as store:
        loaded = load_sample_bundle(store)
        assert loaded.wall_seconds < 60.0
        assert loaded.row_counts["data_sources"] == 2
        assert loaded.row_counts["countries"] == 15
        src_cfg = load_sources_config()
        expected_indicators = len(src_cfg.un_indicator_map) + len(src_cfg.world_bank_wdi.indicators)
        assert loaded.row_counts["indicators"] == expected_indicators
        assert loaded.row_counts["indicator_lineage"] == 2
        un_demo_count = int(
            store.execute(
                "SELECT COUNT(*) FROM country_demographics WHERE source_id = 'un_wpp_2024'"
            ).fetchone()[0]  # type: ignore[index]
        )
        wb_demo_count = int(
            store.execute(
                "SELECT COUNT(*) FROM country_demographics WHERE source_id = 'world_bank_wdi'"
            ).fetchone()[0]  # type: ignore[index]
        )
        assert un_demo_count == 15 * 151 * len(src_cfg.un_indicator_map)
        assert wb_demo_count > 0
        assert loaded.row_counts["country_demographics"] == un_demo_count + wb_demo_count
        assert loaded.row_counts["country_age_sex_cohorts"] == 15 * 151 * 101 * 2

        # Pakistan 2023 pyramid reconciles exactly to population_jan1 offline.
        pak_ind = store.execute(
            "SELECT value FROM country_demographics "
            "WHERE iso3 = 'PAK' AND year = 2023 AND indicator_id = 'population_jan1'"
        ).fetchone()
        pak_pyr = store.execute(
            "SELECT SUM(population) FROM country_age_sex_cohorts WHERE iso3 = 'PAK' AND year = 2023"
        ).fetchone()
        assert pak_ind is not None and pak_pyr is not None
        assert float(pak_pyr[0]) == pytest.approx(float(pak_ind[0]), abs=1.0)
