"""Curated 15-country offline sample bundle builder and loader (T1.6 / DATA-03 / ADR-016).

Extracts the 15 configured countries from a full PopIntel DuckDB store into a single
ZSTD-compressed Parquet file (<= 15 MB) plus a SHA-256-verified JSON manifest carrying
dimension metadata (data_sources, countries, indicators, indicator_lineage).
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from popintel.config import SourcesConfig, load_sources_config, resolve_repo_root
from popintel.data.base import sha256_file
from popintel.data.contracts import (
    validate_countries,
    validate_country_age_sex_cohorts,
    validate_country_demographics,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import InsufficientDataError, NotReadyError

ROOT_DIR = resolve_repo_root()
BYTES_PER_MIB = 1_048_576


class DataSourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    publisher: str
    dataset_name: str
    release_version: str
    retrieved_at_utc: str
    source_url: str
    license: str
    file_sha256: str | None = None
    notes: str | None = None


class CountryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    iso2: str | None = None
    un_m49_code: int | None = None
    country_name: str
    region: str
    subregion: str | None = None
    income_group: str | None = None
    is_sovereign_entity: bool = True
    valid_from_year: int | None = 1950
    valid_to_year: int | None = None


class IndicatorRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    indicator_id: str
    source_id: str
    source_code: str
    indicator_name: str
    domain: str
    unit: str
    frequency: str = "annual"
    definition: str | None = None
    is_derived: bool = False
    formula: str | None = None


class IndicatorLineageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    indicator_id: str
    upstream_source_id: str
    relationship_type: str
    notes: str | None = None


class SampleBundleManifest(BaseModel):
    """Manifest accompanying data/sample/popintel_sample_v1.parquet (ADR-016)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_version: str = "v1"
    dataset_version: str
    schema_version: str
    built_at_utc: str
    parquet_filename: str
    parquet_sha256: str
    size_bytes: int = Field(gt=0)
    max_size_mb: int = Field(gt=0)
    countries_iso3: tuple[str, ...]
    row_counts: dict[str, int]
    source_releases: dict[str, str]
    data_sources: tuple[DataSourceRecord, ...]
    countries: tuple[CountryRecord, ...]
    indicators: tuple[IndicatorRecord, ...]
    indicator_lineage: tuple[IndicatorLineageRecord, ...] = ()


class SampleLoadResult(BaseModel):
    """Measured offline load outcome for load_sample_bundle()."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wall_seconds: float = Field(ge=0.0)
    parquet_sha256: str
    size_bytes: int = Field(gt=0)
    row_counts: dict[str, int]


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _parse_iso_timestamp(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def build_sample_bundle(
    store: PopIntelStore,
    *,
    output_parquet: Path | None = None,
    manifest_path: Path | None = None,
    countries_iso3: Sequence[str] | None = None,
    max_size_mb: int | None = None,
    sources_cfg: SourcesConfig | None = None,
) -> SampleBundleManifest:
    """Extract the configured sample countries from a full store into ZSTD Parquet + manifest."""
    cfg = sources_cfg or load_sources_config()
    bundle_cfg = cfg.sample_bundle

    target_parquet = output_parquet or (ROOT_DIR / bundle_cfg.path)
    target_manifest = manifest_path or (ROOT_DIR / bundle_cfg.manifest_path)
    iso_codes = tuple(countries_iso3) if countries_iso3 is not None else bundle_cfg.countries_iso3
    cap_mb = bundle_cfg.max_size_mb if max_size_mb is None else max_size_mb

    if not iso_codes:
        raise ValueError("countries_iso3 must be non-empty")

    placeholders = ", ".join("?" for _ in iso_codes)
    country_rows = store.execute(
        f"""
        SELECT
            iso3, iso2, un_m49_code, country_name, region, subregion,
            income_group, is_sovereign_entity, valid_from_year, valid_to_year
        FROM countries
        WHERE iso3 IN ({placeholders})
        ORDER BY iso3
        """,
        list(iso_codes),
    ).fetchall()

    found_iso3 = {str(r[0]) for r in country_rows}
    missing_iso3 = sorted(set(iso_codes) - found_iso3)
    if missing_iso3:
        raise InsufficientDataError(
            f"Cannot build sample bundle; store is missing configured country(ies): {missing_iso3}"
        )

    countries = tuple(
        CountryRecord(
            iso3=str(r[0]),
            iso2=None if r[1] is None else str(r[1]),
            un_m49_code=None if r[2] is None else int(r[2]),
            country_name=str(r[3]),
            region=str(r[4]),
            subregion=None if r[5] is None else str(r[5]),
            income_group=None if r[6] is None else str(r[6]),
            is_sovereign_entity=bool(r[7]),
            valid_from_year=None if r[8] is None else int(r[8]),
            valid_to_year=None if r[9] is None else int(r[9]),
        )
        for r in country_rows
    )

    demo_count_row = store.execute(
        f"SELECT COUNT(*) FROM country_demographics WHERE iso3 IN ({placeholders})",
        list(iso_codes),
    ).fetchone()
    cohort_count_row = store.execute(
        f"SELECT COUNT(*) FROM country_age_sex_cohorts WHERE iso3 IN ({placeholders})",
        list(iso_codes),
    ).fetchone()
    demo_count = int(demo_count_row[0]) if demo_count_row is not None else 0
    cohort_count = int(cohort_count_row[0]) if cohort_count_row is not None else 0
    if demo_count == 0 or cohort_count == 0:
        raise InsufficientDataError(
            f"Sample countries have insufficient fact rows (demographics={demo_count}, "
            f"cohorts={cohort_count}); run a full ingest first."
        )

    ind_rows = store.execute(
        f"""
        SELECT DISTINCT
            i.indicator_id, i.source_id, i.source_code, i.indicator_name,
            i.domain, i.unit, i.frequency, i.definition, i.is_derived, i.formula
        FROM indicators i
        WHERE i.indicator_id IN (
            SELECT DISTINCT indicator_id
            FROM country_demographics
            WHERE iso3 IN ({placeholders})
        )
        ORDER BY i.indicator_id
        """,
        list(iso_codes),
    ).fetchall()
    indicators = tuple(
        IndicatorRecord(
            indicator_id=str(r[0]),
            source_id=str(r[1]),
            source_code=str(r[2]),
            indicator_name=str(r[3]),
            domain=str(r[4]),
            unit=str(r[5]),
            frequency=str(r[6]),
            definition=None if r[7] is None else str(r[7]),
            is_derived=bool(r[8]),
            formula=None if r[9] is None else str(r[9]),
        )
        for r in ind_rows
    )

    lineage_rows = store.execute(
        f"""
        SELECT l.indicator_id, l.upstream_source_id, l.relationship_type, l.notes
        FROM indicator_lineage l
        WHERE l.indicator_id IN (
            SELECT DISTINCT indicator_id
            FROM country_demographics
            WHERE iso3 IN ({placeholders})
        )
        ORDER BY l.indicator_id, l.upstream_source_id
        """,
        list(iso_codes),
    ).fetchall()
    lineage = tuple(
        IndicatorLineageRecord(
            indicator_id=str(r[0]),
            upstream_source_id=str(r[1]),
            relationship_type=str(r[2]),
            notes=None if r[3] is None else str(r[3]),
        )
        for r in lineage_rows
    )

    source_ids = sorted(
        {ind.source_id for ind in indicators}
        | {lin.upstream_source_id for lin in lineage}
        | {
            str(r[0])
            for r in store.execute(
                f"SELECT DISTINCT source_id FROM country_age_sex_cohorts "
                f"WHERE iso3 IN ({placeholders})",
                list(iso_codes),
            ).fetchall()
        }
    )
    src_placeholders = ", ".join("?" for _ in source_ids)
    src_rows = store.execute(
        f"""
        SELECT
            source_id, publisher, dataset_name, release_version,
            retrieved_at_utc, source_url, license, file_sha256, notes
        FROM data_sources
        WHERE source_id IN ({src_placeholders})
        ORDER BY source_id
        """,
        source_ids,
    ).fetchall()
    data_sources = tuple(
        DataSourceRecord(
            source_id=str(r[0]),
            publisher=str(r[1]),
            dataset_name=str(r[2]),
            release_version=str(r[3]),
            retrieved_at_utc=r[4].isoformat() if hasattr(r[4], "isoformat") else str(r[4]),
            source_url=str(r[5]),
            license=str(r[6]),
            file_sha256=None if r[7] is None else str(r[7]),
            notes=None if r[8] is None else str(r[8]),
        )
        for r in src_rows
    )

    # Export both fact tables into one ZSTD-compressed Parquet file preserving exact dtypes/NULLs.
    target_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = target_parquet.with_suffix(".parquet.tmp")
    iso_in_sql = ", ".join(_sql_quote(c) for c in iso_codes)
    posix_tmp = _sql_quote(tmp_parquet.resolve().as_posix())

    try:
        store.execute(
            f"""
            COPY (
                SELECT
                    'demographics' AS record_type,
                    iso3,
                    CAST(year AS BIGINT) AS year,
                    indicator_id,
                    CAST(value AS DOUBLE) AS value,
                    CAST(NULL AS BIGINT) AS age_year,
                    CAST(NULL AS VARCHAR) AS sex,
                    CAST(NULL AS DOUBLE) AS population,
                    CAST(NULL AS DOUBLE) AS asfr_per_1000,
                    CAST(NULL AS DOUBLE) AS survival_ratio,
                    CAST(NULL AS DOUBLE) AS net_migrants,
                    observation_type,
                    variant,
                    source_id,
                    CAST(ingested_at_utc AS TIMESTAMP) AS ingested_at_utc
                FROM country_demographics
                WHERE iso3 IN ({iso_in_sql})

                UNION ALL

                SELECT
                    'cohorts' AS record_type,
                    iso3,
                    CAST(year AS BIGINT) AS year,
                    CAST(NULL AS VARCHAR) AS indicator_id,
                    CAST(NULL AS DOUBLE) AS value,
                    CAST(age_year AS BIGINT) AS age_year,
                    sex,
                    CAST(population AS DOUBLE) AS population,
                    CAST(asfr_per_1000 AS DOUBLE) AS asfr_per_1000,
                    CAST(survival_ratio AS DOUBLE) AS survival_ratio,
                    CAST(net_migrants AS DOUBLE) AS net_migrants,
                    observation_type,
                    variant,
                    source_id,
                    CAST(NULL AS TIMESTAMP) AS ingested_at_utc
                FROM country_age_sex_cohorts
                WHERE iso3 IN ({iso_in_sql})

                ORDER BY record_type, iso3, year, indicator_id, age_year, sex
            ) TO {posix_tmp} (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 9)
            """
        )
        size_bytes = tmp_parquet.stat().st_size
        cap_bytes = cap_mb * BYTES_PER_MIB
        if size_bytes > cap_bytes:
            raise ValueError(
                f"Sample bundle size ({size_bytes / BYTES_PER_MIB:.2f} MiB) exceeds "
                f"hard cap of {cap_mb} MiB"
            )
        os.replace(tmp_parquet, target_parquet)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_parquet.unlink(missing_ok=True)
        raise

    parquet_sha256 = sha256_file(target_parquet)
    schema_meta = store.get_schema_meta()
    manifest = SampleBundleManifest(
        dataset_version=schema_meta.get("dataset_version", cfg.dataset_version),
        schema_version=schema_meta.get("schema_version", cfg.schema_version),
        built_at_utc=datetime.now(UTC).isoformat(),
        parquet_filename=target_parquet.name,
        parquet_sha256=parquet_sha256,
        size_bytes=size_bytes,
        max_size_mb=cap_mb,
        countries_iso3=tuple(c.iso3 for c in countries),
        row_counts={
            "data_sources": len(data_sources),
            "countries": len(countries),
            "indicators": len(indicators),
            "indicator_lineage": len(lineage),
            "country_demographics": demo_count,
            "country_age_sex_cohorts": cohort_count,
        },
        source_releases={s.source_id: s.release_version for s in data_sources},
        data_sources=data_sources,
        countries=countries,
        indicators=indicators,
        indicator_lineage=lineage,
    )

    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = target_manifest.with_suffix(".json.tmp")
    tmp_manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, target_manifest)
    return manifest


def load_sample_bundle(
    store: PopIntelStore,
    *,
    parquet_path: Path | None = None,
    manifest_path: Path | None = None,
    validate_contracts: bool = True,
    sources_cfg: SourcesConfig | None = None,
    cohort_validation_batch_size: int = 5,
) -> SampleLoadResult:
    """Verify SHA-256 checksum and load the offline sample bundle into DuckDB idempotently."""
    start_time = time.perf_counter()
    cfg = sources_cfg or load_sources_config()
    bundle_cfg = cfg.sample_bundle

    src_parquet = parquet_path or (ROOT_DIR / bundle_cfg.path)
    src_manifest = manifest_path or (ROOT_DIR / bundle_cfg.manifest_path)

    if not src_parquet.is_file() or not src_manifest.is_file():
        raise NotReadyError(
            "Sample bundle files are missing. Build them first with `popintel build-sample`.",
            details={
                "parquet_path": str(src_parquet),
                "manifest_path": str(src_manifest),
            },
        )

    manifest = SampleBundleManifest.model_validate_json(src_manifest.read_text(encoding="utf-8"))
    size_bytes = src_parquet.stat().st_size
    if size_bytes > manifest.max_size_mb * BYTES_PER_MIB:
        raise ValueError(
            f"Sample bundle ({size_bytes / BYTES_PER_MIB:.2f} MiB) exceeds "
            f"{manifest.max_size_mb} MiB cap"
        )

    actual_sha256 = sha256_file(src_parquet)
    if actual_sha256 != manifest.parquet_sha256:
        raise ValueError(
            f"Sample bundle SHA-256 mismatch for {src_parquet.name}: "
            f"expected {manifest.parquet_sha256}, got {actual_sha256}"
        )

    store.bootstrap_schema(
        schema_version=manifest.schema_version,
        dataset_version=manifest.dataset_version,
        ingest_mode="sample",
    )

    posix_parquet = _sql_quote(src_parquet.resolve().as_posix())
    store.execute("BEGIN TRANSACTION")
    try:
        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_sample_demo AS
            SELECT
                iso3,
                CAST(year AS BIGINT) AS year,
                indicator_id,
                CAST(value AS DOUBLE) AS value,
                observation_type,
                variant,
                source_id,
                CAST(ingested_at_utc AS TIMESTAMP) AS ingested_at_utc
            FROM read_parquet({posix_parquet})
            WHERE record_type = 'demographics'
            """
        )
        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_sample_cohorts AS
            SELECT
                iso3,
                CAST(year AS BIGINT) AS year,
                CAST(age_year AS BIGINT) AS age_year,
                sex,
                CAST(population AS DOUBLE) AS population,
                CAST(asfr_per_1000 AS DOUBLE) AS asfr_per_1000,
                CAST(survival_ratio AS DOUBLE) AS survival_ratio,
                CAST(net_migrants AS DOUBLE) AS net_migrants,
                observation_type,
                variant,
                source_id
            FROM read_parquet({posix_parquet})
            WHERE record_type = 'cohorts'
            """
        )

        if validate_contracts:
            countries_df = pd.DataFrame([c.model_dump() for c in manifest.countries])
            validate_countries(countries_df)

            demo_df = store.query_df("SELECT * FROM _stg_sample_demo")
            validate_country_demographics(demo_df)

            iso_list = list(manifest.countries_iso3)
            step = max(1, cohort_validation_batch_size)
            for idx in range(0, len(iso_list), step):
                batch = iso_list[idx : idx + step]
                ph = ", ".join("?" for _ in batch)
                cohort_batch = store.query_df(
                    f"SELECT * FROM _stg_sample_cohorts WHERE iso3 IN ({ph})",
                    batch,
                )
                validate_country_age_sex_cohorts(cohort_batch)

        # Clear prior fact rows for sources in this sample bundle first (DuckDB FK-safe).
        for src in manifest.data_sources:
            store.execute(
                "DELETE FROM country_age_sex_cohorts WHERE source_id = ?",
                [src.source_id],
            )
            store.execute(
                "DELETE FROM country_demographics WHERE source_id = ?",
                [src.source_id],
            )

        for src in manifest.data_sources:
            store.register_data_source(
                source_id=src.source_id,
                publisher=src.publisher,
                dataset_name=src.dataset_name,
                release_version=src.release_version,
                source_url=src.source_url,
                license_name=src.license,
                file_sha256=src.file_sha256,
                notes=src.notes,
                retrieved_at_utc=_parse_iso_timestamp(src.retrieved_at_utc),
            )

        for c in manifest.countries:
            store.execute(
                """
                INSERT INTO countries (
                    iso3, iso2, un_m49_code, country_name, region, subregion,
                    income_group, is_sovereign_entity, valid_from_year, valid_to_year
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (iso3) DO NOTHING
                """,
                [
                    c.iso3,
                    c.iso2,
                    c.un_m49_code,
                    c.country_name,
                    c.region,
                    c.subregion,
                    c.income_group,
                    c.is_sovereign_entity,
                    c.valid_from_year,
                    c.valid_to_year,
                ],
            )

        for ind in manifest.indicators:
            store.execute(
                """
                INSERT INTO indicators (
                    indicator_id, source_id, source_code, indicator_name,
                    domain, unit, frequency, definition, is_derived, formula
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (indicator_id) DO NOTHING
                """,
                [
                    ind.indicator_id,
                    ind.source_id,
                    ind.source_code,
                    ind.indicator_name,
                    ind.domain,
                    ind.unit,
                    ind.frequency,
                    ind.definition,
                    ind.is_derived,
                    ind.formula,
                ],
            )

        for lin in manifest.indicator_lineage:
            store.execute(
                """
                INSERT INTO indicator_lineage (
                    indicator_id, upstream_source_id, relationship_type, notes
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT (indicator_id, upstream_source_id) DO NOTHING
                """,
                [
                    lin.indicator_id,
                    lin.upstream_source_id,
                    lin.relationship_type,
                    lin.notes,
                ],
            )

        store.execute(
            """
            INSERT INTO country_demographics (
                iso3, year, indicator_id, value, observation_type,
                variant, source_id, ingested_at_utc
            )
            SELECT
                iso3, year, indicator_id, value, observation_type,
                variant, source_id, ingested_at_utc
            FROM _stg_sample_demo
            """
        )
        store.execute(
            """
            INSERT INTO country_age_sex_cohorts (
                iso3, year, age_year, sex, population, asfr_per_1000,
                survival_ratio, net_migrants, observation_type, variant, source_id
            )
            SELECT
                iso3, year, age_year, sex, population, asfr_per_1000,
                survival_ratio, net_migrants, observation_type, variant, source_id
            FROM _stg_sample_cohorts
            """
        )

        store.set_schema_meta("ingest_mode", "sample")
        store.set_schema_meta("sample_bundle_sha256", actual_sha256)

        row_counts: dict[str, int] = {}
        for table in (
            "data_sources",
            "countries",
            "indicators",
            "indicator_lineage",
            "country_demographics",
            "country_age_sex_cohorts",
        ):
            row = store.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            row_counts[table] = int(row[0]) if row is not None else 0

        store.execute("DROP TABLE IF EXISTS _stg_sample_cohorts")
        store.execute("DROP TABLE IF EXISTS _stg_sample_demo")
        store.execute("COMMIT")
    except Exception:
        with contextlib.suppress(Exception):
            store.execute("DROP TABLE IF EXISTS _stg_sample_cohorts")
            store.execute("DROP TABLE IF EXISTS _stg_sample_demo")
        store.execute("ROLLBACK")
        raise

    wall_seconds = round(time.perf_counter() - start_time, 3)
    return SampleLoadResult(
        wall_seconds=wall_seconds,
        parquet_sha256=actual_sha256,
        size_bytes=size_bytes,
        row_counts=row_counts,
    )
