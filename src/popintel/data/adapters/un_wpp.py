"""DuckDB-native UN WPP 2024 ingestion adapter (DATA-01, DATA-05, DATA-08, NFR-08).

Reads compressed ``*.csv.gz`` files directly inside DuckDB with explicit ``names=[...]``
to eliminate the case-insensitive ``lx`` / ``Lx`` life-table collision, pushes down
``LocTypeName = 'Country/Area'`` and ``Variant = 'Medium'``, converts UN thousands to
persons, enforces Jan-1 stocks and <=2023/'estimated' vs >=2024/'projected' tagging,
overlays the Jan 2026 Togo interim update on count tables only, verifies life-table
identities, validates Pandera contracts in bounded batches, and records SHA-256
manifests plus measured wall time and peak RAM.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from popintel.config import (
    ModelingConfig,
    SourcesConfig,
    load_modeling_config,
    load_sources_config,
)
from popintel.data.base import (
    IngestManifest,
    IngestMetrics,
    get_peak_rss_mb,
    hash_raw_files,
    write_manifest,
)
from popintel.data.contracts import (
    validate_countries,
    validate_country_age_sex_cohorts,
    validate_country_demographics,
)
from popintel.db.store import PopIntelStore

# UN M49 code 918 (Northern America subregion) is referenced by ParentID for USA/CAN/BMU/GRL/SPM
# even though WPP 2024 omits a separate 918 location row (905 is the geographic region).
_FALLBACK_PARENT_REGIONS: dict[str, tuple[str, str]] = {
    "918": ("Northern America", "Northern America"),
}

_REQUIRED_DEMO_BASE_COLS: frozenset[str] = frozenset(
    {"LocID", "ISO3_code", "ISO2_code", "LocTypeName", "ParentID", "Location", "Variant", "Time"}
)
_REQUIRED_POP_COLS: frozenset[str] = frozenset(
    {"ISO3_code", "LocTypeName", "Variant", "Time", "AgeGrpStart", "PopMale", "PopFemale"}
)
_REQUIRED_ASFR_COLS: frozenset[str] = frozenset(
    {"ISO3_code", "LocTypeName", "Variant", "Time", "AgeGrpStart", "ASFR"}
)
_REQUIRED_LIFE_TABLE_COLS: frozenset[str] = frozenset(
    {
        "ISO3_code",
        "LocTypeName",
        "Variant",
        "Time",
        "Sex",
        "AgeGrpStart",
        "lx",
        "Lx",
        "Sx",
        "Tx",
        "ex",
    }
)

# UN publishes Lx/Tx to 3 decimal places (0.001) with radix 100,000 (1e-8 relative to radix)
# and ex to 4 decimal places (0.0001; max rounding half-ULP = 5e-5 years).
_TX_RADIX_REL_TOL = 1e-6
_EX0_REL_TOL = 1e-6
_EX0_ROUNDING_FLOOR = 5.5e-5


def read_csv_header(path: Path) -> list[str]:
    """Read only the first CSV header row (UTF-8 BOM stripped) without loading the file."""
    if not path.is_file():
        raise FileNotFoundError(f"UN WPP file not found: {path}")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), None)
    else:
        with path.open("rt", encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), None)
    if not header:
        raise ValueError(f"Empty CSV header in {path}")
    return header


def assert_required_columns(header: Sequence[str], required: frozenset[str], *, path: Path) -> None:
    """Fail fast if any required UN column is absent from the published CSV header."""
    present = set(header)
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"Header assertion failed for {path.name}: missing columns {missing}")


def build_explicit_duckdb_names(header: Sequence[str], *, is_life_table: bool = False) -> list[str]:
    """Build explicit DuckDB ``names=[...]`` list preventing case-insensitive column collisions."""
    names: list[str] = []
    seen_lower: set[str] = set()
    for col in header:
        mapped = col
        if is_life_table:
            if col == "lx":
                mapped = "lx_survivors"
            elif col == "Lx":
                mapped = "Lx_person_years"
        low = mapped.lower()
        if low in seen_lower:
            raise ValueError(
                f"Case-insensitive column collision detected in CSV header: {col!r} -> {mapped!r}"
            )
        seen_lower.add(low)
        names.append(mapped)
    return names


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _read_csv_sql(path: Path, explicit_names: Sequence[str]) -> str:
    """Build a DuckDB ``read_csv(...)`` expression with safe quoting and no NA coercion."""
    names_sql = "[" + ", ".join(_sql_quote(name) for name in explicit_names) + "]"
    posix_path = _sql_quote(path.resolve().as_posix())
    return (
        f"read_csv({posix_path}, "
        "header=true, delim=',', quote='\"', escape='\"', "
        f"all_varchar=true, nullstr='', names={names_sql})"
    )


def build_migration_age_sex_weights(modeling_cfg: ModelingConfig) -> list[tuple[int, str, float]]:
    """Compute normalized age-sex weights (ages 0..100 x M/F) from configs/modeling.yaml."""
    schedule = modeling_cfg.cohort_simulator.migration_age_schedule
    age_weights: dict[int, float] = {}
    for band_label, share in schedule.band_shares.items():
        lo_str, hi_str = band_label.split("-", maxsplit=1)
        lo, hi = int(lo_str), int(hi_str)
        shape = schedule.band_shape[band_label]
        ages = list(range(lo, hi + 1))
        if shape == "uniform":
            raw = [1.0 for _ in ages]
        elif shape.startswith("triangular_peak_"):
            peak = int(shape.removeprefix("triangular_peak_"))
            half_width = max(peak - lo, hi - peak) + 1
            raw = [max(0.0, float(half_width - abs(age - peak))) for age in ages]
        else:
            raise ValueError(f"Unsupported migration band_shape: {shape!r}")
        raw_sum = sum(raw)
        if raw_sum <= 0.0:
            raise ValueError(f"Non-positive weights for migration band {band_label!r}")
        for age, w in zip(ages, raw, strict=True):
            age_weights[age] = share * (w / raw_sum)

    age_max = modeling_cfg.cohort_simulator.age_max
    if set(age_weights) != set(range(age_max + 1)):
        raise ValueError(
            f"Migration age bands must cover ages 0..{age_max}, got {len(age_weights)} ages"
        )

    rows: list[tuple[int, str, float]] = []
    for sex, sex_share in schedule.sex_split.items():
        for age in range(age_max + 1):
            rows.append((age, sex, age_weights[age] * sex_share))

    total = sum(w for _, _, w in rows)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Migration age-sex weights must sum to 1.0, got {total}")
    return rows


def _resolve_update_path(raw_dir: Path, filename: str) -> Path | None:
    """Locate an extracted Togo update CSV under raw_dir/update/ or directly in raw_dir."""
    for candidate in (raw_dir / "update" / filename, raw_dir / filename):
        if candidate.is_file():
            return candidate
    return None


class UnWppAdapter:
    """UN World Population Prospects 2024 adapter implementing DataSourceAdapter."""

    def __init__(
        self,
        *,
        sources_cfg: SourcesConfig | None = None,
        modeling_cfg: ModelingConfig | None = None,
    ) -> None:
        self._sources_cfg = sources_cfg or load_sources_config()
        self._modeling_cfg = modeling_cfg or load_modeling_config()
        self.source_id: str = self._sources_cfg.un_wpp_2024.source_id

    def fetch_raw(self, raw_dir: Path) -> list[Path]:
        """Resolve all required UN WPP 2024 gzipped CSVs and optional Togo count-table updates."""
        files_cfg = self._sources_cfg.un_wpp_2024.files
        resolved: list[Path] = []
        missing: list[str] = []
        for spec in files_cfg.values():
            core_path = raw_dir / spec.filename
            if not core_path.is_file():
                missing.append(str(core_path))
            else:
                resolved.append(core_path)
            if spec.update_filename is not None:
                upd = _resolve_update_path(raw_dir, spec.update_filename)
                if upd is not None:
                    resolved.append(upd)
        if missing:
            raise FileNotFoundError(
                "Missing required UN WPP 2024 raw file(s): "
                + ", ".join(missing)
                + ". Run `python scripts/download_un_wpp.py` first."
            )
        return resolved

    def _inspect_and_assert_headers(self, raw_dir: Path) -> dict[str, tuple[Path, list[str]]]:
        """Validate CSV headers for every UN file and return (path, explicit_names) map."""
        files_cfg = self._sources_cfg.un_wpp_2024.files
        indicator_cols = frozenset(m.un_column for m in self._sources_cfg.un_indicator_map)
        demo_required = _REQUIRED_DEMO_BASE_COLS | indicator_cols

        specs: dict[str, tuple[Path, list[str]]] = {}

        demo_path = raw_dir / files_cfg["demographic_indicators"].filename
        demo_header = read_csv_header(demo_path)
        assert_required_columns(demo_header, demo_required, path=demo_path)
        specs["demographic_indicators"] = (demo_path, build_explicit_duckdb_names(demo_header))

        demo_upd_name = files_cfg["demographic_indicators"].update_filename
        if demo_upd_name is not None:
            demo_upd_path = _resolve_update_path(raw_dir, demo_upd_name)
            if demo_upd_path is not None:
                upd_header = read_csv_header(demo_upd_path)
                assert_required_columns(upd_header, demo_required, path=demo_upd_path)
                specs["demographic_indicators_update"] = (
                    demo_upd_path,
                    build_explicit_duckdb_names(upd_header),
                )

        for key in ("population_single_age_sex_hist", "population_single_age_sex_proj"):
            pop_path = raw_dir / files_cfg[key].filename
            pop_header = read_csv_header(pop_path)
            assert_required_columns(pop_header, _REQUIRED_POP_COLS, path=pop_path)
            specs[key] = (pop_path, build_explicit_duckdb_names(pop_header))

        pop_upd_name = files_cfg["population_single_age_sex_proj"].update_filename
        if pop_upd_name is not None:
            pop_upd_path = _resolve_update_path(raw_dir, pop_upd_name)
            if pop_upd_path is not None:
                upd_header = read_csv_header(pop_upd_path)
                assert_required_columns(upd_header, _REQUIRED_POP_COLS, path=pop_upd_path)
                specs["population_single_age_sex_update"] = (
                    pop_upd_path,
                    build_explicit_duckdb_names(upd_header),
                )

        asfr_path = raw_dir / files_cfg["fertility_asfr"].filename
        asfr_header = read_csv_header(asfr_path)
        assert_required_columns(asfr_header, _REQUIRED_ASFR_COLS, path=asfr_path)
        specs["fertility_asfr"] = (asfr_path, build_explicit_duckdb_names(asfr_header))

        for key in ("mortality_life_table_female", "mortality_life_table_male"):
            lt_path = raw_dir / files_cfg[key].filename
            lt_header = read_csv_header(lt_path)
            assert_required_columns(lt_header, _REQUIRED_LIFE_TABLE_COLS, path=lt_path)
            specs[key] = (lt_path, build_explicit_duckdb_names(lt_header, is_life_table=True))

        return specs

    def ingest_to_store(
        self,
        store: PopIntelStore,
        raw_dir: Path,
        *,
        manifests_dir: Path | None = None,
        iso3_filter: Sequence[str] | None = None,
        validate_contracts: bool = True,
        cohort_validation_batch_size: int = 25,
    ) -> IngestManifest:
        """Ingest UN WPP 2024 files into DuckDB atomically, idempotently, and in bounded RAM."""
        start_time = time.perf_counter()
        raw_paths = self.fetch_raw(raw_dir)
        file_checksums = hash_raw_files(raw_paths, base_dir=raw_dir)
        bundle_sha256 = hashlib.sha256(
            "".join(f"{f.filename}:{f.sha256}\n" for f in file_checksums).encode("utf-8")
        ).hexdigest()

        specs = self._inspect_and_assert_headers(raw_dir)
        un_cfg = self._sources_cfg.un_wpp_2024
        cutoff = un_cfg.historical_cutoff_year
        proj_end = un_cfg.projection_end_year
        loc_type = un_cfg.location_type_filter
        non_sovereign = tuple(self._sources_cfg.country_filters.non_sovereign_iso3)

        iso_clause = ""
        if iso3_filter is not None:
            cleaned = [code.strip().upper() for code in iso3_filter]
            if not cleaned:
                raise ValueError("iso3_filter must be None or a non-empty sequence of ISO3 codes")
            iso_list_sql = ", ".join(_sql_quote(c) for c in cleaned)
            iso_clause = f" AND ISO3_code IN ({iso_list_sql})"

        togo_demo_overlay = "demographic_indicators_update" in specs
        togo_pop_overlay = "population_single_age_sex_update" in specs
        overlay_notes = (
            f"Togo Jan 2026 interim update overlaid on count tables "
            f"(demo={togo_demo_overlay}, pop_single_age={togo_pop_overlay}); "
            f"rate tables (ASFR, life tables) not overlaid."
        )

        # Ensure schema tables exist before entering transaction.
        store.bootstrap_schema(
            schema_version=self._sources_cfg.schema_version,
            dataset_version=self._sources_cfg.dataset_version,
            ingest_mode="sample" if iso3_filter is not None else "full",
        )

        ingested_at = datetime.now(UTC).replace(tzinfo=None)
        ingested_at_iso = ingested_at.isoformat(sep=" ")

        store.execute("BEGIN TRANSACTION")
        try:
            self._stage_demo_and_countries(
                store=store,
                specs=specs,
                loc_type=loc_type,
                cutoff=cutoff,
                proj_end=proj_end,
                non_sovereign=non_sovereign,
                iso_clause=iso_clause,
                ingested_at_iso=ingested_at_iso,
            )
            lt_diagnostics = self._stage_and_verify_life_tables(
                store=store,
                specs=specs,
                loc_type=loc_type,
                cutoff=cutoff,
                iso_clause=iso_clause,
            )
            self._stage_cohorts(
                store=store,
                specs=specs,
                loc_type=loc_type,
                cutoff=cutoff,
                proj_end=proj_end,
                iso_clause=iso_clause,
            )

            if validate_contracts:
                self._validate_staged_tables(
                    store=store,
                    cohort_batch_size=cohort_validation_batch_size,
                )

            reconciliation = self._compute_reconciliation_diagnostics(store)
            row_counts = self._commit_staged_tables(
                store=store,
                bundle_sha256=bundle_sha256,
                overlay_notes=overlay_notes,
                ingested_at=ingested_at,
            )
            self._drop_temp_tables(store)
            store.execute("COMMIT")
        except Exception:
            with contextlib.suppress(Exception):
                self._drop_temp_tables(store)
            store.execute("ROLLBACK")
            raise

        wall_seconds = round(time.perf_counter() - start_time, 3)
        peak_ram_mb = round(get_peak_rss_mb(), 2)
        metrics = IngestMetrics(
            wall_seconds=wall_seconds,
            peak_ram_mb=peak_ram_mb,
            row_counts=row_counts,
            diagnostics={
                "life_table_identities": lt_diagnostics,
                "pyramid_reconciliation": reconciliation,
                "togo_overlay": {
                    "demographic_indicators": togo_demo_overlay,
                    "population_single_age_sex": togo_pop_overlay,
                    "rate_tables_overlaid": False,
                },
            },
        )
        manifest = IngestManifest(
            source_id=self.source_id,
            publisher=un_cfg.publisher,
            release_version=un_cfg.release_name,
            license=un_cfg.license,
            dataset_version=self._sources_cfg.dataset_version,
            schema_version=self._sources_cfg.schema_version,
            ingested_at_utc=datetime.now(UTC).isoformat(),
            files=file_checksums,
            metrics=metrics,
            notes=overlay_notes,
        )
        if manifests_dir is not None:
            write_manifest(manifest, manifests_dir)
        return manifest

    def _stage_demo_and_countries(
        self,
        *,
        store: PopIntelStore,
        specs: dict[str, tuple[Path, list[str]]],
        loc_type: str,
        cutoff: int,
        proj_end: int,
        non_sovereign: tuple[str, ...],
        iso_clause: str,
        ingested_at_iso: str,
    ) -> None:
        demo_path, demo_names = specs["demographic_indicators"]
        demo_csv = _read_csv_sql(demo_path, demo_names)
        loc_type_sql = _sql_quote(loc_type)

        # Build full location hierarchy lookup from the base demographic indicators file.
        fallback_rows = ", ".join(
            f"({_sql_quote(pid)}, {_sql_quote(reg)}, {_sql_quote(sub)})"
            for pid, (reg, sub) in _FALLBACK_PARENT_REGIONS.items()
        )
        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_locations AS
            SELECT DISTINCT
                LocID AS loc_id,
                LocTypeName AS loc_type_name,
                Location AS location_name,
                ParentID AS parent_id
            FROM {demo_csv}
            WHERE LocID IS NOT NULL
            """
        )

        # Stage demographic indicators with Togo count-table overlay when present.
        if "demographic_indicators_update" in specs:
            upd_path, upd_names = specs["demographic_indicators_update"]
            upd_csv = _read_csv_sql(upd_path, upd_names)
            demo_source_sql = f"""
                SELECT * FROM {demo_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {proj_end}
                  AND ISO3_code != 'TGO'
                  {iso_clause}
                UNION ALL
                SELECT * FROM {upd_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code = 'TGO'
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {proj_end}
                  {iso_clause}
            """
        else:
            demo_source_sql = f"""
                SELECT * FROM {demo_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {proj_end}
                  {iso_clause}
            """

        store.execute(f"CREATE OR REPLACE TEMP TABLE _stg_demo_raw AS {demo_source_sql}")

        non_sov_sql = ", ".join(_sql_quote(code) for code in non_sovereign)
        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_countries AS
            WITH raw_countries AS (
                SELECT DISTINCT
                    ISO3_code AS iso3,
                    ISO2_code AS iso2,
                    TRY_CAST(LocID AS INTEGER) AS un_m49_code,
                    Location AS country_name,
                    ParentID AS parent_id
                FROM _stg_demo_raw
            ),
            fallback(parent_id, fb_region, fb_subregion) AS (
                VALUES {fallback_rows}
            )
            SELECT
                c.iso3,
                c.iso2,
                c.un_m49_code,
                c.country_name,
                COALESCE(gp.location_name, p.location_name, fb.fb_region, 'Unknown') AS region,
                COALESCE(p.location_name, fb.fb_subregion) AS subregion,
                CAST(NULL AS VARCHAR) AS income_group,
                CASE
                    WHEN c.iso3 IN ({non_sov_sql}) THEN FALSE
                    ELSE TRUE
                END AS is_sovereign_entity,
                CAST(1950 AS INTEGER) AS valid_from_year,
                CAST(NULL AS INTEGER) AS valid_to_year
            FROM raw_countries c
            LEFT JOIN _stg_locations p ON c.parent_id = p.loc_id
            LEFT JOIN _stg_locations gp ON p.parent_id = gp.loc_id
            LEFT JOIN fallback fb ON c.parent_id = fb.parent_id
            ORDER BY c.iso3
            """
        )

        # Unpivot all configured UN indicators with scale conversion (thousands -> persons).
        unpivot_branches: list[str] = []
        for ind in self._sources_cfg.un_indicator_map:
            col_ident = f'"{ind.un_column}"'
            canon_sql = _sql_quote(ind.canonical_id)
            scale = float(ind.scale)
            unpivot_branches.append(
                f"""
                SELECT
                    ISO3_code AS iso3,
                    CAST(Time AS BIGINT) AS year,
                    {canon_sql} AS indicator_id,
                    TRY_CAST({col_ident} AS DOUBLE) * {scale!r} AS value,
                    CASE
                        WHEN CAST(Time AS INTEGER) <= {cutoff} THEN 'estimated'
                        ELSE 'projected'
                    END AS observation_type,
                    'medium' AS variant,
                    {_sql_quote(self.source_id)} AS source_id,
                    TIMESTAMP {_sql_quote(ingested_at_iso)} AS ingested_at_utc
                FROM _stg_demo_raw
                """
            )
        unpivot_sql = "\nUNION ALL\n".join(unpivot_branches)
        store.execute(f"CREATE OR REPLACE TEMP TABLE _stg_country_demographics AS {unpivot_sql}")

    def _stage_and_verify_life_tables(
        self,
        *,
        store: PopIntelStore,
        specs: dict[str, tuple[Path, list[str]]],
        loc_type: str,
        cutoff: int,
        iso_clause: str,
    ) -> dict[str, dict[str, float]]:
        loc_type_sql = _sql_quote(loc_type)
        fem_path, fem_names = specs["mortality_life_table_female"]
        male_path, male_names = specs["mortality_life_table_male"]
        fem_csv = _read_csv_sql(fem_path, fem_names)
        male_csv = _read_csv_sql(male_path, male_names)

        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_lt_raw AS
            SELECT
                ISO3_code AS iso3,
                CAST(Time AS INTEGER) AS year,
                'F' AS sex,
                CAST(AgeGrpStart AS INTEGER) AS age_year,
                CAST(lx_survivors AS DOUBLE) AS lx_surv,
                CAST(Lx_person_years AS DOUBLE) AS big_l,
                TRY_CAST(Sx AS DOUBLE) AS un_sx,
                CAST(Tx AS DOUBLE) AS big_t,
                CAST(ex AS DOUBLE) AS ex_val
            FROM {fem_csv}
            WHERE LocTypeName = {loc_type_sql}
              AND Variant = 'Medium'
              AND ISO3_code IS NOT NULL
              AND CAST(Time AS INTEGER) BETWEEN 1950 AND {cutoff}
              {iso_clause}
            UNION ALL
            SELECT
                ISO3_code AS iso3,
                CAST(Time AS INTEGER) AS year,
                'M' AS sex,
                CAST(AgeGrpStart AS INTEGER) AS age_year,
                CAST(lx_survivors AS DOUBLE) AS lx_surv,
                CAST(Lx_person_years AS DOUBLE) AS big_l,
                TRY_CAST(Sx AS DOUBLE) AS un_sx,
                CAST(Tx AS DOUBLE) AS big_t,
                CAST(ex AS DOUBLE) AS ex_val
            FROM {male_csv}
            WHERE LocTypeName = {loc_type_sql}
              AND Variant = 'Medium'
              AND ISO3_code IS NOT NULL
              AND CAST(Time AS INTEGER) BETWEEN 1950 AND {cutoff}
              {iso_clause}
            """
        )

        # Compute window columns once for both hard identity verification and ADR-023 stock ratios.
        store.execute(
            """
            CREATE OR REPLACE TEMP TABLE _stg_lt_windowed AS
            SELECT
                iso3,
                year,
                sex,
                age_year,
                lx_surv,
                big_l,
                un_sx,
                big_t,
                ex_val,
                MAX(CASE WHEN age_year = 0 THEN lx_surv END)
                    OVER (PARTITION BY iso3, year, sex) AS radix_l0,
                LEAD(big_l) OVER (PARTITION BY iso3, year, sex ORDER BY age_year) AS big_l_next,
                LEAD(big_t) OVER (PARTITION BY iso3, year, sex ORDER BY age_year) AS big_t_next,
                LEAD(un_sx) OVER (PARTITION BY iso3, year, sex ORDER BY age_year) AS un_sx_next
            FROM _stg_lt_raw
            """
        )

        # Hard life-table semantics verification per sex (proves lx vs Lx did NOT collide).
        rows = store.execute(
            f"""
            SELECT
                sex,
                MAX(ABS((big_t - big_t_next) - big_l))
                    FILTER (WHERE age_year < 100) AS max_abs_tx_err,
                MAX(ABS((big_t - big_t_next) - big_l) / NULLIF(radix_l0, 0))
                    FILTER (WHERE age_year < 100) AS max_rel_tx_over_radix,
                COUNT(*) FILTER (
                    WHERE age_year < 100
                      AND ABS((big_t - big_t_next) - big_l)
                          > GREATEST({_TX_RADIX_REL_TOL} * ABS(big_l),
                                     {_TX_RADIX_REL_TOL} * ABS(radix_l0))
                ) AS tx_violations,
                MAX(ABS(ex_val - big_t / NULLIF(lx_surv, 0)))
                    FILTER (WHERE age_year = 0) AS max_abs_ex0_err,
                MAX(ABS(ex_val - big_t / NULLIF(lx_surv, 0)) / NULLIF(ex_val, 0))
                    FILTER (WHERE age_year = 0) AS max_rel_ex0_err,
                COUNT(*) FILTER (
                    WHERE age_year = 0
                      AND ABS(ex_val - big_t / NULLIF(lx_surv, 0))
                          > GREATEST({_EX0_REL_TOL} * ABS(ex_val), {_EX0_ROUNDING_FLOOR})
                ) AS ex0_violations,
                MAX(ABS(COALESCE(big_l_next / NULLIF(big_l, 0), 0.0) - un_sx_next))
                    FILTER (WHERE age_year <= 98 AND un_sx_next IS NOT NULL AND big_l >= 10)
                    AS max_sx_soft_diff_ge10
            FROM _stg_lt_windowed
            GROUP BY sex
            ORDER BY sex
            """
        ).fetchall()

        diagnostics: dict[str, dict[str, float]] = {}
        for (
            sex,
            max_abs_tx,
            max_rel_tx_radix,
            tx_violations,
            max_abs_ex0,
            max_rel_ex0,
            ex0_violations,
            max_sx_diff,
        ) in rows:
            if int(tx_violations) > 0:
                raise ValueError(
                    f"Life-table identity Tx(x) - Tx(x+1) == Lx(x) failed for sex={sex}: "
                    f"{tx_violations} violation(s), max_abs={max_abs_tx}, "
                    f"max_rel_over_radix={max_rel_tx_radix}"
                )
            if int(ex0_violations) > 0:
                raise ValueError(
                    f"Life-table identity ex(0) == Tx(0) / lx(0) failed for sex={sex}: "
                    f"{ex0_violations} violation(s), max_abs={max_abs_ex0}, max_rel={max_rel_ex0}"
                )
            diagnostics[str(sex)] = {
                "max_abs_tx_err": float(max_abs_tx or 0.0),
                "max_rel_tx_over_radix": float(max_rel_tx_radix or 0.0),
                "max_abs_ex0_err": float(max_abs_ex0 or 0.0),
                "max_rel_ex0_err": float(max_rel_ex0 or 0.0),
                "max_sx_soft_diff_ge10": float(max_sx_diff or 0.0),
            }

        # ADR-023 stock-to-stock survival ratio:
        #   x <= 98: S(x) = Lx(x+1) / Lx(x)
        #   x in {99, 100}: combined 99+ open-age closure T(100) / T(99)
        store.execute(
            """
            CREATE OR REPLACE TEMP TABLE _stg_survival AS
            WITH with_closure AS (
                SELECT
                    iso3,
                    year,
                    sex,
                    age_year,
                    big_l,
                    big_l_next,
                    MAX(
                        CASE
                            WHEN age_year = 99
                            THEN COALESCE(big_t_next / NULLIF(big_t, 0), 0.0)
                        END
                    ) OVER (PARTITION BY iso3, year, sex) AS closure_99_100
                FROM _stg_lt_windowed
            )
            SELECT
                iso3,
                year,
                sex,
                age_year,
                LEAST(
                    1.0,
                    GREATEST(
                        0.0,
                        CASE
                            WHEN age_year <= 98 THEN COALESCE(big_l_next / NULLIF(big_l, 0), 0.0)
                            ELSE COALESCE(closure_99_100, 0.0)
                        END
                    )
                ) AS survival_ratio
            FROM with_closure
            """
        )
        return diagnostics

    def _stage_cohorts(
        self,
        *,
        store: PopIntelStore,
        specs: dict[str, tuple[Path, list[str]]],
        loc_type: str,
        cutoff: int,
        proj_end: int,
        iso_clause: str,
    ) -> None:
        loc_type_sql = _sql_quote(loc_type)
        hist_path, hist_names = specs["population_single_age_sex_hist"]
        proj_path, proj_names = specs["population_single_age_sex_proj"]
        asfr_path, asfr_names = specs["fertility_asfr"]

        hist_csv = _read_csv_sql(hist_path, hist_names)
        proj_csv = _read_csv_sql(proj_path, proj_names)
        asfr_csv = _read_csv_sql(asfr_path, asfr_names)

        # Register the 202-row config-driven migration age-sex schedule weights.
        mig_weights = build_migration_age_sex_weights(self._modeling_cfg)
        store.execute(
            "CREATE OR REPLACE TEMP TABLE _stg_mig_weights "
            "(age_year INTEGER, sex VARCHAR(1), weight DOUBLE)"
        )
        store.connection.executemany(
            "INSERT INTO _stg_mig_weights VALUES (?, ?, ?)",
            mig_weights,
        )

        # Combine hist (1950..2023) + proj (2024..2100; drop 2101) with Togo count overlay.
        if "population_single_age_sex_update" in specs:
            pop_upd_path, pop_upd_names = specs["population_single_age_sex_update"]
            pop_upd_csv = _read_csv_sql(pop_upd_path, pop_upd_names)
            pop_union_sql = f"""
                SELECT ISO3_code, Time, AgeGrpStart, PopMale, PopFemale
                FROM {hist_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND ISO3_code != 'TGO'
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {cutoff}
                  {iso_clause}
                UNION ALL
                SELECT ISO3_code, Time, AgeGrpStart, PopMale, PopFemale
                FROM {proj_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND ISO3_code != 'TGO'
                  AND CAST(Time AS INTEGER) BETWEEN {cutoff + 1} AND {proj_end}
                  {iso_clause}
                UNION ALL
                SELECT ISO3_code, Time, AgeGrpStart, PopMale, PopFemale
                FROM {pop_upd_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code = 'TGO'
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {proj_end}
                  {iso_clause}
            """
        else:
            pop_union_sql = f"""
                SELECT ISO3_code, Time, AgeGrpStart, PopMale, PopFemale
                FROM {hist_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND CAST(Time AS INTEGER) BETWEEN 1950 AND {cutoff}
                  {iso_clause}
                UNION ALL
                SELECT ISO3_code, Time, AgeGrpStart, PopMale, PopFemale
                FROM {proj_csv}
                WHERE LocTypeName = {loc_type_sql}
                  AND Variant = 'Medium'
                  AND ISO3_code IS NOT NULL
                  AND CAST(Time AS INTEGER) BETWEEN {cutoff + 1} AND {proj_end}
                  {iso_clause}
            """

        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_asfr AS
            SELECT
                ISO3_code AS iso3,
                CAST(Time AS INTEGER) AS year,
                CAST(AgeGrpStart AS INTEGER) AS age_year,
                TRY_CAST(ASFR AS DOUBLE) AS asfr_per_1000
            FROM {asfr_csv}
            WHERE LocTypeName = {loc_type_sql}
              AND Variant = 'Medium'
              AND ISO3_code IS NOT NULL
              AND CAST(Time AS INTEGER) BETWEEN 1950 AND {proj_end}
              AND CAST(AgeGrpStart AS INTEGER) BETWEEN 15 AND 49
              {iso_clause}
            """
        )

        store.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _stg_cohorts AS
            WITH pop_wide AS ({pop_union_sql}),
            pop_long AS (
                SELECT
                    ISO3_code AS iso3,
                    CAST(Time AS BIGINT) AS year,
                    CAST(AgeGrpStart AS BIGINT) AS age_year,
                    'M' AS sex,
                    CAST(PopMale AS DOUBLE) * 1000.0 AS population
                FROM pop_wide
                UNION ALL
                SELECT
                    ISO3_code AS iso3,
                    CAST(Time AS BIGINT) AS year,
                    CAST(AgeGrpStart AS BIGINT) AS age_year,
                    'F' AS sex,
                    CAST(PopFemale AS DOUBLE) * 1000.0 AS population
                FROM pop_wide
            ),
            net_mig AS (
                SELECT
                    ISO3_code AS iso3,
                    CAST(Time AS INTEGER) AS year,
                    TRY_CAST(NetMigrations AS DOUBLE) * 1000.0 AS total_net_migrants
                FROM _stg_demo_raw
            )
            SELECT
                p.iso3,
                p.year,
                p.age_year,
                p.sex,
                p.population,
                CASE
                    WHEN p.sex = 'F' AND p.age_year BETWEEN 15 AND 49 THEN a.asfr_per_1000
                    ELSE NULL
                END AS asfr_per_1000,
                s.survival_ratio,
                nm.total_net_migrants * mw.weight AS net_migrants,
                CASE
                    WHEN p.year <= {cutoff} THEN 'estimated'
                    ELSE 'projected'
                END AS observation_type,
                'medium' AS variant,
                {_sql_quote(self.source_id)} AS source_id
            FROM pop_long p
            LEFT JOIN _stg_asfr a
                ON p.iso3 = a.iso3 AND p.year = a.year AND p.age_year = a.age_year
            LEFT JOIN _stg_survival s
                ON p.iso3 = s.iso3 AND p.year = s.year AND p.age_year = s.age_year AND p.sex = s.sex
            LEFT JOIN net_mig nm
                ON p.iso3 = nm.iso3 AND p.year = nm.year
            LEFT JOIN _stg_mig_weights mw
                ON p.age_year = mw.age_year AND p.sex = mw.sex
            """
        )

    def _validate_staged_tables(
        self,
        *,
        store: PopIntelStore,
        cohort_batch_size: int,
    ) -> None:
        countries_df = store.query_df("SELECT * FROM _stg_countries")
        validate_countries(countries_df)

        iso_list = [str(code) for code in countries_df["iso3"].tolist()]
        batch_size = max(1, cohort_batch_size)
        for idx in range(0, len(iso_list), batch_size):
            batch = iso_list[idx : idx + batch_size]
            placeholders = ", ".join("?" for _ in batch)
            demo_batch = store.query_df(
                f"SELECT * FROM _stg_country_demographics WHERE iso3 IN ({placeholders})",
                batch,
            )
            validate_country_demographics(demo_batch)

            cohort_batch = store.query_df(
                f"SELECT * FROM _stg_cohorts WHERE iso3 IN ({placeholders})",
                batch,
            )
            validate_country_age_sex_cohorts(cohort_batch)

    def _compute_reconciliation_diagnostics(self, store: PopIntelStore) -> dict[str, Any]:
        row = store.execute(
            """
            WITH pyr AS (
                SELECT iso3, year, SUM(population) AS pyr_pop
                FROM _stg_cohorts
                GROUP BY iso3, year
            ),
            ind AS (
                SELECT iso3, year, value AS ind_pop
                FROM _stg_country_demographics
                WHERE indicator_id = 'population_jan1'
            )
            SELECT
                COUNT(*) AS compared_country_years,
                MAX(ABS(pyr.pyr_pop - ind.ind_pop)) AS max_abs_diff_persons,
                MAX(ABS(pyr.pyr_pop - ind.ind_pop) / NULLIF(ind.ind_pop, 0)) AS max_rel_diff
            FROM pyr
            JOIN ind ON pyr.iso3 = ind.iso3 AND pyr.year = ind.year
            """
        ).fetchone()
        pak_row = store.execute(
            """
            WITH pyr AS (
                SELECT SUM(population) AS pyr_pop
                FROM _stg_cohorts
                WHERE iso3 = 'PAK' AND year = 2023
            ),
            ind AS (
                SELECT value AS ind_pop
                FROM _stg_country_demographics
                WHERE iso3 = 'PAK' AND year = 2023 AND indicator_id = 'population_jan1'
            )
            SELECT ind.ind_pop, pyr.pyr_pop, ABS(pyr.pyr_pop - ind.ind_pop)
            FROM ind, pyr
            """
        ).fetchone()
        result: dict[str, Any] = {
            "compared_country_years": int(row[0]) if row and row[0] is not None else 0,
            "max_abs_diff_persons": float(row[1]) if row and row[1] is not None else 0.0,
            "max_rel_diff": float(row[2]) if row and row[2] is not None else 0.0,
        }
        if pak_row and pak_row[0] is not None and pak_row[1] is not None:
            result["pak_2023_indicator_pop"] = float(pak_row[0])
            result["pak_2023_pyramid_pop"] = float(pak_row[1])
            result["pak_2023_abs_diff"] = float(pak_row[2])
        return result

    def _commit_staged_tables(
        self,
        *,
        store: PopIntelStore,
        bundle_sha256: str,
        overlay_notes: str,
        ingested_at: datetime,
    ) -> dict[str, int]:
        un_cfg = self._sources_cfg.un_wpp_2024

        # Clear prior UN WPP 2024 fact rows first so DuckDB FK checks allow parent upserts.
        store.execute(
            "DELETE FROM country_age_sex_cohorts WHERE source_id = ?",
            [self.source_id],
        )
        store.execute(
            "DELETE FROM country_demographics WHERE source_id = ?",
            [self.source_id],
        )

        store.register_data_source(
            source_id=self.source_id,
            publisher=un_cfg.publisher,
            dataset_name="World Population Prospects 2024",
            release_version=un_cfg.release_name,
            source_url=un_cfg.portal_url,
            license_name=un_cfg.license,
            file_sha256=bundle_sha256,
            notes=overlay_notes,
            retrieved_at_utc=ingested_at,
        )

        # Insert countries idempotently without disturbing FK references from other tables.
        store.execute(
            """
            INSERT INTO countries (
                iso3, iso2, un_m49_code, country_name, region, subregion,
                income_group, is_sovereign_entity, valid_from_year, valid_to_year
            )
            SELECT
                iso3, iso2, un_m49_code, country_name, region, subregion,
                income_group, is_sovereign_entity, valid_from_year, valid_to_year
            FROM _stg_countries
            ON CONFLICT (iso3) DO NOTHING
            """
        )

        # Insert UN WPP 2024 indicator catalog entries idempotently (FK-safe on re-ingest).
        for ind in self._sources_cfg.un_indicator_map:
            store.execute(
                """
                INSERT INTO indicators (
                    indicator_id, source_id, source_code, indicator_name,
                    domain, unit, frequency, is_derived
                )
                VALUES (?, ?, ?, ?, ?, ?, 'annual', FALSE)
                ON CONFLICT (indicator_id) DO NOTHING
                """,
                [
                    ind.canonical_id,
                    self.source_id,
                    ind.un_column,
                    ind.canonical_id.replace("_", " ").title(),
                    ind.domain,
                    ind.unit,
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
            FROM _stg_country_demographics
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
            FROM _stg_cohorts
            """
        )

        counts: dict[str, int] = {}
        for table in ("countries", "indicators", "country_demographics", "country_age_sex_cohorts"):
            row = store.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            counts[table] = int(row[0]) if row is not None else 0
        return counts

    def _drop_temp_tables(self, store: PopIntelStore) -> None:
        for name in (
            "_stg_cohorts",
            "_stg_asfr",
            "_stg_mig_weights",
            "_stg_survival",
            "_stg_lt_windowed",
            "_stg_lt_raw",
            "_stg_country_demographics",
            "_stg_countries",
            "_stg_demo_raw",
            "_stg_locations",
        ):
            store.execute(f"DROP TABLE IF EXISTS {name}")
