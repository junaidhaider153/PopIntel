"""Embedded DuckDB store manager, schema bootstrap, provenance, and ML cutoff guards."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Literal

import duckdb
import pandas as pd  # type: ignore[import-untyped]

from popintel.config import load_modeling_config, load_sources_config, resolve_repo_root
from popintel.exceptions import NotReadyError, ProjectedDataForbiddenError, ReadOnlyStoreError

DEFAULT_SCHEMA_PATH = resolve_repo_root() / "sql" / "schema.sql"
HARD_MAX_OBSERVED_YEAR = 2023

ML_PANEL_COLUMNS: tuple[str, ...] = (
    "iso3",
    "country_name",
    "region",
    "income_group",
    "year",
    "indicator_id",
    "value",
    "observation_type",
    "variant",
    "source_id",
)

LineageRelationship = Literal["republished", "derived_from", "reconciled_with"]
IngestMode = Literal["sample", "full", "empty"]


def _empty_ml_panel_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(ML_PANEL_COLUMNS))


def _utc_naive_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class PopIntelStore:
    """Context-managed DuckDB connection with read-only serving mode and epistemic guards."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        read_only: bool = False,
        hard_observed_cutoff_year: int | None = None,
    ) -> None:
        cutoff = (
            load_modeling_config().temporal_protocol.hard_observed_cutoff_year
            if hard_observed_cutoff_year is None
            else hard_observed_cutoff_year
        )
        if cutoff > HARD_MAX_OBSERVED_YEAR:
            raise ProjectedDataForbiddenError(
                f"hard_observed_cutoff_year ({cutoff}) exceeds hard limit {HARD_MAX_OBSERVED_YEAR}"
            )

        self._db_path: str = str(db_path)
        self._read_only: bool = read_only
        self._hard_observed_cutoff_year: int = cutoff
        self._closed: bool = False

        if self._db_path == ":memory:":
            if read_only:
                raise ValueError("Cannot open an in-memory DuckDB store with read_only=True")
        else:
            path_obj = Path(self._db_path)
            if read_only:
                if not path_obj.is_file():
                    raise NotReadyError(
                        f"PopIntel database does not exist yet: {path_obj}",
                        details={"db_path": str(path_obj)},
                    )
            else:
                path_obj.parent.mkdir(parents=True, exist_ok=True)

        self._conn: duckdb.DuckDBPyConnection | None = duckdb.connect(
            self._db_path,
            read_only=read_only,
        )

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def hard_observed_cutoff_year(self) -> int:
        return self._hard_observed_cutoff_year

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._closed or self._conn is None:
            raise RuntimeError("PopIntelStore connection is closed")
        return self._conn

    def close(self) -> None:
        """Close the DuckDB connection idempotently to release file locks."""
        if self._closed:
            return
        conn = self._conn
        self._conn = None
        self._closed = True
        if conn is not None:
            conn.close()

    def __enter__(self) -> PopIntelStore:
        _ = self.connection
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _require_writable(self, operation: str) -> None:
        if self._read_only:
            raise ReadOnlyStoreError(
                f"Cannot execute write operation '{operation}' on a read-only store"
            )

    def execute(
        self,
        sql: str,
        params: Sequence[object] | None = None,
    ) -> duckdb.DuckDBPyConnection:
        """Run a parameterized SQL statement against DuckDB."""
        conn = self.connection
        if params is None:
            return conn.execute(sql)
        return conn.execute(sql, list(params))

    def query_df(
        self,
        sql: str,
        params: Sequence[object] | None = None,
    ) -> pd.DataFrame:
        """Execute a parameterized query and return a pandas DataFrame."""
        return self.execute(sql, params).fetchdf()

    def bootstrap_schema(
        self,
        *,
        schema_version: str | None = None,
        dataset_version: str | None = None,
        ingest_mode: IngestMode = "empty",
        schema_path: Path | None = None,
    ) -> None:
        """Apply sql/schema.sql idempotently and record schema_meta entries."""
        self._require_writable("bootstrap_schema")
        ddl_path = schema_path or DEFAULT_SCHEMA_PATH
        if not ddl_path.is_file():
            raise FileNotFoundError(f"Schema DDL file not found: {ddl_path}")

        if schema_version is None or dataset_version is None:
            src_cfg = load_sources_config()
            schema_version = schema_version or src_cfg.schema_version
            dataset_version = dataset_version or src_cfg.dataset_version

        ddl_sql = ddl_path.read_text(encoding="utf-8")
        self.connection.execute(ddl_sql)

        built_at_utc = datetime.now(UTC).isoformat()
        for key, value in (
            ("schema_version", schema_version),
            ("dataset_version", dataset_version),
            ("ingest_mode", ingest_mode),
            ("built_at_utc", built_at_utc),
        ):
            self.set_schema_meta(key, value)

    def set_schema_meta(self, key: str, value: str) -> None:
        """Upsert a metadata key-value entry in schema_meta."""
        self._require_writable("set_schema_meta")
        self.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [key, value],
        )

    def get_schema_meta(self) -> dict[str, str]:
        """Return all key-value pairs stored in schema_meta."""
        rows = self.execute("SELECT key, value FROM schema_meta ORDER BY key").fetchall()
        return {str(key): str(val) for key, val in rows}

    def register_data_source(
        self,
        *,
        source_id: str,
        publisher: str,
        dataset_name: str,
        release_version: str,
        source_url: str,
        license_name: str,
        file_sha256: str | None = None,
        notes: str | None = None,
        retrieved_at_utc: datetime | None = None,
    ) -> None:
        """Upsert provenance metadata for a data source (DATA-05)."""
        self._require_writable("register_data_source")
        ts = (
            _utc_naive_now()
            if retrieved_at_utc is None
            else retrieved_at_utc.astimezone(UTC).replace(tzinfo=None)
            if retrieved_at_utc.tzinfo is not None
            else retrieved_at_utc
        )
        self.execute(
            "INSERT INTO data_sources "
            "(source_id, publisher, dataset_name, release_version, retrieved_at_utc, "
            "source_url, license, file_sha256, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (source_id) DO UPDATE SET "
            "publisher = excluded.publisher, "
            "dataset_name = excluded.dataset_name, "
            "release_version = excluded.release_version, "
            "retrieved_at_utc = excluded.retrieved_at_utc, "
            "source_url = excluded.source_url, "
            "license = excluded.license, "
            "file_sha256 = excluded.file_sha256, "
            "notes = excluded.notes",
            [
                source_id,
                publisher,
                dataset_name,
                release_version,
                ts,
                source_url,
                license_name,
                file_sha256,
                notes,
            ],
        )

    def register_indicator_lineage(
        self,
        *,
        indicator_id: str,
        upstream_source_id: str,
        relationship_type: LineageRelationship,
        notes: str | None = None,
    ) -> None:
        """Upsert upstream provenance lineage for a republished or derived indicator (DATA-05)."""
        self._require_writable("register_indicator_lineage")
        self.execute(
            "INSERT INTO indicator_lineage "
            "(indicator_id, upstream_source_id, relationship_type, notes) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT (indicator_id, upstream_source_id) DO UPDATE SET "
            "relationship_type = excluded.relationship_type, "
            "notes = excluded.notes",
            [indicator_id, upstream_source_id, relationship_type, notes],
        )

    def get_indicator_lineage(self, indicator_id: str | None = None) -> pd.DataFrame:
        """Return upstream lineage records for one indicator or all indicators."""
        if indicator_id is None:
            return self.query_df(
                "SELECT indicator_id, upstream_source_id, relationship_type, notes "
                "FROM indicator_lineage ORDER BY indicator_id, upstream_source_id"
            )
        return self.query_df(
            "SELECT indicator_id, upstream_source_id, relationship_type, notes "
            "FROM indicator_lineage WHERE indicator_id = ? "
            "ORDER BY upstream_source_id",
            [indicator_id],
        )

    def fetch_ml_panel(
        self,
        *,
        cutoff_year: int | None = None,
        indicators: Sequence[str] | None = None,
        iso3_codes: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch sovereign, observed/estimated panel rows strictly up to cutoff_year (<= 2023).

        Raises ProjectedDataForbiddenError whenever cutoff_year exceeds hard_observed_cutoff_year.
        """
        effective_cutoff = self._hard_observed_cutoff_year if cutoff_year is None else cutoff_year
        if effective_cutoff > self._hard_observed_cutoff_year:
            raise ProjectedDataForbiddenError(
                f"ML panel cutoff_year={effective_cutoff} is forbidden: "
                f"UN WPP 2024 historical estimates end in {self._hard_observed_cutoff_year}.",
                details={
                    "requested_cutoff_year": effective_cutoff,
                    "hard_observed_cutoff_year": self._hard_observed_cutoff_year,
                },
            )

        if indicators is not None and len(indicators) == 0:
            return _empty_ml_panel_df()
        if iso3_codes is not None and len(iso3_codes) == 0:
            return _empty_ml_panel_df()

        clauses = [
            "observation_type IN ('observed', 'estimated')",
            "year <= ?",
        ]
        params: list[object] = [effective_cutoff]

        if indicators is not None:
            ind_list = list(indicators)
            placeholders = ", ".join("?" for _ in ind_list)
            clauses.append(f"indicator_id IN ({placeholders})")
            params.extend(ind_list)

        if iso3_codes is not None:
            iso_list = list(iso3_codes)
            placeholders = ", ".join("?" for _ in iso_list)
            clauses.append(f"iso3 IN ({placeholders})")
            params.extend(iso_list)

        cols_sql = ", ".join(ML_PANEL_COLUMNS)
        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT {cols_sql} FROM v_ml_observed_panel "
            f"WHERE {where_sql} "
            "ORDER BY iso3, year, indicator_id, source_id"
        )
        df = self.query_df(sql, params)

        if not df.empty:
            max_year = int(df["year"].max())
            obs_types = set(df["observation_type"].astype(str))
            if max_year > self._hard_observed_cutoff_year or not obs_types.issubset(
                {"observed", "estimated"}
            ):
                raise ProjectedDataForbiddenError(
                    "Observed ML panel query returned disallowed projected or post-cutoff rows"
                )
        return df
