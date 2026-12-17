"""Build a lean, read-only, compacted DuckDB (< 150 MB) for Vercel serverless deployments.

Reads a full ``data/processed/popintel.duckdb`` (~1.15 GB with read-write ART indexes and
projected 2024-2100 single-age cohort rows) and exports a fresh, compacted OLAP DuckDB
file (``data/processed/popintel_vercel.duckdb``, git-ignored) with:

- 100% of ``countries`` (all 200 sovereign countries / 237 entities)
- 100% of ``indicators`` (all 29 indicators) & ``indicator_lineage``
- 100% of ``country_demographics`` across 1950-2100 (UN WPP 2024 + World Bank WDI)
- Historical ``country_age_sex_cohorts`` across ``[cohort_start_year, cohort_end_year]``
  (default 1950-2023, dropping the 3.69M unused 2024-2100 projected single-age rows while
  retaining every historical year needed by ``/v1/countries/{iso3}``, ``/v1/compare``,
  ``/v1/simulate/cohort`` from 2023->2100, and ``/v1/ml/twins``)
- 100% of ``model_registry``, ``model_predictions``, ``documents``, ``document_chunks``,
  ``schema_meta``, ``data_sources``, ``forecast_results``, and ``v_ml_observed_panel``
- Zero dead/uncompacted pages and zero read-write ART index bloat (sorted row groups use
  DuckDB min-max zone maps for fast read-only queries in ~64 MB vs. 1,152 MB).

Usage:
    .venv/Scripts/python.exe scripts/build_vercel_db.py
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from typing import Literal

import duckdb

BYTES_PER_MIB = 1_048_576
DEFAULT_SOURCE = Path("data/processed/popintel.duckdb")
DEFAULT_OUTPUT = Path("data/processed/popintel_vercel.duckdb")
CompressionMode = Literal["auto", "zstd"]

_FULL_TABLES_SORTED: tuple[tuple[str, str], ...] = (
    ("schema_meta", "ORDER BY key"),
    ("data_sources", "ORDER BY source_id"),
    ("countries", "ORDER BY iso3"),
    ("indicators", "ORDER BY indicator_id"),
    ("indicator_lineage", "ORDER BY indicator_id, upstream_source_id"),
    ("country_demographics", "ORDER BY iso3, indicator_id, year"),
    ("forecast_results", ""),
    ("model_registry", "ORDER BY model_version"),
    ("model_predictions", "ORDER BY model_version, iso3, origin_year"),
    ("documents", "ORDER BY doc_id"),
    ("document_chunks", "ORDER BY chunk_id"),
)

_ML_OBSERVED_VIEW_SQL = """
CREATE OR REPLACE VIEW v_ml_observed_panel AS
SELECT
    cd.iso3,
    c.country_name,
    c.region,
    c.income_group,
    cd.year,
    cd.indicator_id,
    cd.value,
    cd.observation_type,
    cd.variant,
    cd.source_id
FROM country_demographics cd
JOIN countries c ON cd.iso3 = c.iso3
WHERE c.is_sovereign_entity = TRUE
  AND cd.observation_type IN ('observed', 'estimated')
  AND cd.year <= 2023
"""


def audit_duckdb(db_path: Path) -> dict[str, tuple[int, int]]:
    """Return {table_name: (row_count, storage_blocks)} for every base table."""
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = [
            str(r[0])
            for r in conn.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
                ORDER BY table_name
                """
            ).fetchall()
        ]
        stats: dict[str, tuple[int, int]] = {}
        for tbl in tables:
            row_count = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])  # type: ignore[index]
            blocks = int(
                conn.execute(
                    f"SELECT COUNT(DISTINCT block_id) FROM pragma_storage_info('{tbl}') "
                    "WHERE block_id IS NOT NULL"
                ).fetchone()[0]  # type: ignore[index]
            )
            stats[tbl] = (row_count, blocks)
        return stats
    finally:
        conn.close()


def _cleanup_tmp(tmp_path: Path) -> None:
    with contextlib.suppress(OSError):
        tmp_path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        Path(f"{tmp_path}.wal").unlink(missing_ok=True)


def build_vercel_db(
    source_path: Path = DEFAULT_SOURCE,
    output_path: Path = DEFAULT_OUTPUT,
    *,
    cohort_start_year: int = 1950,
    cohort_end_year: int = 2023,
    compression: CompressionMode = "auto",
    max_size_mb: float = 150.0,
) -> Path:
    """Export a lean, compacted, read-only DuckDB suitable for Vercel's 500 MB /tmp limit."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source DuckDB not found: {source_path}")
    if cohort_start_year > cohort_end_year or cohort_end_year > 2023:
        raise ValueError(
            f"Invalid cohort year window [{cohort_start_year}, {cohort_end_year}] (must be <= 2023)"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(f".{os.getpid()}.tmp.duckdb")
    _cleanup_tmp(tmp_path)

    t0 = time.perf_counter()
    conn = duckdb.connect(str(tmp_path))
    try:
        if compression == "zstd":
            conn.execute("SET force_compression = 'zstd'")
        conn.execute(f"ATTACH '{source_path.resolve().as_posix()}' AS src_db (READ_ONLY)")

        for tbl, order_clause in _FULL_TABLES_SORTED:
            conn.execute(f"CREATE TABLE {tbl} AS SELECT * FROM src_db.{tbl} {order_clause}")

        conn.execute(
            """
            CREATE TABLE country_age_sex_cohorts AS
            SELECT *
            FROM src_db.country_age_sex_cohorts
            WHERE year BETWEEN ? AND ?
            ORDER BY iso3, year, sex, age_year
            """,
            [int(cohort_start_year), int(cohort_end_year)],
        )
        conn.execute(_ML_OBSERVED_VIEW_SQL)
        conn.execute("DETACH src_db")
        conn.execute("CHECKPOINT")
    except Exception:
        conn.close()
        _cleanup_tmp(tmp_path)
        raise
    else:
        conn.close()

    size_mb = tmp_path.stat().st_size / BYTES_PER_MIB
    if size_mb > max_size_mb:
        _cleanup_tmp(tmp_path)
        raise RuntimeError(
            f"Built Vercel DB is {size_mb:.2f} MB, exceeding max_size_mb={max_size_mb:.2f} MB."
        )

    os.replace(tmp_path, output_path)
    elapsed = time.perf_counter() - t0
    src_mb = source_path.stat().st_size / BYTES_PER_MIB
    print(
        f"Built {output_path.as_posix()} ({size_mb:.2f} MB from {src_mb:.2f} MB; "
        f"{src_mb / size_mb:.1f}x reduction, compression={compression}, "
        f"cohorts={cohort_start_year}..{cohort_end_year}) in {elapsed:.2f}s"
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build lean <150 MB DuckDB for Vercel /tmp.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cohort-start-year", type=int, default=1950)
    parser.add_argument("--cohort-end-year", type=int, default=2023)
    parser.add_argument("--compression", choices=("auto", "zstd"), default="auto")
    parser.add_argument("--max-size-mb", type=float, default=150.0)
    args = parser.parse_args(argv)

    print(
        f"Auditing source DB: {args.source} ({args.source.stat().st_size / BYTES_PER_MIB:.2f} MB)"
    )
    src_stats = audit_duckdb(args.source)
    for tbl, (rows, blocks) in src_stats.items():
        print(f"  {tbl:28s}: {rows:10,d} rows | {blocks:5d} blocks (~{blocks * 0.25:6.2f} MB)")

    out = build_vercel_db(
        source_path=args.source,
        output_path=args.output,
        cohort_start_year=args.cohort_start_year,
        cohort_end_year=args.cohort_end_year,
        compression=args.compression,
        max_size_mb=args.max_size_mb,
    )

    print("\nAuditing output DB:")
    out_stats = audit_duckdb(out)
    for tbl, (rows, blocks) in out_stats.items():
        print(f"  {tbl:28s}: {rows:10,d} rows | {blocks:5d} blocks (~{blocks * 0.25:6.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
