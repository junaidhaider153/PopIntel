"""Build a lean, read-only, compacted DuckDB (< 30 MB) for Vercel serverless deployments.

Reads a full ``data/processed/popintel.duckdb`` (~1.15 GB with read-write ART indexes and
projected 2024-2100 single-age cohort rows) and exports a fresh, compacted OLAP DuckDB
file (``data/processed/popintel_vercel.duckdb``, git-ignored) that fits comfortably inside
Vercel's ~56 MB free ``/tmp`` ceiling (~24.5 MB final size, leaving >30 MB headroom):

- 100% of ``countries`` (all 200 sovereign countries / 237 entities)
- 100% of ``indicators`` (all 29 indicators) & ``indicator_lineage``
- 100% of ``country_demographics`` across 1950-2100 (UN WPP 2024 + World Bank WDI)
- Full single-age (0-100, M/F) ``country_age_sex_cohorts`` across ``[1960, 2023]``:
  - Retains full ``DOUBLE`` precision ``population``, ``asfr_per_1000``, and
    ``survival_ratio`` at ``schedule_year`` (default ``2023``) for exact ``2023 -> 2100``
    Leslie cohort simulations & momentum decompositions.
  - Keeps rounded single-age ``population`` across ``1960-2022`` so every historical
    country pyramid, ``/v1/compare``, and ``/v1/ml/twins`` match the full DB across all
    200 countries, while nulling pre-2023 ``asfr_per_1000`` / ``survival_ratio`` (28.5 MB)
    and unused cohort-level ``net_migrants`` (14.5 MB).
- Re-embeds ``document_chunks`` with deterministic ``HashingEmbedder`` (384-dim) and sets
  ``schema_meta.rag_embedder_name = 'hashing_embedder_384'`` so Vercel runs hybrid BM25 +
  vector RRF cleanly without FastEmbed/ONNX.
- 100% of ``model_registry``, ``model_predictions``, ``documents``, ``schema_meta``,
  ``data_sources``, ``forecast_results``, and ``v_ml_observed_panel``.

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

from popintel.rag.embedder import HashingEmbedder
from popintel.rag.indexer import RAG_EMBEDDER_META_KEY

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


def _reindex_chunks_with_hashing_embedder(conn: duckdb.DuckDBPyConnection) -> int:
    """Replace FastEmbed vectors with deterministic HashingEmbedder vectors for serverless RAG."""
    rows = conn.execute(
        "SELECT chunk_id, chunk_text FROM document_chunks ORDER BY chunk_id"
    ).fetchall()
    if not rows:
        return 0

    embedder = HashingEmbedder(dim=384)
    texts = [str(r[1]) for r in rows]
    vectors = embedder.embed_documents(texts)
    for (chunk_id, _), vec in zip(rows, vectors, strict=True):
        conn.execute(
            "UPDATE document_chunks SET embedding = ? WHERE chunk_id = ?",
            [[float(x) for x in vec.tolist()], str(chunk_id)],
        )

    conn.execute("DELETE FROM schema_meta WHERE key = ?", [RAG_EMBEDDER_META_KEY])
    conn.execute(
        "INSERT INTO schema_meta (key, value) VALUES (?, ?)",
        [RAG_EMBEDDER_META_KEY, embedder.name],
    )
    return len(rows)


def build_vercel_db(
    source_path: Path = DEFAULT_SOURCE,
    output_path: Path = DEFAULT_OUTPUT,
    *,
    cohort_start_year: int = 1960,
    cohort_end_year: int = 2023,
    schedule_year: int = 2023,
    compression: CompressionMode = "auto",
    max_size_mb: float = 30.0,
) -> Path:
    """Export a lean (< 30 MB), compacted, read-only DuckDB for Vercel's /tmp ceiling."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source DuckDB not found: {source_path}")
    if cohort_start_year > cohort_end_year or cohort_end_year > 2023:
        raise ValueError(
            f"Invalid cohort year window [{cohort_start_year}, {cohort_end_year}] (must be <= 2023)"
        )
    if not (cohort_start_year <= schedule_year <= cohort_end_year):
        raise ValueError(
            f"schedule_year={schedule_year} must fall within "
            f"[{cohort_start_year}, {cohort_end_year}]"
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

        # Keep full DOUBLE precision schedules (asfr_per_1000, survival_ratio) for schedule_year
        # (2023) while stripping 28.5 MB of pre-2023 schedules and 14.5 MB of unused cohort
        # net_migrants. Every historical year 1960-2023 keeps full single-age M/F populations.
        conn.execute(
            """
            CREATE TABLE country_age_sex_cohorts AS
            SELECT
                iso3,
                year,
                age_year,
                sex,
                CAST(
                    CASE WHEN year = ? THEN population ELSE ROUND(population) END AS DOUBLE
                ) AS population,
                CASE WHEN year = ? THEN asfr_per_1000 ELSE NULL END AS asfr_per_1000,
                CASE WHEN year = ? THEN survival_ratio ELSE NULL END AS survival_ratio,
                CAST(NULL AS DOUBLE) AS net_migrants,
                observation_type,
                variant,
                source_id
            FROM src_db.country_age_sex_cohorts
            WHERE year BETWEEN ? AND ?
            ORDER BY iso3, year, sex, age_year
            """,
            [
                int(schedule_year),
                int(schedule_year),
                int(schedule_year),
                int(cohort_start_year),
                int(cohort_end_year),
            ],
        )
        _reindex_chunks_with_hashing_embedder(conn)
        conn.execute(_ML_OBSERVED_VIEW_SQL)
        conn.execute("DETACH src_db")
        conn.execute("CHECKPOINT")
    except Exception:
        conn.close()
        _cleanup_tmp(tmp_path)
        raise
    else:
        conn.close()

    # Re-export cleanly into a final fresh DuckDB file so UPDATE on document_chunks leaves
    # zero dead pages on disk.
    clean_tmp = output_path.with_suffix(f".{os.getpid()}.clean.tmp.duckdb")
    _cleanup_tmp(clean_tmp)
    c2 = duckdb.connect(str(clean_tmp))
    try:
        if compression == "zstd":
            c2.execute("SET force_compression = 'zstd'")
        c2.execute(f"ATTACH '{tmp_path.resolve().as_posix()}' AS stage_db (READ_ONLY)")
        for tbl, order_clause in (
            *_FULL_TABLES_SORTED,
            ("country_age_sex_cohorts", "ORDER BY iso3, year, sex, age_year"),
        ):
            c2.execute(f"CREATE TABLE {tbl} AS SELECT * FROM stage_db.{tbl} {order_clause}")
        c2.execute(_ML_OBSERVED_VIEW_SQL)
        c2.execute("DETACH stage_db")
        c2.execute("CHECKPOINT")
    except Exception:
        c2.close()
        _cleanup_tmp(tmp_path)
        _cleanup_tmp(clean_tmp)
        raise
    else:
        c2.close()
        _cleanup_tmp(tmp_path)

    size_mb = clean_tmp.stat().st_size / BYTES_PER_MIB
    if size_mb > max_size_mb:
        _cleanup_tmp(clean_tmp)
        raise RuntimeError(
            f"Built Vercel DB is {size_mb:.2f} MB, exceeding max_size_mb={max_size_mb:.2f} MB."
        )

    os.replace(clean_tmp, output_path)
    elapsed = time.perf_counter() - t0
    src_mb = source_path.stat().st_size / BYTES_PER_MIB
    print(
        f"Built {output_path.as_posix()} ({size_mb:.2f} MB from {src_mb:.2f} MB; "
        f"{src_mb / size_mb:.1f}x reduction, compression={compression}, "
        f"cohorts={cohort_start_year}..{cohort_end_year}, schedule_year={schedule_year}) "
        f"in {elapsed:.2f}s"
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build lean <30 MB DuckDB for Vercel /tmp.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cohort-start-year", type=int, default=1960)
    parser.add_argument("--cohort-end-year", type=int, default=2023)
    parser.add_argument("--schedule-year", type=int, default=2023)
    parser.add_argument("--compression", choices=("auto", "zstd"), default="auto")
    parser.add_argument("--max-size-mb", type=float, default=30.0)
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
        schedule_year=args.schedule_year,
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
