"""Shared provenance helper and catalog/health service functions (T3.1 / ADR-019)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError
from popintel.models import (
    CountryListData,
    CountryListItem,
    Envelope,
    HealthStatus,
    IndicatorCatalogItem,
    IndicatorListData,
    ProvenanceMeta,
)

# Friendly API indicator aliases documented in docs/API_DOCUMENTATION.md
INDICATOR_ALIASES: dict[str, str] = {
    "population_total": "population_jan1",
}

_HEALTH_CACHE_LOCK = threading.Lock()
_HEALTH_CACHE: dict[tuple[str, int, int], HealthStatus] = {}


def resolve_indicator_alias(indicator_id: str) -> str:
    """Resolve documented public API aliases (e.g., population_total -> population_jan1)."""
    cleaned = indicator_id.strip()
    return INDICATOR_ALIASES.get(cleaned, cleaned)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def build_provenance(
    store: PopIntelStore,
    *,
    source_ids: Sequence[str],
    year_range: tuple[int, int],
    observation_types: Sequence[str],
    lineage_warnings: Sequence[str] = (),
) -> ProvenanceMeta:
    """Construct a ProvenanceMeta block from store metadata and query outputs."""
    meta = store.get_schema_meta()
    return ProvenanceMeta(
        source_ids=tuple(sorted(set(source_ids))),
        dataset_version=meta.get("dataset_version", "unknown"),
        ingest_mode=meta.get("ingest_mode", "unknown"),
        year_range=(int(year_range[0]), int(year_range[1])),
        observation_types=tuple(sorted(set(observation_types))),
        lineage_warnings=tuple(lineage_warnings),
        generated_at_utc=utc_now_iso(),
    )


def fetch_lineage_warnings(
    store: PopIntelStore,
    indicator_ids: Sequence[str],
) -> tuple[str, ...]:
    """Query indicator_lineage and return human-readable upstream provenance disclosures."""
    if not indicator_ids:
        return ()
    ph = ", ".join("?" for _ in indicator_ids)
    rows = store.execute(
        f"""
        SELECT indicator_id, upstream_source_id, relationship_type
        FROM indicator_lineage
        WHERE indicator_id IN ({ph})
        ORDER BY indicator_id, upstream_source_id
        """,
        list(indicator_ids),
    ).fetchall()
    return tuple(
        f"Indicator '{r[0]}' is {r[2]} upstream source '{r[1]}' "
        "(do not treat as independent statistical corroboration)."
        for r in rows
    )


def _health_cache_key(store: PopIntelStore) -> tuple[str, int, int] | None:
    """Return a file-stat cache key for read-only file-backed DBs; None for :memory:/writable."""
    if not getattr(store, "read_only", False):
        return None
    db_path_obj = getattr(store, "db_path", None)
    if db_path_obj is None or str(db_path_obj) == ":memory:":
        return None
    resolved = Path(db_path_obj).resolve()
    if not resolved.is_file():
        return None
    st = resolved.stat()
    return (str(resolved), st.st_mtime_ns, st.st_size)


def get_health(store: PopIntelStore) -> HealthStatus:
    """Verify DuckDB readiness and return system metadata; raises NotReadyError if empty."""
    cache_key = _health_cache_key(store)
    if cache_key is not None:
        with _HEALTH_CACHE_LOCK:
            cached = _HEALTH_CACHE.get(cache_key)
            if cached is not None:
                return cached

    try:
        meta = store.get_schema_meta()
        row = store.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM countries) AS countries_count,
                (SELECT COUNT(*) FROM country_demographics) AS demographics_rows,
                (SELECT COUNT(*) FROM country_age_sex_cohorts) AS cohorts_rows,
                (SELECT model_version FROM model_registry WHERE is_active = TRUE LIMIT 1)
                    AS active_model_version
            """
        ).fetchone()
    except Exception as exc:
        raise NotReadyError(
            "PopIntel database schema is not initialized; run `popintel ingest --sample` first."
        ) from exc

    countries_count = int(row[0]) if (row and row[0] is not None) else 0
    demo_rows = int(row[1]) if (row and row[1] is not None) else 0
    cohorts_rows = int(row[2]) if (row and row[2] is not None) else 0
    active_model = None if (row is None or row[3] is None) else str(row[3])

    if countries_count == 0 or demo_rows == 0:
        raise NotReadyError(
            "PopIntel database is empty; run `popintel ingest --sample` first.",
            details={"countries_count": countries_count, "demographics_rows": demo_rows},
        )

    status = HealthStatus(
        status="ok",
        schema_version=meta.get("schema_version", "unknown"),
        dataset_version=meta.get("dataset_version", "unknown"),
        ingest_mode=meta.get("ingest_mode", "unknown"),
        countries_count=countries_count,
        demographics_rows=demo_rows,
        cohorts_rows=cohorts_rows,
        active_model_version=active_model,
    )
    if cache_key is not None:
        with _HEALTH_CACHE_LOCK:
            stale = [k for k in _HEALTH_CACHE if k[0] == cache_key[0]]
            for sk in stale:
                _HEALTH_CACHE.pop(sk, None)
            _HEALTH_CACHE[cache_key] = status
    return status


def list_countries(
    store: PopIntelStore,
    *,
    region: str | None = None,
    income_group: str | None = None,
    sovereign_only: bool = True,
) -> Envelope[CountryListData]:
    """List countries from DuckDB with optional region/income filters (sovereign by default)."""
    clauses: list[str] = []
    params: list[object] = []

    if sovereign_only:
        clauses.append("is_sovereign_entity = TRUE")
    if region is not None:
        clauses.append("region = ?")
        params.append(region)
    if income_group is not None:
        clauses.append("income_group = ?")
        params.append(income_group)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = store.execute(
        f"""
        SELECT iso3, iso2, country_name, region, subregion, income_group, is_sovereign_entity
        FROM countries
        {where_sql}
        ORDER BY country_name, iso3
        """,
        params,
    ).fetchall()

    items = tuple(
        CountryListItem(
            iso3=str(r[0]),
            iso2=None if r[1] is None else str(r[1]),
            country_name=str(r[2]),
            region=str(r[3]),
            subregion=None if r[4] is None else str(r[4]),
            income_group=None if r[5] is None else str(r[5]),
            is_sovereign_entity=bool(r[6]),
        )
        for r in rows
    )

    span_row = store.execute("SELECT MIN(year), MAX(year) FROM country_demographics").fetchone()
    yr_lo = int(span_row[0]) if (span_row and span_row[0] is not None) else 1950
    yr_hi = int(span_row[1]) if (span_row and span_row[1] is not None) else 2023

    src_rows = store.execute("SELECT source_id FROM data_sources ORDER BY source_id").fetchall()
    src_ids = [str(r[0]) for r in src_rows] or ["un_wpp_2024"]

    provenance = build_provenance(
        store,
        source_ids=src_ids,
        year_range=(yr_lo, yr_hi),
        observation_types=("estimated",),
    )
    return Envelope(
        data=CountryListData(total=len(items), countries=items),
        provenance=provenance,
    )


def list_indicators(
    store: PopIntelStore,
    *,
    domain: str | None = None,
    source_id: str | None = None,
) -> Envelope[IndicatorListData]:
    """List canonical indicators with definitions, units, coverage %, and lineage warnings."""
    clauses: list[str] = []
    params: list[object] = []

    if domain is not None:
        clauses.append("i.domain = ?")
        params.append(domain.strip())
    if source_id is not None:
        clauses.append("i.source_id = ?")
        params.append(source_id.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = store.execute(
        f"""
        SELECT
            i.indicator_id,
            i.source_id,
            i.source_code,
            i.indicator_name,
            i.domain,
            i.unit,
            i.frequency,
            i.definition,
            i.is_derived,
            i.formula,
            COUNT(DISTINCT cd.iso3) AS observed_countries,
            COUNT(cd.value) AS non_null_rows,
            COUNT(cd.indicator_id) AS total_rows,
            MIN(cd.year) AS year_min,
            MAX(cd.year) AS year_max
        FROM indicators i
        LEFT JOIN country_demographics cd
          ON cd.indicator_id = i.indicator_id
         AND cd.variant = 'medium'
        {where_sql}
        GROUP BY
            i.indicator_id,
            i.source_id,
            i.source_code,
            i.indicator_name,
            i.domain,
            i.unit,
            i.frequency,
            i.definition,
            i.is_derived,
            i.formula
        ORDER BY i.domain, i.indicator_id
        """,
        params,
    ).fetchall()

    lin_rows = store.execute(
        """
        SELECT indicator_id, upstream_source_id, relationship_type
        FROM indicator_lineage
        ORDER BY indicator_id, upstream_source_id
        """
    ).fetchall()
    lineage_by_ind: dict[str, list[str]] = {}
    for ind_id, upstream_src, rel_type in lin_rows:
        lineage_by_ind.setdefault(str(ind_id), []).append(
            f"Indicator '{ind_id}' is {rel_type} upstream source '{upstream_src}' "
            "(do not treat as independent statistical corroboration)."
        )

    items: list[IndicatorCatalogItem] = []
    src_ids: set[str] = set()
    all_warnings: list[str] = []
    min_years: list[int] = []
    max_years: list[int] = []

    for r in rows:
        ind_id = str(r[0])
        src = str(r[1])
        src_ids.add(src)
        non_null = int(r[11]) if r[11] is not None else 0
        total_r = int(r[12]) if r[12] is not None else 0
        cov_pct = round((100.0 * non_null / total_r), 2) if total_r > 0 else 0.0
        yr_min = None if r[13] is None else int(r[13])
        yr_max = None if r[14] is None else int(r[14])
        if yr_min is not None:
            min_years.append(yr_min)
        if yr_max is not None:
            max_years.append(yr_max)
        ind_warns = tuple(lineage_by_ind.get(ind_id, ()))
        for w in ind_warns:
            if w not in all_warnings:
                all_warnings.append(w)

        items.append(
            IndicatorCatalogItem(
                indicator_id=ind_id,
                source_id=src,
                source_code=str(r[2]),
                indicator_name=str(r[3]),
                domain=str(r[4]),
                unit=str(r[5]),
                frequency=str(r[6]),
                definition=None if r[7] is None else str(r[7]),
                is_derived=bool(r[8]),
                formula=None if r[9] is None else str(r[9]),
                observed_countries=int(r[10]) if r[10] is not None else 0,
                total_rows=total_r,
                non_null_rows=non_null,
                coverage_pct=cov_pct,
                year_min=yr_min,
                year_max=yr_max,
                lineage_warnings=ind_warns,
            )
        )

    yr_range = (min(min_years), max(max_years)) if (min_years and max_years) else (1950, 2023)
    provenance = build_provenance(
        store,
        source_ids=sorted(src_ids) or ["un_wpp_2024"],
        year_range=yr_range,
        observation_types=("observed", "estimated", "projected"),
        lineage_warnings=all_warnings,
    )
    return Envelope(
        data=IndicatorListData(total=len(items), indicators=tuple(items)),
        provenance=provenance,
    )
