"""Shared multi-country comparison service (T3.1 / ADR-019)."""

from __future__ import annotations

from popintel.analytics.comparisons import CountryComparisonResult, compare_countries_from_store
from popintel.db.store import PopIntelStore
from popintel.exceptions import UnknownIndicatorError
from popintel.models import CompareRequest, Envelope
from popintel.services.catalog import (
    build_provenance,
    fetch_lineage_warnings,
    resolve_indicator_alias,
)


def compare_countries(
    store: PopIntelStore,
    request: CompareRequest,
    *,
    source_id: str = "un_wpp_2024",
    variant: str = "medium",
) -> Envelope[CountryComparisonResult]:
    """Compare countries over [start_year, end_year] and wrap result in ProvenanceMeta."""
    lineage_inds: list[str] = ["population_jan1", "tfr", "median_age"]
    if request.indicators is not None:
        resolved = [resolve_indicator_alias(ind) for ind in request.indicators]
        if resolved:
            ph = ", ".join("?" for _ in resolved)
            found = {
                str(r[0])
                for r in store.execute(
                    f"SELECT indicator_id FROM indicators WHERE indicator_id IN ({ph})",
                    resolved,
                ).fetchall()
            }
            missing = [ind for ind in resolved if ind not in found]
            if missing:
                raise UnknownIndicatorError(
                    f"Unknown indicator_id(s): {missing}",
                    details={"unknown_indicators": missing},
                )
            lineage_inds = resolved

    result = compare_countries_from_store(
        store,
        request.iso3_codes,
        start_year=request.start_year,
        end_year=request.end_year,
        source_id=source_id,
        variant=variant,
    )
    provenance = build_provenance(
        store,
        source_ids=result.source_ids,
        year_range=(result.start_year, result.end_year),
        observation_types=result.observation_types,
        lineage_warnings=fetch_lineage_warnings(store, lineage_inds),
    )
    return Envelope(data=result, provenance=provenance)
