"""Shared typed service layer (ADR-019): one implementation for CLI, REST API, MCP & Agent."""

from __future__ import annotations

from popintel.services.catalog import (
    build_provenance,
    fetch_lineage_warnings,
    get_health,
    list_countries,
    list_indicators,
    resolve_indicator_alias,
)
from popintel.services.compare import compare_countries
from popintel.services.ml_analytics import (
    get_demographic_clusters,
    get_demographic_twins,
    get_indicator_snapshot,
    get_ml_benchmarks,
    predict_ml_growth,
)
from popintel.services.profiles import (
    aggregate_pyramid_5y,
    get_country_profile,
    get_country_trends,
)
from popintel.services.simulate import simulate_cohort

__all__ = [
    "aggregate_pyramid_5y",
    "build_provenance",
    "compare_countries",
    "fetch_lineage_warnings",
    "get_country_profile",
    "get_country_trends",
    "get_demographic_clusters",
    "get_demographic_twins",
    "get_health",
    "get_indicator_snapshot",
    "get_ml_benchmarks",
    "list_countries",
    "list_indicators",
    "predict_ml_growth",
    "resolve_indicator_alias",
    "simulate_cohort",
]
