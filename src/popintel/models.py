"""Shared Pydantic v2 request, response, and provenance envelope models (T3.1 / ADR-019).

Transport-agnostic contracts matching docs/API_DOCUMENTATION.md §1-§2.3 so CLI, FastAPI,
FastMCP, and PydanticAI tools all return identical typed payloads with stable JSON paths.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from popintel.agent.schemas import (
    AuditStatus,
    MethodologyCitation,
    ToolTraceSummary,
    VerifiedFigure,
)
from popintel.analytics.comparisons import CountryComparisonResult
from popintel.ml.clustering import DemographicClusteringResult, DemographicTwinResult
from popintel.ml.conformal import SealedHoldoutConformalReport
from popintel.ml.explain import HoldoutExplainabilitySummary
from popintel.ml.train import FrozenModelSelection


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProvenanceMeta(_FrozenModel):
    """Mandatory provenance block attached to every analytical response."""

    source_ids: tuple[str, ...]
    dataset_version: str
    ingest_mode: str
    year_range: tuple[int, int]
    observation_types: tuple[str, ...]
    lineage_warnings: tuple[str, ...] = ()
    generated_at_utc: str


class Envelope[T](_FrozenModel):
    """Standard global response wrapper: {data, provenance}."""

    data: T
    provenance: ProvenanceMeta


class ErrorDetail(_FrozenModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(_FrozenModel):
    """Standard typed error envelope: {error: {code, message, details}}."""

    error: ErrorDetail


# ---------------------------------------------------------------------------
# System & Catalog (§2.1)
# ---------------------------------------------------------------------------


class HealthStatus(_FrozenModel):
    status: Literal["ok"]
    schema_version: str
    dataset_version: str
    ingest_mode: str
    countries_count: int
    demographics_rows: int
    cohorts_rows: int
    active_model_version: str | None = None


class CountryListItem(_FrozenModel):
    iso3: str
    iso2: str | None = None
    country_name: str
    region: str
    subregion: str | None = None
    income_group: str | None = None
    is_sovereign_entity: bool


class CountryListData(_FrozenModel):
    total: int
    countries: tuple[CountryListItem, ...]


class IndicatorCatalogItem(_FrozenModel):
    indicator_id: str
    source_id: str
    source_code: str
    indicator_name: str
    domain: str
    unit: str
    frequency: str
    definition: str | None = None
    is_derived: bool = False
    formula: str | None = None
    observed_countries: int = 0
    total_rows: int = 0
    non_null_rows: int = 0
    coverage_pct: float = 0.0
    year_min: int | None = None
    year_max: int | None = None
    lineage_warnings: tuple[str, ...] = ()


class IndicatorListData(_FrozenModel):
    total: int
    indicators: tuple[IndicatorCatalogItem, ...]


# ---------------------------------------------------------------------------
# Country Profiles & Trends (§2.2)
# ---------------------------------------------------------------------------


class AgeSexBucket(_FrozenModel):
    """5-year age-sex pyramid bucket (0-4, 5-9, ..., 95-99, 100+)."""

    age_group: str
    male: float
    female: float
    total: float


class CountryProfileData(_FrozenModel):
    iso3: str
    iso2: str | None = None
    country_name: str
    region: str
    subregion: str | None = None
    income_group: str | None = None
    is_sovereign_entity: bool
    year: int
    observation_type: str
    total_population: float
    tfr: float | None = None
    median_age: float | None = None
    life_expectancy_both: float | None = None
    life_expectancy_male: float | None = None
    life_expectancy_female: float | None = None
    crude_birth_rate: float | None = None
    crude_death_rate: float | None = None
    net_migration_rate_per_1000: float | None = None
    annual_growth_rate_pct: float | None = None
    age_0_14_pct: float | None = None
    age_15_64_pct: float | None = None
    age_65_plus_pct: float | None = None
    dependency_ratio_youth: float | None = None
    dependency_ratio_old_age: float | None = None
    dependency_ratio_total: float | None = None
    age_sex_pyramid: tuple[AgeSexBucket, ...]


class TrendPoint(_FrozenModel):
    year: int
    value: float | None = None
    observation_type: str
    source_id: str


class IndicatorTrendSeries(_FrozenModel):
    indicator_id: str
    unit: str
    points: tuple[TrendPoint, ...]


class CountryTrendsData(_FrozenModel):
    iso3: str
    country_name: str
    start_year: int
    end_year: int
    include_projected: bool
    series: tuple[IndicatorTrendSeries, ...]


# ---------------------------------------------------------------------------
# Multi-Country Comparison (§2.2)
# ---------------------------------------------------------------------------


class CompareRequest(_FrozenModel):
    iso3_codes: tuple[str, ...]
    start_year: int = 2000
    end_year: int = 2023
    indicators: tuple[str, ...] | None = None


CompareResponse = Envelope[CountryComparisonResult]


# ---------------------------------------------------------------------------
# Cohort-Component Simulator & Momentum (§2.3)
# ---------------------------------------------------------------------------


class SimulateCohortRequest(_FrozenModel):
    iso3: str
    origin_year: int = 2023
    horizon_years: int = 30
    tfr_target: float | None = None
    tfr_convergence_years: int = 15
    migration_multiplier: float = 1.0
    annual_migration_shock: float = 0.0
    life_expectancy_delta_years: float = 0.0
    mortality_convergence_years: int = 15
    include_momentum_decomposition: bool = True


class SimulatedYearPoint(_FrozenModel):
    year: int
    observation_type: Literal["observed", "estimated", "projected", "simulated"]
    total_population: float
    births: float | None = None
    deaths: float | None = None
    net_migration: float | None = None
    median_age: float
    working_age_share: float
    dependency_ratio: float


class PyramidSnapshot(_FrozenModel):
    year: int
    offset_years: int
    observation_type: str
    buckets: tuple[AgeSexBucket, ...]


class MomentumDecompositionSummary(_FrozenModel):
    momentum_contribution: float
    fertility_above_replacement_contribution: float
    migration_contribution: float
    total_change: float
    momentum_share_pct: float | None = None
    fertility_share_pct: float | None = None
    migration_share_pct: float | None = None
    reconciliation_error: float
    replacement_tfr_used: float
    replacement_tfr_source: str


class DividendWindowSummary(_FrozenModel):
    status: Literal["active", "none"]
    first_year: int | None = None
    last_year: int | None = None
    duration_years: int
    peak_year: int
    peak_working_age_share: float
    min_dependency_ratio: float


class SimulateCohortData(_FrozenModel):
    iso3: str
    country_name: str
    origin_year: int
    target_year: int
    horizon_years: int
    pop_origin: float
    pop_target: float
    absolute_change_persons: float
    total_pct_change: float
    annualized_growth_pct: float
    tfr_start: float
    tfr_end: float
    trajectory: tuple[SimulatedYearPoint, ...]
    pyramid_snapshots: tuple[PyramidSnapshot, ...]
    momentum_decomposition: MomentumDecompositionSummary | None = None
    dividend_window: DividendWindowSummary | None = None
    total_clamped_deficit: float
    assumptions: tuple[str, ...]


# ---------------------------------------------------------------------------
# Phase 3: Global Indicator Snapshots, ML Benchmarks, Predict, Twins, Clusters (§2.4)
# ---------------------------------------------------------------------------


class IndicatorSnapshotItem(_FrozenModel):
    iso3: str
    country_name: str
    region: str
    income_group: str | None = None
    value: float | None = None
    observation_type: str
    source_id: str


class IndicatorSnapshotData(_FrozenModel):
    indicator_id: str
    canonical_indicator_id: str
    unit: str
    year: int
    sovereign_only: bool
    total_countries: int
    non_null_countries: int
    items: tuple[IndicatorSnapshotItem, ...]


class MlBenchmarksData(_FrozenModel):
    tuning_selection: FrozenModelSelection
    sealed_holdout: SealedHoldoutConformalReport
    explainability: HoldoutExplainabilitySummary | None = None


class MlPredictRequest(_FrozenModel):
    iso3: str
    origin_year: int = 2018
    model_version: str = "active"


class GroupedAttributionBlock(_FrozenModel):
    model_family: str
    method: str
    base_value: float
    predicted_value: float
    grouped_attributions: dict[str, float]
    additivity_error: float


class MlPredictData(_FrozenModel):
    iso3: str
    country_name: str
    origin_year: int
    target_year: int
    horizon_years: int
    model_version: str
    model_family: str
    point_estimate_pct: float
    pi80: tuple[float, float]
    pi90: tuple[float, float]
    coverage_reported_as: str
    persistence_baseline_pct: float | None = None
    growth_class: str
    class_probabilities: dict[str, float]
    headline_attributions: GroupedAttributionBlock | None = None
    best_tree_shap: GroupedAttributionBlock | None = None
    raw_feature_values: dict[str, float | None] = Field(default_factory=dict)
    non_causal_disclaimer: str


class MlTwinsRequest(_FrozenModel):
    iso3: str
    reference_year: int = 2023
    top_k: int = 3


MlTwinsData = DemographicTwinResult
MlClustersData = DemographicClusteringResult


# ---------------------------------------------------------------------------
# Evidence-Grounded AI Q&A (§2.5)
# ---------------------------------------------------------------------------


class ChatTurn(_FrozenModel):
    """Single prior conversation turn supplied as multi-turn context for POST /v1/ask."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AskRequest(_FrozenModel):
    question: str = Field(min_length=3, max_length=2000)
    include_tool_trace: bool = False
    history: tuple[ChatTurn, ...] = Field(default=(), max_length=10)


class AskResponseData(_FrozenModel):
    direct_answer: str
    key_figures: tuple[VerifiedFigure, ...] = ()
    methodology_citations: tuple[MethodologyCitation, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    audit_status: AuditStatus
    audit_notes: tuple[str, ...] = ()
    tool_trace_ids: tuple[str, ...] = ()
    repair_attempted: bool = False
    provider_used: str
    model_used: str
    output_mode_used: str
    tool_traces: tuple[ToolTraceSummary, ...] = ()
