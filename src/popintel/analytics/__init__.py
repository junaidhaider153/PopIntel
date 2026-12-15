"""Pure demographic accounting, cross-country comparisons, and data-quality reporting."""

from __future__ import annotations

from popintel.analytics.accounting import (
    DemographicAccountingRow,
    DependencyRatios,
    GrowthClass,
    classify_growth_rate,
    compute_accounting_series,
    compute_accounting_step,
    compute_annual_growth_pct,
    compute_annualized_growth_pct,
    compute_dependency_ratios,
    compute_dependency_ratios_from_cohorts,
    compute_growth_acceleration_pp,
)
from popintel.analytics.comparisons import (
    CountryComparisonEntry,
    CountryComparisonInput,
    CountryComparisonResult,
    PairwiseComparisonDelta,
    build_country_comparison,
    compare_countries_from_store,
)
from popintel.analytics.quality import (
    AccountingIdentitySummary,
    CohortsQualityStats,
    CountryCoverageStats,
    DataQualityReport,
    DataSourceSummary,
    DemographicsQualityStats,
    IndicatorQualityStats,
    LineageRecordSummary,
    generate_data_quality_report,
)

__all__ = [
    "AccountingIdentitySummary",
    "CohortsQualityStats",
    "CountryComparisonEntry",
    "CountryComparisonInput",
    "CountryComparisonResult",
    "CountryCoverageStats",
    "DataQualityReport",
    "DataSourceSummary",
    "DemographicAccountingRow",
    "DemographicsQualityStats",
    "DependencyRatios",
    "GrowthClass",
    "IndicatorQualityStats",
    "LineageRecordSummary",
    "PairwiseComparisonDelta",
    "build_country_comparison",
    "classify_growth_rate",
    "compare_countries_from_store",
    "compute_accounting_series",
    "compute_accounting_step",
    "compute_annual_growth_pct",
    "compute_annualized_growth_pct",
    "compute_dependency_ratios",
    "compute_dependency_ratios_from_cohorts",
    "compute_growth_acceleration_pp",
    "generate_data_quality_report",
]
