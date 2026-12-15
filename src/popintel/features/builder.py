"""Leakage-safe ML feature panel builder and VIF collinearity audit (T4.1 / FEAT-03 / FEAT-04).

Strict anti-leakage guarantees:
1. Entry-point cutoff guard rejects any row with ``year > 2023`` or ``observation_type`` outside
   ``{'observed', 'estimated'}`` (``ProjectedDataForbiddenError``).
2. Upstream-duplicated World Bank cross-check indicators (``wb_population_total``, ``wb_tfr``)
   are excluded from ML features to preserve lineage honesty.
3. All lags (``[1, 5, 10]``) and trailing rolling windows (``[5, 10]``) are computed on a
   per-country contiguous annual calendar grid using strictly backward-looking operations
   (``year - k`` and ``[t - w + 1, t]``). Mutating any data at ``year >= t + 1`` leaves every
   feature column on row ``(iso3, t)`` bit-for-bit identical.
4. Zero imputation at feature-build time: missing values stay ``NaN`` until inside-fold pipelines.
5. ``run_vif_audit()`` screens pre-holdout origins by default (never peeking at
   ``fold_3_holdout``) and handles exact collinearity (``1 - r2 <= 1e-12``) with strict JSON
   compliance (zero ``Infinity``/``NaN`` literals).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import (
    ModelingConfig,
    SourcesConfig,
    load_modeling_config,
    load_sources_config,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError

_LAG_SOURCE_COLUMNS: tuple[str, ...] = (
    "tfr",
    "median_age",
    "life_expectancy_both",
    "crude_birth_rate",
    "crude_death_rate",
    "net_migration_rate_per_1000",
    "dependency_ratio_total",
    "annual_growth_1y_pct",
    "past_5y_growth_pct",
    "urban_population_pct",
    "under5_mortality_per_1000",
)

_ROLLING_SOURCE_COLUMNS: tuple[str, ...] = (
    "tfr",
    "net_migration_rate_per_1000",
    "crude_birth_rate",
    "crude_death_rate",
    "annual_growth_1y_pct",
    "gdp_growth_annual_pct",
)

_BASE_UN_FEATURE_INDICATORS: tuple[str, ...] = (
    "tfr",
    "nrr",
    "srb",
    "crude_birth_rate",
    "crude_death_rate",
    "median_age",
    "life_expectancy_both",
    "life_expectancy_male",
    "life_expectancy_female",
    "infant_mortality_per_1000",
    "net_migration_rate_per_1000",
)

_COHORT_DERIVED_COLUMNS: tuple[str, ...] = (
    "age_0_14_pct",
    "age_15_64_pct",
    "age_65_plus_pct",
    "dependency_ratio_total",
    "dependency_ratio_youth",
    "dependency_ratio_old_age",
    "adolescent_fertility_rate",
)

_PANEL_DERIVED_COLUMNS: tuple[str, ...] = (
    "log_population_jan1",
    "annual_growth_1y_pct",
    "past_5y_growth_pct",
    "tfr_delta_5y",
    "net_migration_rate_5y_mean",
)

ID_COLUMNS: tuple[str, ...] = (
    "iso3",
    "year",
    "country_name",
    "region",
    "income_group",
    "pop_origin_jan1",
    "pop_target_jan1",
)

TARGET_COLUMNS: tuple[str, ...] = (
    "annualized_5y_growth_pct",
    "growth_acceleration_5y_pp",
)


@dataclass(frozen=True)
class FeaturePanelResult:
    """Typed output of the leakage-safe ML feature builder with explicit column separation."""

    df: pd.DataFrame
    id_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    excluded_lineage_indicators: tuple[str, ...]
    hard_cutoff_year: int
    horizon_years: int
    min_population_persons: int


class VifFeatureReport(BaseModel):
    """Per-feature missingness and VIF diagnostic entry (JSON-safe, no bare NaN/Infinity)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    shap_domain_group: str | None = None
    total_rows: int
    missing_count: int
    missing_rate: float
    flagged_high_missing: bool
    included_in_vif: bool
    r2_against_other_features: float | None = None
    vif: float | None = None
    is_constant: bool = False
    is_exact_collinear: bool = False
    flagged_high_vif: bool = False


class CollinearityAuditReport(BaseModel):
    """Canonical reports/feature_collinearity.json schema (FEAT-04 / TRD §5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    hard_cutoff_year: int
    max_origin_year_audited: int
    min_population_persons: int
    rows_audited: int
    countries_audited: int
    max_missing_rate_threshold: float
    max_vif_warning_threshold: float
    features_audited_count: int
    high_missing_features: tuple[str, ...]
    high_vif_features: tuple[str, ...]
    exact_collinear_features: tuple[str, ...]
    features: tuple[VifFeatureReport, ...]


def _assert_observed_cutoff(
    df: pd.DataFrame,
    *,
    frame_name: str,
    hard_cutoff_year: int,
    allowed_observation_types: frozenset[str],
) -> None:
    """Reject any projected or post-cutoff (> 2023) rows at the feature builder boundary."""
    if df.empty:
        return
    if "year" in df.columns:
        max_year = int(df["year"].max())
        if max_year > hard_cutoff_year:
            raise ProjectedDataForbiddenError(
                f"{frame_name} contains year={max_year} > hard_observed_cutoff_year "
                f"({hard_cutoff_year}). Projected years are forbidden in ML features/targets.",
                details={
                    "frame_name": frame_name,
                    "max_year": max_year,
                    "hard_observed_cutoff_year": hard_cutoff_year,
                },
            )
    if "observation_type" in df.columns:
        obs_types = {str(v) for v in df["observation_type"].dropna().unique().tolist()}
        disallowed = sorted(obs_types - allowed_observation_types)
        if disallowed:
            raise ProjectedDataForbiddenError(
                f"{frame_name} contains disallowed observation_type(s) {disallowed}; "
                f"allowed={sorted(allowed_observation_types)}.",
                details={
                    "frame_name": frame_name,
                    "disallowed_observation_types": disallowed,
                },
            )


def _lineage_excluded_wb_indicators(sources_cfg: SourcesConfig) -> tuple[str, ...]:
    """Return World Bank cross-check indicators derived upstream from UN WPP."""
    return tuple(
        sorted(
            spec.canonical_id
            for spec in sources_cfg.world_bank_wdi.indicators
            if spec.upstream_source_id is not None
        )
    )


def _eligible_wb_feature_indicators(sources_cfg: SourcesConfig) -> tuple[str, ...]:
    """Return independent World Bank socioeconomic/health covariates allowed as ML features."""
    return tuple(
        spec.canonical_id
        for spec in sources_cfg.world_bank_wdi.indicators
        if spec.upstream_source_id is None
    )


def _derive_cohort_features(cohorts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(iso3, year) age-structure shares, dependency ratios, and adolescent ASFR."""
    cols = ["iso3", "year", *_COHORT_DERIVED_COLUMNS]
    if cohorts_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})

    work = cohorts_df[["iso3", "year", "age_year", "sex", "population", "asfr_per_1000"]].copy()
    work["pop_0_14"] = np.where(work["age_year"] <= 14, work["population"], 0.0)
    work["pop_15_64"] = np.where(
        (work["age_year"] >= 15) & (work["age_year"] <= 64),
        work["population"],
        0.0,
    )
    work["pop_65_plus"] = np.where(work["age_year"] >= 65, work["population"], 0.0)

    agg = (
        work.groupby(["iso3", "year"], as_index=False, sort=True)
        .agg(
            pop_total=("population", "sum"),
            pop_0_14=("pop_0_14", "sum"),
            pop_15_64=("pop_15_64", "sum"),
            pop_65_plus=("pop_65_plus", "sum"),
        )
        .copy()
    )

    valid_total = agg["pop_total"] > 0.0
    valid_working = agg["pop_15_64"] > 0.0

    agg["age_0_14_pct"] = np.where(valid_total, 100.0 * agg["pop_0_14"] / agg["pop_total"], np.nan)
    agg["age_15_64_pct"] = np.where(
        valid_total,
        100.0 * agg["pop_15_64"] / agg["pop_total"],
        np.nan,
    )
    agg["age_65_plus_pct"] = np.where(
        valid_total,
        100.0 * agg["pop_65_plus"] / agg["pop_total"],
        np.nan,
    )
    agg["dependency_ratio_youth"] = np.where(
        valid_working,
        100.0 * agg["pop_0_14"] / agg["pop_15_64"],
        np.nan,
    )
    agg["dependency_ratio_old_age"] = np.where(
        valid_working,
        100.0 * agg["pop_65_plus"] / agg["pop_15_64"],
        np.nan,
    )
    agg["dependency_ratio_total"] = np.where(
        valid_working,
        100.0 * (agg["pop_0_14"] + agg["pop_65_plus"]) / agg["pop_15_64"],
        np.nan,
    )

    adol_mask = (work["sex"] == "F") & (work["age_year"] >= 15) & (work["age_year"] <= 19)
    adol = (
        work.loc[adol_mask]
        .groupby(["iso3", "year"], as_index=False, sort=True)["asfr_per_1000"]
        .mean()
        .rename(columns={"asfr_per_1000": "adolescent_fertility_rate"})
    )

    out = agg.merge(adol, on=["iso3", "year"], how="left")
    return out[cols]


def _build_country_calendar_features(
    country_df: pd.DataFrame,
    *,
    lag_years: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    horizon_years: int,
    hard_cutoff_year: int,
) -> pd.DataFrame:
    """Compute calendar-exact backward lags/rollings and separate forward targets for one iso3."""
    ordered = country_df.sort_values("year").drop_duplicates(subset=["year"], keep="last")
    min_yr = int(ordered["year"].min())
    max_yr = min(int(ordered["year"].max()), hard_cutoff_year)
    full_grid = pd.Index(range(min_yr, max_yr + 1), name="year")

    observed_years = ordered["year"].to_numpy(dtype=np.int64)
    grid = ordered.set_index("year").reindex(full_grid)

    # Strictly backward-looking derived features on the contiguous calendar grid
    pop = grid["population_jan1"].astype("float64")
    pop_lag1 = pop.shift(1)
    pop_lag_h = pop.shift(horizon_years)

    grid["log_population_jan1"] = np.where(pop > 0.0, np.log10(pop), np.nan)
    grid["annual_growth_1y_pct"] = np.where(
        (pop > 0.0) & (pop_lag1 > 0.0),
        100.0 * (pop / pop_lag1 - 1.0),
        np.nan,
    )
    grid["past_5y_growth_pct"] = np.where(
        (pop > 0.0) & (pop_lag_h > 0.0),
        100.0 * (np.power(pop / pop_lag_h, 1.0 / float(horizon_years)) - 1.0),
        np.nan,
    )
    if "tfr" in grid.columns:
        tfr_s = grid["tfr"].astype("float64")
        grid["tfr_delta_5y"] = tfr_s - tfr_s.shift(5)
    else:
        grid["tfr_delta_5y"] = np.nan

    if "net_migration_rate_per_1000" in grid.columns:
        nmr_s = grid["net_migration_rate_per_1000"].astype("float64")
        grid["net_migration_rate_5y_mean"] = nmr_s.rolling(window=5, min_periods=5).mean()
    else:
        grid["net_migration_rate_5y_mean"] = np.nan

    # Calendar-exact lags and trailing rolling windows (strictly <= t)
    new_cols: dict[str, pd.Series] = {}
    for col in _LAG_SOURCE_COLUMNS:
        if col not in grid.columns:
            continue
        series = grid[col].astype("float64")
        for lag in lag_years:
            new_cols[f"{col}_lag_{lag}y"] = series.shift(lag)

    for col in _ROLLING_SOURCE_COLUMNS:
        if col not in grid.columns:
            continue
        series = grid[col].astype("float64")
        for win in rolling_windows:
            new_cols[f"{col}_roll_mean_{win}y"] = series.rolling(
                window=win,
                min_periods=win,
            ).mean()

    # Forward targets computed strictly from calendar year t + h <= hard_cutoff_year
    pop_future = pop.shift(-horizon_years)
    valid_future_year = (full_grid + horizon_years) <= hard_cutoff_year
    pop_target = np.where(valid_future_year, pop_future.to_numpy(dtype=np.float64), np.nan)
    target_growth = np.where(
        (pop.to_numpy(dtype=np.float64) > 0.0) & (pop_target > 0.0),
        100.0
        * (np.power(pop_target / pop.to_numpy(dtype=np.float64), 1.0 / float(horizon_years)) - 1.0),
        np.nan,
    )
    target_accel = target_growth - grid["past_5y_growth_pct"].to_numpy(dtype=np.float64)

    new_cols["pop_origin_jan1"] = pop
    new_cols["pop_target_jan1"] = pd.Series(pop_target, index=full_grid, dtype="float64")
    new_cols["annualized_5y_growth_pct"] = pd.Series(
        target_growth,
        index=full_grid,
        dtype="float64",
    )
    new_cols["growth_acceleration_5y_pp"] = pd.Series(
        target_accel,
        index=full_grid,
        dtype="float64",
    )

    if new_cols:
        grid = pd.concat([grid, pd.DataFrame(new_cols, index=full_grid)], axis=1)

    # Restore only actually observed calendar years (never emit fabricated gap rows)
    result = grid.loc[observed_years].reset_index()
    return result


def build_feature_matrix_from_frames(
    countries_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    cohorts_df: pd.DataFrame,
    *,
    sources_cfg: SourcesConfig | None = None,
    modeling_cfg: ModelingConfig | None = None,
    first_origin_year: int | None = None,
    max_origin_year: int | None = None,
    require_target: bool = True,
    min_population_persons: int | None = None,
) -> FeaturePanelResult:
    """Build the leakage-safe ML feature panel purely from in-memory DataFrames."""
    src_cfg = sources_cfg or load_sources_config()
    mod_cfg = modeling_cfg or load_modeling_config()

    tp = mod_cfg.temporal_protocol
    fg = mod_cfg.feature_governance
    hard_cutoff = tp.hard_observed_cutoff_year
    horizon = tp.forecast_horizon_years
    allowed_obs = frozenset(tp.allowed_observation_types)

    _assert_observed_cutoff(
        demographics_df,
        frame_name="demographics_df",
        hard_cutoff_year=hard_cutoff,
        allowed_observation_types=allowed_obs,
    )
    _assert_observed_cutoff(
        cohorts_df,
        frame_name="cohorts_df",
        hard_cutoff_year=hard_cutoff,
        allowed_observation_types=allowed_obs,
    )

    excluded_lineage = _lineage_excluded_wb_indicators(src_cfg)
    wb_features = _eligible_wb_feature_indicators(src_cfg)
    base_feature_cols = tuple(
        [
            *_BASE_UN_FEATURE_INDICATORS,
            *wb_features,
            *_COHORT_DERIVED_COLUMNS,
            *_PANEL_DERIVED_COLUMNS,
        ]
    )
    lag_cols = tuple(f"{col}_lag_{lag}y" for col in _LAG_SOURCE_COLUMNS for lag in fg.lag_years)
    roll_cols = tuple(
        f"{col}_roll_mean_{win}y"
        for col in _ROLLING_SOURCE_COLUMNS
        for win in fg.rolling_window_years
    )
    feature_columns = tuple([*base_feature_cols, *lag_cols, *roll_cols])

    resolved_min_pop = (
        src_cfg.country_filters.min_population_for_ml_persons
        if min_population_persons is None
        else int(min_population_persons)
    )
    resolved_first_origin = tp.first_origin_year if first_origin_year is None else first_origin_year
    default_max_origin = (hard_cutoff - horizon) if require_target else hard_cutoff
    resolved_max_origin = (
        default_max_origin if max_origin_year is None else min(max_origin_year, hard_cutoff)
    )
    if require_target and resolved_max_origin + horizon > hard_cutoff:
        raise ProjectedDataForbiddenError(
            f"Requested max_origin_year={resolved_max_origin} with horizon={horizon} exceeds "
            f"hard_observed_cutoff_year={hard_cutoff}.",
            details={
                "max_origin_year": resolved_max_origin,
                "horizon_years": horizon,
                "hard_observed_cutoff_year": hard_cutoff,
            },
        )

    # Filter countries to sovereign entities (excluding non_sovereign_iso3 from config)
    non_sovereign = set(src_cfg.country_filters.non_sovereign_iso3)
    if countries_df.empty:
        empty_cols = [*ID_COLUMNS, *feature_columns, *TARGET_COLUMNS]
        empty_df = pd.DataFrame({c: pd.Series(dtype="float64") for c in empty_cols})
        return FeaturePanelResult(
            df=empty_df,
            id_columns=ID_COLUMNS,
            feature_columns=feature_columns,
            target_columns=TARGET_COLUMNS,
            excluded_lineage_indicators=excluded_lineage,
            hard_cutoff_year=hard_cutoff,
            horizon_years=horizon,
            min_population_persons=resolved_min_pop,
        )

    sov_countries = countries_df.loc[
        countries_df["is_sovereign_entity"].astype(bool)
        & (~countries_df["iso3"].isin(non_sovereign))
    ][["iso3", "country_name", "region", "income_group"]].drop_duplicates(subset=["iso3"])
    sov_iso3 = set(sov_countries["iso3"].astype(str).tolist())

    # Filter demographics strictly to sovereign countries and non-duplicated indicators
    allowed_indicators = set(_BASE_UN_FEATURE_INDICATORS) | set(wb_features) | {"population_jan1"}
    demo_filtered = demographics_df.loc[
        demographics_df["iso3"].isin(sov_iso3)
        & demographics_df["indicator_id"].isin(allowed_indicators)
        & (~demographics_df["indicator_id"].isin(excluded_lineage))
    ][["iso3", "year", "indicator_id", "value"]].copy()

    if demo_filtered.empty:
        empty_cols = [*ID_COLUMNS, *feature_columns, *TARGET_COLUMNS]
        empty_df = pd.DataFrame({c: pd.Series(dtype="float64") for c in empty_cols})
        return FeaturePanelResult(
            df=empty_df,
            id_columns=ID_COLUMNS,
            feature_columns=feature_columns,
            target_columns=TARGET_COLUMNS,
            excluded_lineage_indicators=excluded_lineage,
            hard_cutoff_year=hard_cutoff,
            horizon_years=horizon,
            min_population_persons=resolved_min_pop,
        )

    wide = (
        demo_filtered.pivot_table(
            index=["iso3", "year"],
            columns="indicator_id",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )

    for col in ("population_jan1", *_BASE_UN_FEATURE_INDICATORS, *wb_features):
        if col not in wide.columns:
            wide[col] = np.nan

    # Merge cohort-derived age-structure & adolescent fertility features
    coh_filtered = cohorts_df.loc[cohorts_df["iso3"].isin(sov_iso3)]
    cohort_feats = _derive_cohort_features(coh_filtered)
    wide = wide.merge(cohort_feats, on=["iso3", "year"], how="left")

    # Compute calendar-exact lags, rolling means, derived features, and forward targets per country
    country_frames: list[pd.DataFrame] = []
    for iso3_val, grp in wide.groupby("iso3", sort=True):
        c_frame = _build_country_calendar_features(
            grp,
            lag_years=fg.lag_years,
            rolling_windows=fg.rolling_window_years,
            horizon_years=horizon,
            hard_cutoff_year=hard_cutoff,
        )
        c_frame["iso3"] = str(iso3_val)
        country_frames.append(c_frame)

    panel = pd.concat(country_frames, ignore_index=True)
    panel = panel.merge(sov_countries, on="iso3", how="inner")

    # Apply origin window, config-driven minimum population floor, and target requirement
    mask = (
        (panel["year"] >= resolved_first_origin)
        & (panel["year"] <= resolved_max_origin)
        & panel["pop_origin_jan1"].notna()
        & (panel["pop_origin_jan1"] >= float(resolved_min_pop))
    )
    if require_target:
        mask = mask & panel["annualized_5y_growth_pct"].notna()

    panel = panel.loc[mask].copy()
    panel["year"] = panel["year"].astype("int64")

    # Ensure every declared feature column exists and enforce exact column ordering
    for col in feature_columns:
        if col not in panel.columns:
            panel[col] = np.nan

    ordered_cols = [*ID_COLUMNS, *feature_columns, *TARGET_COLUMNS]
    panel = (
        panel[ordered_cols].sort_values(["iso3", "year"], kind="mergesort").reset_index(drop=True)
    )

    return FeaturePanelResult(
        df=panel,
        id_columns=ID_COLUMNS,
        feature_columns=feature_columns,
        target_columns=TARGET_COLUMNS,
        excluded_lineage_indicators=excluded_lineage,
        hard_cutoff_year=hard_cutoff,
        horizon_years=horizon,
        min_population_persons=resolved_min_pop,
    )


def build_ml_feature_panel(
    store: PopIntelStore,
    *,
    sources_cfg: SourcesConfig | None = None,
    modeling_cfg: ModelingConfig | None = None,
    first_origin_year: int | None = None,
    max_origin_year: int | None = None,
    require_target: bool = True,
    min_population_persons: int | None = None,
) -> FeaturePanelResult:
    """Query strictly observed/estimated <= 2023 DuckDB tables and build the ML feature panel."""
    src_cfg = sources_cfg or load_sources_config()
    mod_cfg = modeling_cfg or load_modeling_config()
    hard_cutoff = mod_cfg.temporal_protocol.hard_observed_cutoff_year

    countries_df = store.query_df(
        """
        SELECT iso3, country_name, region, income_group, is_sovereign_entity
        FROM countries
        WHERE is_sovereign_entity = TRUE
        ORDER BY iso3
        """
    )

    excluded_lineage = _lineage_excluded_wb_indicators(src_cfg)
    wb_features = _eligible_wb_feature_indicators(src_cfg)
    needed_indicators = sorted(
        (set(_BASE_UN_FEATURE_INDICATORS) | set(wb_features) | {"population_jan1"})
        - set(excluded_lineage)
    )
    ind_placeholders = ", ".join("?" for _ in needed_indicators)

    demographics_df = store.query_df(
        f"""
        SELECT
            cd.iso3,
            cd.year,
            cd.indicator_id,
            cd.value,
            cd.observation_type,
            cd.source_id
        FROM country_demographics cd
        JOIN countries c ON cd.iso3 = c.iso3
        WHERE c.is_sovereign_entity = TRUE
          AND cd.observation_type IN ('observed', 'estimated')
          AND cd.year <= ?
          AND cd.variant = 'medium'
          AND cd.indicator_id IN ({ind_placeholders})
        ORDER BY cd.iso3, cd.year, cd.indicator_id
        """,
        [hard_cutoff, *needed_indicators],
    )

    # Pre-aggregate single-year cohorts to 3 age bands + adolescent ASFR inside DuckDB
    # (strictly <= hard_cutoff & observed/estimated) to keep DuckDB -> pandas transfer small.
    cohort_summary_df = store.query_df(
        """
        SELECT
            coh.iso3,
            coh.year,
            coh.observation_type,
            SUM(coh.population) AS pop_total,
            SUM(CASE WHEN coh.age_year <= 14 THEN coh.population ELSE 0.0 END) AS pop_0_14,
            SUM(
                CASE WHEN coh.age_year >= 15 AND coh.age_year <= 64
                     THEN coh.population ELSE 0.0 END
            ) AS pop_15_64,
            SUM(CASE WHEN coh.age_year >= 65 THEN coh.population ELSE 0.0 END) AS pop_65_plus,
            AVG(
                CASE WHEN coh.sex = 'F' AND coh.age_year >= 15 AND coh.age_year <= 19
                     THEN coh.asfr_per_1000 ELSE NULL END
            ) AS adolescent_fertility_rate
        FROM country_age_sex_cohorts coh
        JOIN countries c ON coh.iso3 = c.iso3
        WHERE c.is_sovereign_entity = TRUE
          AND coh.observation_type IN ('observed', 'estimated')
          AND coh.year <= ?
          AND coh.variant = 'medium'
        GROUP BY coh.iso3, coh.year, coh.observation_type
        ORDER BY coh.iso3, coh.year
        """,
        [hard_cutoff],
    )

    # Convert DuckDB pre-aggregated cohort summary into the minimal 4-age-band representation
    # accepted by build_feature_matrix_from_frames so all downstream math has a single code path.
    if cohort_summary_df.empty:
        cohorts_df = pd.DataFrame(
            columns=[
                "iso3",
                "year",
                "age_year",
                "sex",
                "population",
                "asfr_per_1000",
                "observation_type",
            ]
        )
    else:
        band_frames = [
            pd.DataFrame(
                {
                    "iso3": cohort_summary_df["iso3"],
                    "year": cohort_summary_df["year"],
                    "age_year": 5,
                    "sex": "M",
                    "population": cohort_summary_df["pop_0_14"],
                    "asfr_per_1000": np.nan,
                    "observation_type": cohort_summary_df["observation_type"],
                }
            ),
            pd.DataFrame(
                {
                    "iso3": cohort_summary_df["iso3"],
                    "year": cohort_summary_df["year"],
                    "age_year": 17,
                    "sex": "F",
                    "population": cohort_summary_df["pop_15_64"],
                    "asfr_per_1000": cohort_summary_df["adolescent_fertility_rate"],
                    "observation_type": cohort_summary_df["observation_type"],
                }
            ),
            pd.DataFrame(
                {
                    "iso3": cohort_summary_df["iso3"],
                    "year": cohort_summary_df["year"],
                    "age_year": 70,
                    "sex": "M",
                    "population": cohort_summary_df["pop_65_plus"],
                    "asfr_per_1000": np.nan,
                    "observation_type": cohort_summary_df["observation_type"],
                }
            ),
        ]
        cohorts_df = pd.concat(band_frames, ignore_index=True)

    return build_feature_matrix_from_frames(
        countries_df,
        demographics_df,
        cohorts_df,
        sources_cfg=src_cfg,
        modeling_cfg=mod_cfg,
        first_origin_year=first_origin_year,
        max_origin_year=max_origin_year,
        require_target=require_target,
        min_population_persons=min_population_persons,
    )


def _default_pre_holdout_max_origin(modeling_cfg: ModelingConfig) -> int:
    """Resolve pre-holdout screening ceiling so fold_3_holdout is never used for feature audit."""
    sealed_id = modeling_cfg.model_selection_policy.sealed_holdout_fold
    for fold in modeling_cfg.temporal_protocol.rolling_origin_folds:
        if fold.fold_id == sealed_id:
            return fold.train_origin_end
    return modeling_cfg.temporal_protocol.hard_observed_cutoff_year - (
        2 * modeling_cfg.temporal_protocol.forecast_horizon_years
    )


def _map_feature_to_shap_group(
    feature_name: str,
    shap_groups: dict[str, tuple[str, ...]],
) -> str | None:
    """Map a base or lagged/rolling feature name to its configured SHAP domain group."""
    for group_name, members in shap_groups.items():
        if feature_name in members:
            return group_name
    for group_name, members in shap_groups.items():
        for base in members:
            if feature_name.startswith((f"{base}_lag_", f"{base}_roll_mean_")):
                return group_name
    return None


def _compute_ols_vifs(
    x_matrix: np.ndarray,
    col_names: Sequence[str],
) -> dict[str, tuple[float | None, float | None, bool, bool]]:
    """Compute (r2, vif, is_constant, is_exact_collinear) for each column using NumPy OLS.

    Returns JSON-safe values only (never bare Infinity or NaN).
    """
    n_rows, n_cols = x_matrix.shape
    results: dict[str, tuple[float | None, float | None, bool, bool]] = {}
    if n_rows < 3 or n_cols == 0:
        for col in col_names:
            results[col] = (None, None, True, False)
        return results

    means = np.mean(x_matrix, axis=0)
    stds = np.std(x_matrix, axis=0)
    constant_mask = stds <= 1e-12

    active_indices = [i for i in range(n_cols) if not bool(constant_mask[i])]
    for i in range(n_cols):
        if bool(constant_mask[i]):
            results[col_names[i]] = (None, None, True, False)

    if len(active_indices) == 1:
        idx = active_indices[0]
        results[col_names[idx]] = (0.0, 1.0, False, False)
        return results

    if not active_indices:
        return results

    z = (x_matrix[:, active_indices] - means[active_indices]) / stds[active_indices]
    n_active = z.shape[1]
    ones = np.ones((n_rows, 1), dtype=np.float64)

    for pos, orig_idx in enumerate(active_indices):
        y = z[:, pos]
        other_cols = [j for j in range(n_active) if j != pos]
        x_other = np.hstack([ones, z[:, other_cols]])

        coef, _, _, _ = np.linalg.lstsq(x_other, y, rcond=None)
        y_hat = x_other @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))

        if ss_tot <= 1e-12:
            results[col_names[orig_idx]] = (None, None, True, False)
            continue

        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
        one_minus_r2 = 1.0 - r2
        if one_minus_r2 <= 1e-12:
            results[col_names[orig_idx]] = (1.0, None, False, True)
        else:
            vif_val = 1.0 / one_minus_r2
            if not math.isfinite(vif_val):
                results[col_names[orig_idx]] = (1.0, None, False, True)
            else:
                results[col_names[orig_idx]] = (round(r2, 6), round(vif_val, 4), False, False)

    return results


def run_vif_audit(
    panel: FeaturePanelResult,
    *,
    max_origin_year: int | None = None,
    feature_columns: Sequence[str] | None = None,
    include_high_missing_in_vif: bool = False,
    modeling_cfg: ModelingConfig | None = None,
    output_path: Path | None = None,
) -> CollinearityAuditReport:
    """Audit feature missingness and VIF strictly on pre-holdout origins without mutating panel.

    Parameters
    ----------
    panel:
        Output of ``build_ml_feature_panel()`` or ``build_feature_matrix_from_frames()``.
    max_origin_year:
        Upper origin-year bound for audit rows. Defaults to the sealed holdout's
        ``train_origin_end`` (2013) so ``fold_3_holdout`` (2018) is never used for screening.
    feature_columns:
        Optional subset of columns to audit (defaults to ``panel.feature_columns``).
    include_high_missing_in_vif:
        When False (default), features exceeding ``max_missing_rate_for_feature`` (0.40) are
        reported in missingness stats and flagged, but excluded from the VIF matrix so heavy
        median imputation does not distort collinearity estimates.
    output_path:
        Optional JSON output path (e.g., ``Path("reports/feature_collinearity.json")``).
    """
    mod_cfg = modeling_cfg or load_modeling_config()
    fg = mod_cfg.feature_governance
    resolved_max_origin = (
        _default_pre_holdout_max_origin(mod_cfg)
        if max_origin_year is None
        else int(max_origin_year)
    )
    if resolved_max_origin > panel.hard_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"max_origin_year={resolved_max_origin} exceeds hard_observed_cutoff_year="
            f"{panel.hard_cutoff_year}."
        )

    audited_cols = (
        tuple(panel.feature_columns) if feature_columns is None else tuple(feature_columns)
    )
    sub = panel.df.loc[panel.df["year"] <= resolved_max_origin].copy()
    n_rows = int(len(sub))
    n_countries = int(sub["iso3"].nunique()) if n_rows > 0 else 0

    missing_meta: dict[str, tuple[int, float, bool]] = {}
    vif_candidate_cols: list[str] = []

    for col in audited_cols:
        series = sub[col].astype("float64") if n_rows > 0 else pd.Series(dtype="float64")
        miss_count = int(series.isna().sum())
        miss_rate = (float(miss_count) / float(n_rows)) if n_rows > 0 else 0.0
        high_miss = miss_rate > fg.max_missing_rate_for_feature
        missing_meta[col] = (miss_count, round(miss_rate, 6), high_miss)

        if n_rows > 0 and miss_count < n_rows and (include_high_missing_in_vif or not high_miss):
            vif_candidate_cols.append(col)

    # Local median-imputed matrix strictly for VIF calculation (panel.df is never mutated)
    vif_results: dict[str, tuple[float | None, float | None, bool, bool]] = {}
    if vif_candidate_cols and n_rows >= 3:
        local_mat = np.empty((n_rows, len(vif_candidate_cols)), dtype=np.float64)
        for idx, col in enumerate(vif_candidate_cols):
            arr = sub[col].to_numpy(dtype=np.float64, copy=True)
            finite_mask = np.isfinite(arr)
            median_val = float(np.median(arr[finite_mask])) if bool(finite_mask.any()) else 0.0
            arr[~finite_mask] = median_val
            local_mat[:, idx] = arr
        vif_results = _compute_ols_vifs(local_mat, vif_candidate_cols)

    reports: list[VifFeatureReport] = []
    high_missing_list: list[str] = []
    high_vif_list: list[str] = []
    exact_collinear_list: list[str] = []

    for col in audited_cols:
        miss_count, miss_rate, high_miss = missing_meta[col]
        if high_miss:
            high_missing_list.append(col)

        included_in_vif = col in vif_results
        r2_val, vif_val, is_const, is_exact = vif_results.get(col, (None, None, False, False))
        flagged_vif = is_exact or (vif_val is not None and vif_val > fg.max_vif_warning_threshold)
        if flagged_vif:
            high_vif_list.append(col)
        if is_exact:
            exact_collinear_list.append(col)

        reports.append(
            VifFeatureReport(
                feature=col,
                shap_domain_group=_map_feature_to_shap_group(col, fg.shap_domain_groups),
                total_rows=n_rows,
                missing_count=miss_count,
                missing_rate=miss_rate,
                flagged_high_missing=high_miss,
                included_in_vif=included_in_vif,
                r2_against_other_features=r2_val,
                vif=vif_val,
                is_constant=is_const,
                is_exact_collinear=is_exact,
                flagged_high_vif=flagged_vif,
            )
        )

    audit = CollinearityAuditReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        hard_cutoff_year=panel.hard_cutoff_year,
        max_origin_year_audited=resolved_max_origin,
        min_population_persons=panel.min_population_persons,
        rows_audited=n_rows,
        countries_audited=n_countries,
        max_missing_rate_threshold=fg.max_missing_rate_for_feature,
        max_vif_warning_threshold=fg.max_vif_warning_threshold,
        features_audited_count=len(reports),
        high_missing_features=tuple(high_missing_list),
        high_vif_features=tuple(high_vif_list),
        exact_collinear_features=tuple(exact_collinear_list),
        features=tuple(reports),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp_path.write_text(audit.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)

    return audit
