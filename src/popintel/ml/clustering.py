"""Exploratory demographic clustering and Historical Demographic Twin Finder (T4.7 / MODEL-05).

Implements ``docs/TRD.md`` §5 and ``configs/modeling.yaml`` clustering rules:
- Clustering: applies ``SimpleImputer(median)`` -> ``PowerTransformer(yeo-johnson)`` ->
  ``RobustScaler()`` on the 8 TRD §5 features strictly over observed ``<= 2023`` sovereign
  countries (never raw unscaled K-Means). Benchmarks built-in ``sklearn.cluster.HDBSCAN``,
  ``GaussianMixture`` (BIC), and ``KMeans`` (Silhouette + Davies-Bouldin) with fixed
  ``random_state = 42``. All clusters are explicitly labeled ``"exploratory_profile_not_causal"``.
- Demographic Twin Finder: matches standardized 20-year trajectories over
  ``(tfr, median_age, dependency_ratio_total, urban_population_pct)`` strictly across
  contiguous calendar-year windows with zero missing trajectory values, excluding the target
  country itself and restricting twin window ends to ``T' <= 2003`` so all 20-year post-match
  outcomes are 100% observed (``<= 2023``).
"""

from __future__ import annotations

import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from popintel.config import ModelingConfig, load_modeling_config
from popintel.exceptions import (
    InsufficientDataError,
    NotReadyError,
    ProjectedDataForbiddenError,
    UnknownCountryCodeError,
)

FloatArray = npt.NDArray[np.float64]

DEFAULT_CLUSTERING_SUMMARY_PATH = Path("reports/clustering_summary.json")

EXPLORATORY_PROFILE_LABEL = "exploratory_profile_not_causal"

CLUSTERING_DISCLAIMER = (
    "Exploratory demographic profiles derived from cross-sectional statistical clustering "
    "(Yeo-Johnson + RobustScaler); cluster memberships summarize observed co-variation and "
    "do not represent causal mechanisms or fixed developmental stages."
)

TWIN_DISCLAIMER = (
    "Historical demographic twins are descriptive trajectory analogs based on standardized "
    "20-year distance across observed indicators; subsequent 20-year outcomes of twin "
    "countries illustrate historical pathways and are not causal predictions or deterministic "
    "forecasts for the target country."
)

CLUSTERING_FEATURES: tuple[str, ...] = (
    "tfr",
    "median_age",
    "life_expectancy_both",
    "net_migration_rate_per_1000",
    "past_5y_growth_pct",
    "gdp_per_capita_ppp_const",
    "urban_population_pct",
    "dependency_ratio_total",
)


# ---------------------------------------------------------------------------
# Frozen Pydantic v2 output models (T4.8 API-ready)
# ---------------------------------------------------------------------------


class ClusterAlgorithmMetrics(BaseModel):
    """Benchmark score summary for one clustering algorithm / k value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    algorithm: str
    selected_k: int | None = None
    n_clusters: int
    n_outliers: int = 0
    silhouette_score: float | None = None
    davies_bouldin_score: float | None = None
    bic: float | None = None


class ClusterProfileSummary(BaseModel):
    """Descriptive exploratory profile for a single cluster ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    algorithm: str
    cluster_id: int
    profile_label: str
    country_count: int
    sample_countries: tuple[str, ...]
    median_features: dict[str, float | None]


class CountryClusterAssignment(BaseModel):
    """Per-country exploratory cluster assignment across HDBSCAN, GMM, and KMeans."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iso3: str
    country_name: str
    region: str
    income_group: str | None = None
    hdbscan_cluster: int
    hdbscan_is_outlier: bool
    gmm_cluster: int
    kmeans_cluster: int
    raw_features: dict[str, float | None]


class DemographicClusteringResult(BaseModel):
    """Complete exploratory clustering benchmark and country assignment payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    reference_year: int
    n_countries: int
    features_used: tuple[str, ...]
    preprocessing: str
    exploratory_label: str = EXPLORATORY_PROFILE_LABEL
    disclaimer: str = CLUSTERING_DISCLAIMER
    hdbscan_benchmark: ClusterAlgorithmMetrics
    gmm_benchmark: ClusterAlgorithmMetrics
    kmeans_benchmark: ClusterAlgorithmMetrics
    gmm_k_curve: tuple[ClusterAlgorithmMetrics, ...]
    kmeans_k_curve: tuple[ClusterAlgorithmMetrics, ...]
    hdbscan_outliers: tuple[str, ...]
    hdbscan_profiles: tuple[ClusterProfileSummary, ...]
    gmm_profiles: tuple[ClusterProfileSummary, ...]
    kmeans_profiles: tuple[ClusterProfileSummary, ...]
    assignments: tuple[CountryClusterAssignment, ...]


class TrajectoryPoint(BaseModel):
    """Single annual point along a 20-year standardized demographic trajectory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    year: int
    tfr: float
    median_age: float
    dependency_ratio_total: float
    urban_population_pct: float


class TwinObservedOutcome(BaseModel):
    """Observed 20-year post-match evolution (strictly <= 2023, nullable GDP)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome_start_year: int
    outcome_end_year: int
    tfr_start: float | None = None
    tfr_end: float | None = None
    tfr_delta: float | None = None
    median_age_start: float | None = None
    median_age_end: float | None = None
    median_age_delta: float | None = None
    dependency_ratio_start: float | None = None
    dependency_ratio_end: float | None = None
    dependency_ratio_delta: float | None = None
    working_age_share_start_pct: float | None = None
    working_age_share_end_pct: float | None = None
    working_age_share_delta_pp: float | None = None
    urban_pct_start: float | None = None
    urban_pct_end: float | None = None
    urban_pct_delta_pp: float | None = None
    gdp_per_capita_start: float | None = None
    gdp_per_capita_end: float | None = None
    gdp_per_capita_delta: float | None = None
    population_change_pct: float | None = None


class DemographicTwinMatch(BaseModel):
    """One historical demographic twin country-window and its observed 20-year outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int
    twin_iso3: str
    twin_country_name: str
    window_start: int
    window_end: int
    distance_score: float
    matched_trajectory: tuple[TrajectoryPoint, ...]
    observed_20y_outcome: TwinObservedOutcome


class DemographicTwinResult(BaseModel):
    """Complete Historical Demographic Twin Finder output (T4.7 / T4.8 API-ready)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_iso3: str
    target_country_name: str
    reference_year: int
    target_window: tuple[int, int]
    window_years: int
    max_twin_end_year: int
    twin_features: tuple[str, ...]
    metric: str
    disclaimer: str = TWIN_DISCLAIMER
    target_trajectory: tuple[TrajectoryPoint, ...]
    twins: tuple[DemographicTwinMatch, ...]


# ---------------------------------------------------------------------------
# Internal guards & helpers
# ---------------------------------------------------------------------------


def _assert_observed_only(
    df: pd.DataFrame,
    *,
    hard_cutoff_year: int,
    allowed_observation_types: frozenset[str],
) -> None:
    if df.empty:
        return
    if "year" in df.columns:
        max_yr = int(df["year"].max())
        if max_yr > hard_cutoff_year:
            raise ProjectedDataForbiddenError(
                f"Input panel contains year={max_yr} > hard_observed_cutoff_year="
                f"{hard_cutoff_year}. Projected years are forbidden in clustering/twins."
            )
    if "observation_type" in df.columns:
        obs = {str(v) for v in df["observation_type"].dropna().unique().tolist()}
        disallowed = sorted(obs - allowed_observation_types)
        if disallowed:
            raise ProjectedDataForbiddenError(
                f"Input panel contains disallowed observation_type(s) {disallowed}."
            )


def _finite_float_or_none(value: Any, *, decimals: int = 4) -> float | None:
    if value is None:
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, decimals)


def _safe_delta(start: float | None, end: float | None, *, decimals: int = 4) -> float | None:
    if start is None or end is None:
        return None
    return round(end - start, decimals)


def _safe_cluster_metrics(
    x_scaled: FloatArray,
    labels: npt.NDArray[np.int64],
    *,
    exclude_noise: bool = False,
) -> tuple[float | None, float | None]:
    """Safely compute Silhouette and Davies-Bouldin, returning (None, None) on degenerate splits."""
    if exclude_noise:
        mask = labels >= 0
        x_eval = x_scaled[mask]
        y_eval = labels[mask]
    else:
        x_eval = x_scaled
        y_eval = labels

    n_samples = int(len(y_eval))
    unique_labels = np.unique(y_eval)
    n_clusters = int(len(unique_labels))
    if n_clusters < 2 or n_samples <= n_clusters:
        return None, None

    from sklearn.metrics import davies_bouldin_score, silhouette_score

    sil = float(silhouette_score(x_eval, y_eval))
    db = float(davies_bouldin_score(x_eval, y_eval))
    return (
        round(sil, 6) if math.isfinite(sil) else None,
        round(db, 6) if math.isfinite(db) else None,
    )


def _describe_cluster_profile(
    cluster_id: int,
    medians: dict[str, float | None],
) -> str:
    if cluster_id == -1:
        return "Outlier / distinct demographic profile (HDBSCAN noise)"
    tfr = medians.get("tfr")
    med_age = medians.get("median_age")
    nmr = medians.get("net_migration_rate_per_1000")
    if nmr is not None and abs(nmr) >= 10.0:
        return "High-migration outlier regime (exploratory)"
    if tfr is not None and tfr >= 3.2:
        return "High-fertility youthful regime (exploratory)"
    if med_age is not None and med_age >= 38.0:
        return "Low-fertility aging regime (exploratory)"
    if tfr is not None and tfr <= 2.1:
        return "Near/below-replacement mature regime (exploratory)"
    return "Transitioning mid-fertility regime (exploratory)"


def _build_cluster_profiles(
    algorithm: str,
    df: pd.DataFrame,
    labels: npt.NDArray[np.int64],
    feature_cols: tuple[str, ...],
) -> tuple[ClusterProfileSummary, ...]:
    profiles: list[ClusterProfileSummary] = []
    for cid in sorted(int(v) for v in np.unique(labels)):
        mask = labels == cid
        sub = df.iloc[np.flatnonzero(mask)]
        medians: dict[str, float | None] = {}
        for col in feature_cols:
            arr = sub[col].to_numpy(dtype=np.float64, copy=False)
            fin = arr[np.isfinite(arr)]
            medians[col] = round(float(np.median(fin)), 4) if fin.size > 0 else None
        sample_isos = tuple(sorted(sub["iso3"].astype(str).tolist())[:5])
        profiles.append(
            ClusterProfileSummary(
                algorithm=algorithm,
                cluster_id=cid,
                profile_label=_describe_cluster_profile(cid, medians),
                country_count=int(len(sub)),
                sample_countries=sample_isos,
                median_features=medians,
            )
        )
    return tuple(profiles)


# ---------------------------------------------------------------------------
# Exploratory Demographic Regime Clustering
# ---------------------------------------------------------------------------


def run_demographic_clustering(
    panel_df: pd.DataFrame,
    *,
    reference_year: int = 2023,
    modeling_cfg: ModelingConfig | None = None,
    output_path: Path | None = None,
) -> DemographicClusteringResult:
    """Run Yeo-Johnson + RobustScaler exploratory clustering (HDBSCAN, GMM, KMeans)."""
    cfg = modeling_cfg or load_modeling_config()
    tp = cfg.temporal_protocol
    cl_cfg = cfg.clustering
    seed = cfg.random_seed

    if reference_year > tp.hard_observed_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"Clustering reference_year={reference_year} exceeds "
            f"hard_observed_cutoff_year={tp.hard_observed_cutoff_year}."
        )
    _assert_observed_only(
        panel_df,
        hard_cutoff_year=tp.hard_observed_cutoff_year,
        allowed_observation_types=frozenset(tp.allowed_observation_types),
    )

    missing_cols = [c for c in ("iso3", "year", *CLUSTERING_FEATURES) if c not in panel_df.columns]
    if missing_cols:
        raise ValueError(f"Clustering panel missing required columns: {missing_cols}")

    sub = (
        panel_df.loc[panel_df["year"] == reference_year]
        .sort_values("iso3", kind="mergesort")
        .drop_duplicates(subset=["iso3"], keep="last")
        .reset_index(drop=True)
    )
    n_countries = int(len(sub))
    if n_countries < 4:
        raise InsufficientDataError(
            f"Need at least 4 sovereign countries at year={reference_year} for clustering, "
            f"got {n_countries}."
        )

    try:
        from sklearn.cluster import HDBSCAN, KMeans
        from sklearn.impute import SimpleImputer
        from sklearn.mixture import GaussianMixture
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PowerTransformer, RobustScaler
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (scikit-learn) are required for dynamic clustering.",
            details={"missing_dependency": "scikit-learn"},
        ) from exc

    x_raw = np.asarray(
        sub[list(CLUSTERING_FEATURES)].to_numpy(dtype=np.float64, copy=True),
        dtype=np.float64,
    )
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False)),
            ("robust_scaler", RobustScaler()),
        ]
    )
    x_scaled = np.asarray(prep.fit_transform(x_raw), dtype=np.float64)

    # 1. Built-in sklearn.cluster.HDBSCAN
    min_cluster_size = min(max(3, n_countries // 20), max(3, n_countries - 1))
    min_samples = min(3, min_cluster_size)
    hdb = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    hdb_labels = np.asarray(hdb.fit_predict(x_scaled), dtype=np.int64)
    hdb_n_outliers = int(np.sum(hdb_labels == -1))
    hdb_n_clusters = int(len({int(v) for v in hdb_labels if v >= 0}))
    hdb_sil, hdb_db = _safe_cluster_metrics(x_scaled, hdb_labels, exclude_noise=True)
    hdb_metrics = ClusterAlgorithmMetrics(
        algorithm="hdbscan",
        selected_k=None,
        n_clusters=hdb_n_clusters,
        n_outliers=hdb_n_outliers,
        silhouette_score=hdb_sil,
        davies_bouldin_score=hdb_db,
        bic=None,
    )

    valid_ks = [int(k) for k in cl_cfg.kmeans_k_range if 2 <= int(k) < n_countries]
    if not valid_ks:
        valid_ks = [min(2, n_countries - 1)]

    # 2. GaussianMixture selected by lowest BIC (fixed random_state=42)
    gmm_curve: list[ClusterAlgorithmMetrics] = []
    best_gmm_bic = float("inf")
    best_gmm_metrics: ClusterAlgorithmMetrics | None = None
    best_gmm_labels = np.zeros(n_countries, dtype=np.int64)

    for k in valid_ks:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-5,
            n_init=3,
            random_state=seed,
        )
        labels_k = np.asarray(gmm.fit_predict(x_scaled), dtype=np.int64)
        bic_val = float(gmm.bic(x_scaled))
        sil_k, db_k = _safe_cluster_metrics(x_scaled, labels_k, exclude_noise=False)
        m_k = ClusterAlgorithmMetrics(
            algorithm="gmm",
            selected_k=k,
            n_clusters=int(len(np.unique(labels_k))),
            n_outliers=0,
            silhouette_score=sil_k,
            davies_bouldin_score=db_k,
            bic=round(bic_val, 4) if math.isfinite(bic_val) else None,
        )
        gmm_curve.append(m_k)
        if bic_val < best_gmm_bic:
            best_gmm_bic = bic_val
            best_gmm_metrics = m_k
            best_gmm_labels = labels_k

    assert best_gmm_metrics is not None

    # 3. KMeans baseline selected by highest Silhouette (fixed random_state=42)
    km_curve: list[ClusterAlgorithmMetrics] = []
    best_km_sil = -float("inf")
    best_km_metrics: ClusterAlgorithmMetrics | None = None
    best_km_labels = np.zeros(n_countries, dtype=np.int64)

    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels_k = np.asarray(km.fit_predict(x_scaled), dtype=np.int64)
        sil_k, db_k = _safe_cluster_metrics(x_scaled, labels_k, exclude_noise=False)
        m_k = ClusterAlgorithmMetrics(
            algorithm="kmeans_baseline",
            selected_k=k,
            n_clusters=int(len(np.unique(labels_k))),
            n_outliers=0,
            silhouette_score=sil_k,
            davies_bouldin_score=db_k,
            bic=None,
        )
        km_curve.append(m_k)
        score_rank = sil_k if sil_k is not None else -float("inf")
        if score_rank > best_km_sil or best_km_metrics is None:
            best_km_sil = score_rank
            best_km_metrics = m_k
            best_km_labels = labels_k

    assert best_km_metrics is not None

    outliers = tuple(
        sorted(str(sub.iloc[i]["iso3"]) for i in range(n_countries) if int(hdb_labels[i]) == -1)
    )

    assignments: list[CountryClusterAssignment] = []
    for i in range(n_countries):
        row = sub.iloc[i]
        raw_inc = row.get("income_group")
        inc_str = str(raw_inc) if isinstance(raw_inc, str) and raw_inc.strip() else None
        raw_feats = {col: _finite_float_or_none(row[col]) for col in CLUSTERING_FEATURES}
        assignments.append(
            CountryClusterAssignment(
                iso3=str(row["iso3"]),
                country_name=str(row.get("country_name", row["iso3"])),
                region=str(row.get("region", "Unknown")),
                income_group=inc_str,
                hdbscan_cluster=int(hdb_labels[i]),
                hdbscan_is_outlier=(int(hdb_labels[i]) == -1),
                gmm_cluster=int(best_gmm_labels[i]),
                kmeans_cluster=int(best_km_labels[i]),
                raw_features=raw_feats,
            )
        )

    result = DemographicClusteringResult(
        generated_at_utc=datetime.now(UTC).isoformat(),
        reference_year=int(reference_year),
        n_countries=n_countries,
        features_used=CLUSTERING_FEATURES,
        preprocessing=cl_cfg.preprocessing,
        exploratory_label=EXPLORATORY_PROFILE_LABEL,
        disclaimer=CLUSTERING_DISCLAIMER,
        hdbscan_benchmark=hdb_metrics,
        gmm_benchmark=best_gmm_metrics,
        kmeans_benchmark=best_km_metrics,
        gmm_k_curve=tuple(gmm_curve),
        kmeans_k_curve=tuple(km_curve),
        hdbscan_outliers=outliers,
        hdbscan_profiles=_build_cluster_profiles("hdbscan", sub, hdb_labels, CLUSTERING_FEATURES),
        gmm_profiles=_build_cluster_profiles("gmm", sub, best_gmm_labels, CLUSTERING_FEATURES),
        kmeans_profiles=_build_cluster_profiles(
            "kmeans_baseline",
            sub,
            best_km_labels,
            CLUSTERING_FEATURES,
        ),
        assignments=tuple(assignments),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".json.tmp")
        tmp.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, output_path)

    return result


# ---------------------------------------------------------------------------
# Historical Demographic Twin Finder (MODEL-05)
# ---------------------------------------------------------------------------


def _build_trajectory_points(
    sub_df: pd.DataFrame,
    years_window: list[int],
) -> tuple[TrajectoryPoint, ...]:
    indexed = sub_df.set_index("year")
    pts: list[TrajectoryPoint] = []
    for yr in years_window:
        row = indexed.loc[yr]
        pts.append(
            TrajectoryPoint(
                year=yr,
                tfr=round(float(row["tfr"]), 4),
                median_age=round(float(row["median_age"]), 4),
                dependency_ratio_total=round(float(row["dependency_ratio_total"]), 4),
                urban_population_pct=round(float(row["urban_population_pct"]), 4),
            )
        )
    return tuple(pts)


def _extract_observed_outcome(
    sub_df: pd.DataFrame,
    *,
    start_year: int,
    end_year: int,
) -> TwinObservedOutcome:
    indexed = sub_df.set_index("year")
    r0 = indexed.loc[start_year]
    r1 = indexed.loc[end_year]

    tfr0 = _finite_float_or_none(r0.get("tfr"))
    tfr1 = _finite_float_or_none(r1.get("tfr"))
    ma0 = _finite_float_or_none(r0.get("median_age"))
    ma1 = _finite_float_or_none(r1.get("median_age"))
    dr0 = _finite_float_or_none(r0.get("dependency_ratio_total"))
    dr1 = _finite_float_or_none(r1.get("dependency_ratio_total"))
    ws0 = _finite_float_or_none(r0.get("age_15_64_pct"))
    ws1 = _finite_float_or_none(r1.get("age_15_64_pct"))
    urb0 = _finite_float_or_none(r0.get("urban_population_pct"))
    urb1 = _finite_float_or_none(r1.get("urban_population_pct"))
    gdp0 = _finite_float_or_none(r0.get("gdp_per_capita_ppp_const"), decimals=2)
    gdp1 = _finite_float_or_none(r1.get("gdp_per_capita_ppp_const"), decimals=2)

    pop_col = "pop_origin_jan1" if "pop_origin_jan1" in indexed.columns else "population_jan1"
    p0 = _finite_float_or_none(r0.get(pop_col), decimals=2)
    p1 = _finite_float_or_none(r1.get(pop_col), decimals=2)
    pop_chg = (
        round(100.0 * (p1 / p0 - 1.0), 4)
        if (p0 is not None and p1 is not None and p0 > 0.0)
        else None
    )

    return TwinObservedOutcome(
        outcome_start_year=start_year,
        outcome_end_year=end_year,
        tfr_start=tfr0,
        tfr_end=tfr1,
        tfr_delta=_safe_delta(tfr0, tfr1),
        median_age_start=ma0,
        median_age_end=ma1,
        median_age_delta=_safe_delta(ma0, ma1),
        dependency_ratio_start=dr0,
        dependency_ratio_end=dr1,
        dependency_ratio_delta=_safe_delta(dr0, dr1),
        working_age_share_start_pct=ws0,
        working_age_share_end_pct=ws1,
        working_age_share_delta_pp=_safe_delta(ws0, ws1),
        urban_pct_start=urb0,
        urban_pct_end=urb1,
        urban_pct_delta_pp=_safe_delta(urb0, urb1),
        gdp_per_capita_start=gdp0,
        gdp_per_capita_end=gdp1,
        gdp_per_capita_delta=_safe_delta(gdp0, gdp1, decimals=2),
        population_change_pct=pop_chg,
    )


def find_demographic_twins(
    panel_df: pd.DataFrame,
    *,
    iso3: str,
    reference_year: int = 2023,
    top_k: int = 3,
    modeling_cfg: ModelingConfig | None = None,
) -> DemographicTwinResult:
    """Find top-k historical 20-year Demographic Twins with observed 20-year outcomes <= 2023."""
    cfg = modeling_cfg or load_modeling_config()
    tp = cfg.temporal_protocol
    cl_cfg = cfg.clustering
    window = cl_cfg.twin_trajectory_window_years
    twin_features = cl_cfg.twin_features
    max_twin_end = cl_cfg.twin_max_end_year

    if reference_year > tp.hard_observed_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"Twin reference_year={reference_year} exceeds "
            f"hard_observed_cutoff_year={tp.hard_observed_cutoff_year}."
        )
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if max_twin_end + window > tp.hard_observed_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"twin_max_end_year ({max_twin_end}) + window ({window}) exceeds "
            f"hard_observed_cutoff_year ({tp.hard_observed_cutoff_year})."
        )

    _assert_observed_only(
        panel_df,
        hard_cutoff_year=tp.hard_observed_cutoff_year,
        allowed_observation_types=frozenset(tp.allowed_observation_types),
    )

    missing_cols = [c for c in ("iso3", "year", *twin_features) if c not in panel_df.columns]
    if missing_cols:
        raise ValueError(f"Twin panel missing required columns: {missing_cols}")

    code = iso3.strip().upper()
    all_isos = set(panel_df["iso3"].astype(str).str.upper().unique().tolist())
    if code not in all_isos:
        raise UnknownCountryCodeError(f"Country {code!r} not found in observed ML panel.")

    # Compute standardization statistics strictly on observed <= 2023 panel values
    feat_list = list(twin_features)
    means = np.empty(len(feat_list), dtype=np.float64)
    stds = np.empty(len(feat_list), dtype=np.float64)
    for idx, col in enumerate(feat_list):
        arr = panel_df[col].to_numpy(dtype=np.float64, copy=False)
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            raise InsufficientDataError(
                f"Feature {col!r} has zero finite values for twin matching."
            )
        means[idx] = float(np.mean(fin))
        std_val = float(np.std(fin))
        stds[idx] = std_val if std_val > 1e-12 else 1.0

    # Deduplicate and sort once across the entire panel so candidate scanning uses pure NumPy
    work = panel_df.copy()
    work["_iso3_upper"] = work["iso3"].astype(str).str.strip().str.upper()
    work = (
        work.sort_values(["_iso3_upper", "year"], kind="mergesort")
        .drop_duplicates(subset=["_iso3_upper", "year"], keep="last")
        .reset_index(drop=True)
    )

    iso_arr = work["_iso3_upper"].to_numpy()
    year_arr = work["year"].to_numpy(dtype=np.int64)
    vals_all = np.asarray(work[feat_list].to_numpy(dtype=np.float64, copy=False), dtype=np.float64)
    z_all = (vals_all - means[None, :]) / stds[None, :]
    finite_rows = np.all(np.isfinite(vals_all), axis=1)

    # Locate contiguous [start, end) slice boundaries per country in O(N)
    change_idx = np.flatnonzero(iso_arr[1:] != iso_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(iso_arr)]))

    # Extract strictly contiguous W-year target window [T - W + 1 .. T] with zero NaNs
    target_start = reference_year - window + 1
    target_years = list(range(target_start, reference_year + 1))

    target_slice: tuple[int, int] | None = None
    for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=True):
        if str(iso_arr[s_idx]) == code:
            target_slice = (s_idx, e_idx)
            break
    assert target_slice is not None

    t_s, t_e = target_slice
    t_years = year_arr[t_s:t_e]
    t_pos_start = int(np.searchsorted(t_years, target_start))
    t_pos_end = int(np.searchsorted(t_years, reference_year))
    if (
        t_pos_start >= len(t_years)
        or t_pos_end >= len(t_years)
        or int(t_years[t_pos_start]) != target_start
        or int(t_years[t_pos_end]) != reference_year
        or (t_pos_end - t_pos_start + 1) != window
    ):
        raise InsufficientDataError(
            f"Target country {code!r} lacks a contiguous {window}-year window "
            f"[{target_start}..{reference_year}]."
        )

    target_finite = finite_rows[t_s + t_pos_start : t_s + t_pos_end + 1]
    if target_finite.size != window or not bool(np.all(target_finite)):
        raise InsufficientDataError(
            f"Target country {code!r} has missing values in {twin_features} over "
            f"[{target_start}..{reference_year}]."
        )

    z_target = z_all[t_s + t_pos_start : t_s + t_pos_end + 1]
    target_sub = work.iloc[t_s:t_e]
    target_name = (
        str(target_sub["country_name"].iloc[-1]) if "country_name" in target_sub.columns else code
    )

    # Vectorized scan of every eligible historical window (contiguous, zero NaNs, end <= 2003)
    best_per_country: list[tuple[float, str, int, int, int]] = []
    n_feats = len(feat_list)

    for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=True):
        cand_iso = str(iso_arr[s_idx])
        if cl_cfg.twin_exclude_same_country and cand_iso == code:
            continue

        n_c = e_idx - s_idx
        if n_c < window:
            continue

        c_years = year_arr[s_idx:e_idx]
        c_finite = finite_rows[s_idx:e_idx]
        c_z = z_all[s_idx:e_idx]

        # Candidate windows ending at index i (i >= window - 1) have start index i - window + 1
        end_indices = np.arange(window - 1, n_c, dtype=np.int64)
        start_indices = end_indices - (window - 1)
        end_years = c_years[end_indices]
        start_years = c_years[start_indices]

        # Contiguous calendar years + end <= max_twin_end + observed outcome_end exists in c_years
        outcome_ends = end_years + window
        out_pos = np.searchsorted(c_years, outcome_ends)
        out_in_bounds = out_pos < n_c
        out_exists = np.zeros(end_indices.size, dtype=bool)
        if np.any(out_in_bounds):
            out_exists[out_in_bounds] = (
                c_years[out_pos[out_in_bounds]] == outcome_ends[out_in_bounds]
            )

        # Prefix sum of finite_rows checks all W rows in each window are finite in O(n_c)
        prefix_fin = np.concatenate(([0], np.cumsum(c_finite, dtype=np.int64)))
        win_fin_counts = prefix_fin[end_indices + 1] - prefix_fin[start_indices]

        valid_mask = (
            (end_years <= max_twin_end)
            & (outcome_ends <= tp.hard_observed_cutoff_year)
            & ((end_years - start_years) == (window - 1))
            & out_exists
            & (win_fin_counts == window)
        )
        valid_starts = start_indices[valid_mask]
        if valid_starts.size == 0:
            continue

        # Gather all valid (M, W, F) windows in one vectorized NumPy batch and compute L2 norm
        offsets = np.arange(window, dtype=np.int64)[None, :]
        win_idx = valid_starts[:, None] + offsets
        cand_windows = c_z[win_idx].reshape(valid_starts.size, window, n_feats)
        diff = cand_windows - z_target[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=(1, 2)))

        best_local = int(np.argmin(dists))
        best_dist = float(dists[best_local])
        best_end = int(c_years[int(valid_starts[best_local]) + window - 1])
        best_per_country.append((best_dist, cand_iso, best_end, s_idx, e_idx))

    if not best_per_country:
        raise InsufficientDataError(
            f"No eligible historical {window}-year twin windows (end <= {max_twin_end}) "
            f"found for {code!r}."
        )

    best_per_country.sort(key=lambda item: (item[0], item[1], item[2]))
    selected = best_per_country[:top_k]

    matches: list[DemographicTwinMatch] = []
    for rank_idx, (dist, cand_iso, win_end, s_idx, e_idx) in enumerate(selected, start=1):
        c_df = work.iloc[s_idx:e_idx]
        win_start = win_end - window + 1
        win_years = list(range(win_start, win_end + 1))
        cand_name = (
            str(c_df["country_name"].iloc[-1]) if "country_name" in c_df.columns else cand_iso
        )
        matches.append(
            DemographicTwinMatch(
                rank=rank_idx,
                twin_iso3=cand_iso,
                twin_country_name=cand_name,
                window_start=win_start,
                window_end=win_end,
                distance_score=round(dist, 6),
                matched_trajectory=_build_trajectory_points(c_df, win_years),
                observed_20y_outcome=_extract_observed_outcome(
                    c_df,
                    start_year=win_end,
                    end_year=win_end + window,
                ),
            )
        )

    return DemographicTwinResult(
        target_iso3=code,
        target_country_name=target_name,
        reference_year=int(reference_year),
        target_window=(target_start, int(reference_year)),
        window_years=window,
        max_twin_end_year=max_twin_end,
        twin_features=twin_features,
        metric=cl_cfg.twin_metric,
        disclaimer=TWIN_DISCLAIMER,
        target_trajectory=_build_trajectory_points(target_sub, target_years),
        twins=tuple(matches),
    )
