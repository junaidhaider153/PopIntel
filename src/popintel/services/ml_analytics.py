"""Shared Phase 3 ML, global snapshot, twins, and clustering service layer (T4.8 / API-01).

Transport-agnostic functions consumed identically by FastAPI (``api/app.py``), Phase 4 Agent
tools, and Phase 5 FastMCP tools. Enforces hard <= 2023 observed cutoffs on all ML endpoints
and keeps in-process panel caching isolated from ``:memory:`` test stores.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from popintel.analytics.accounting import classify_growth_rate
from popintel.config import load_modeling_config, load_sources_config, resolve_repo_root
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    NotReadyError,
    ProjectedDataForbiddenError,
    UnknownCountryCodeError,
    UnknownIndicatorError,
)
from popintel.features.builder import FeaturePanelResult, build_ml_feature_panel
from popintel.ml.clustering import (
    DemographicClusteringResult,
    DemographicTwinResult,
    find_demographic_twins,
    run_demographic_clustering,
)
from popintel.ml.conformal import (
    GROWTH_CLASS_LABELS,
    ConformalRegressionBundle,
    SealedHoldoutConformalReport,
    predict_derived_class_probabilities,
)
from popintel.ml.explain import (
    NON_CAUSAL_DISCLAIMER,
    HoldoutExplainabilitySummary,
    compute_grouped_ridge_attributions,
    compute_grouped_tree_shap,
)
from popintel.ml.registry import (
    ModelRegistryRecord,
    get_active_model_record,
    load_verified_model_artifact,
)
from popintel.ml.train import FrozenModelSelection
from popintel.models import (
    Envelope,
    GroupedAttributionBlock,
    IndicatorSnapshotData,
    IndicatorSnapshotItem,
    MlBenchmarksData,
    MlPredictData,
    MlPredictRequest,
    MlTwinsRequest,
)
from popintel.services.catalog import (
    build_provenance,
    fetch_lineage_warnings,
    resolve_indicator_alias,
)

DEFAULT_REPORTS_DIR = resolve_repo_root() / "reports"

_PANEL_CACHE_LOCK = threading.Lock()
_PANEL_CACHE: dict[tuple[str, int], FeaturePanelResult] = {}

_TWINS_PANEL_CACHE_LOCK = threading.Lock()
_TWINS_PANEL_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}


def _build_twins_panel_df(store: PopIntelStore) -> pd.DataFrame:
    """Build the slim <= 2023 observed panel for Demographic Twins directly in DuckDB SQL.

    Applies the exact same sovereign, ``non_sovereign_iso3``, ``min_population_for_ml_persons``
    (>= 1,000,000), ``observation_type IN ('observed', 'estimated')``, and
    ``first_origin_year <= year <= hard_observed_cutoff_year`` filters as
    :func:`popintel.features.builder.build_ml_feature_panel`.
    """
    src_cfg = load_sources_config()
    mod_cfg = load_modeling_config()
    tp = mod_cfg.temporal_protocol
    hard_cutoff = int(tp.hard_observed_cutoff_year)
    first_origin = int(tp.first_origin_year)
    allowed_obs = tuple(tp.allowed_observation_types)
    min_pop = float(src_cfg.country_filters.min_population_for_ml_persons)
    non_sovereign = tuple(sorted(src_cfg.country_filters.non_sovereign_iso3))

    obs_ph = ", ".join("?" for _ in allowed_obs)
    params: list[object] = []

    if non_sovereign:
        ns_ph = ", ".join("?" for _ in non_sovereign)
        non_sov_clause = f"AND iso3 NOT IN ({ns_ph})"
        params.extend(non_sovereign)
    else:
        non_sov_clause = ""

    params.extend(allowed_obs)
    params.extend([first_origin, hard_cutoff, min_pop])
    params.extend(allowed_obs)
    params.extend([first_origin, hard_cutoff])

    sql = f"""
        WITH eligible_countries AS (
            SELECT iso3, country_name, region, income_group
            FROM countries
            WHERE is_sovereign_entity = TRUE
              {non_sov_clause}
        ),
        demo_wide AS (
            SELECT
                cd.iso3,
                cd.year,
                MAX(CASE WHEN cd.indicator_id = 'population_jan1' THEN cd.value END)
                    AS pop_origin_jan1,
                MAX(CASE WHEN cd.indicator_id = 'tfr' THEN cd.value END) AS tfr,
                MAX(CASE WHEN cd.indicator_id = 'median_age' THEN cd.value END) AS median_age,
                MAX(CASE WHEN cd.indicator_id = 'urban_population_pct' THEN cd.value END)
                    AS urban_population_pct,
                MAX(CASE WHEN cd.indicator_id = 'gdp_per_capita_ppp_const' THEN cd.value END)
                    AS gdp_per_capita_ppp_const
            FROM country_demographics cd
            JOIN eligible_countries ec ON cd.iso3 = ec.iso3
            WHERE cd.variant = 'medium'
              AND cd.observation_type IN ({obs_ph})
              AND cd.year >= ?
              AND cd.year <= ?
              AND cd.indicator_id IN (
                  'population_jan1',
                  'tfr',
                  'median_age',
                  'urban_population_pct',
                  'gdp_per_capita_ppp_const'
              )
            GROUP BY cd.iso3, cd.year
            HAVING MAX(CASE WHEN cd.indicator_id = 'population_jan1' THEN cd.value END) >= ?
        ),
        cohort_agg AS (
            SELECT
                ch.iso3,
                ch.year,
                SUM(ch.population) AS pop_total,
                SUM(CASE WHEN ch.age_year <= 14 THEN ch.population ELSE 0.0 END) AS pop_0_14,
                SUM(
                    CASE
                        WHEN ch.age_year >= 15 AND ch.age_year <= 64 THEN ch.population
                        ELSE 0.0
                    END
                ) AS pop_15_64,
                SUM(CASE WHEN ch.age_year >= 65 THEN ch.population ELSE 0.0 END) AS pop_65_plus
            FROM country_age_sex_cohorts ch
            JOIN demo_wide dw ON ch.iso3 = dw.iso3 AND ch.year = dw.year
            WHERE ch.variant = 'medium'
              AND ch.observation_type IN ({obs_ph})
              AND ch.year >= ?
              AND ch.year <= ?
            GROUP BY ch.iso3, ch.year
        )
        SELECT
            dw.iso3,
            CAST(dw.year AS BIGINT) AS year,
            ec.country_name,
            ec.region,
            ec.income_group,
            dw.pop_origin_jan1,
            dw.tfr,
            dw.median_age,
            dw.urban_population_pct,
            dw.gdp_per_capita_ppp_const,
            CASE
                WHEN ca.pop_total > 0.0 THEN 100.0 * ca.pop_15_64 / ca.pop_total
                ELSE NULL
            END AS age_15_64_pct,
            CASE
                WHEN ca.pop_15_64 > 0.0 THEN 100.0 * (ca.pop_0_14 + ca.pop_65_plus) / ca.pop_15_64
                ELSE NULL
            END AS dependency_ratio_total
        FROM demo_wide dw
        JOIN eligible_countries ec ON dw.iso3 = ec.iso3
        LEFT JOIN cohort_agg ca ON dw.iso3 = ca.iso3 AND dw.year = ca.year
        ORDER BY dw.iso3, dw.year
    """
    return store.execute(sql, params).fetchdf()


def _get_twins_panel_cached(store: PopIntelStore) -> pd.DataFrame:
    """Load the slim observed Demographic Twins panel, caching by (path, mtime_ns, size).

    Always bypasses the cache for ``:memory:`` stores so tests stay 100% isolated.
    """
    db_path_obj = getattr(store, "db_path", None)
    if db_path_obj is None or str(db_path_obj) == ":memory:":
        return _build_twins_panel_df(store)

    resolved = Path(db_path_obj).resolve()
    if not resolved.is_file():
        return _build_twins_panel_df(store)

    st = resolved.stat()
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _TWINS_PANEL_CACHE_LOCK:
        cached = _TWINS_PANEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    df = _build_twins_panel_df(store)
    with _TWINS_PANEL_CACHE_LOCK:
        stale_keys = [k for k in _TWINS_PANEL_CACHE if k[0] == cache_key[0]]
        for sk in stale_keys:
            _TWINS_PANEL_CACHE.pop(sk, None)
        _TWINS_PANEL_CACHE[cache_key] = df
    return df


def _get_observed_panel_cached(store: PopIntelStore) -> FeaturePanelResult:
    """Load the <= 2023 observed ML panel, caching by (resolved_path, mtime_ns) for file DBs.

    Always bypasses the cache for ``:memory:`` stores so unit/integration tests stay isolated.
    """
    db_path_obj = getattr(store, "db_path", None)
    if db_path_obj is None or str(db_path_obj) == ":memory:":
        return build_ml_feature_panel(store, require_target=False, max_origin_year=2023)

    resolved = Path(db_path_obj).resolve()
    if not resolved.is_file():
        return build_ml_feature_panel(store, require_target=False, max_origin_year=2023)

    cache_key = (str(resolved), resolved.stat().st_mtime_ns)
    with _PANEL_CACHE_LOCK:
        cached = _PANEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    panel = build_ml_feature_panel(store, require_target=False, max_origin_year=2023)
    with _PANEL_CACHE_LOCK:
        # Keep only the latest mtime entry for this DB path
        stale_keys = [k for k in _PANEL_CACHE if k[0] == cache_key[0]]
        for sk in stale_keys:
            _PANEL_CACHE.pop(sk, None)
        _PANEL_CACHE[cache_key] = panel
    return panel


def get_indicator_snapshot(
    store: PopIntelStore,
    indicator_id: str,
    *,
    year: int = 2023,
    sovereign_only: bool = True,
) -> Envelope[IndicatorSnapshotData]:
    """Return a cross-sectional global snapshot for one indicator at a target year."""
    if year < 1950 or year > 2100:
        raise InputOutOfBoundsError(
            f"year={year} is out of valid bounds [1950, 2100].",
            details={"year": year, "min": 1950, "max": 2100},
        )

    canonical_id = resolve_indicator_alias(indicator_id)
    ind_row = store.execute(
        "SELECT indicator_id, unit, source_id FROM indicators WHERE indicator_id = ?",
        [canonical_id],
    ).fetchone()
    if ind_row is None:
        raise UnknownIndicatorError(
            f"Unknown indicator {indicator_id!r} (canonical={canonical_id!r}).",
            details={"indicator_id": indicator_id},
        )
    unit = str(ind_row[1])
    default_source = str(ind_row[2])

    sov_clause = "AND c.is_sovereign_entity = TRUE" if sovereign_only else ""
    rows = store.execute(
        f"""
        SELECT
            c.iso3,
            c.country_name,
            c.region,
            c.income_group,
            cd.value,
            cd.observation_type,
            cd.source_id
        FROM countries c
        JOIN country_demographics cd ON c.iso3 = cd.iso3
        WHERE cd.indicator_id = ?
          AND cd.year = ?
          AND cd.variant = 'medium'
          {sov_clause}
        ORDER BY c.country_name, c.iso3
        """,
        [canonical_id, int(year)],
    ).fetchall()

    items: list[IndicatorSnapshotItem] = []
    source_ids: set[str] = set()
    obs_types: set[str] = set()
    non_null = 0
    for r in rows:
        raw_val = r[4]
        val: float | None = None
        if raw_val is not None:
            fval = float(raw_val)
            if math.isfinite(fval):
                val = fval
                non_null += 1
        obs_t = str(r[5])
        src_id = str(r[6])
        source_ids.add(src_id)
        obs_types.add(obs_t)
        items.append(
            IndicatorSnapshotItem(
                iso3=str(r[0]),
                country_name=str(r[1]),
                region=str(r[2]),
                income_group=None if r[3] is None else str(r[3]),
                value=val,
                observation_type=obs_t,
                source_id=src_id,
            )
        )

    lineage_warnings = fetch_lineage_warnings(store, [canonical_id])
    provenance = build_provenance(
        store,
        source_ids=sorted(source_ids) or [default_source],
        year_range=(int(year), int(year)),
        observation_types=sorted(obs_types) or ["estimated"],
        lineage_warnings=lineage_warnings,
    )
    return Envelope(
        data=IndicatorSnapshotData(
            indicator_id=indicator_id.strip(),
            canonical_indicator_id=canonical_id,
            unit=unit,
            year=int(year),
            sovereign_only=sovereign_only,
            total_countries=len(items),
            non_null_countries=non_null,
            items=tuple(items),
        ),
        provenance=provenance,
    )


def get_ml_benchmarks(
    store: PopIntelStore,
    *,
    reports_dir: Path | None = None,
) -> Envelope[MlBenchmarksData]:
    """Return embargoed tuning + sealed holdout benchmarks and grouped SHAP summary."""
    base_dir = DEFAULT_REPORTS_DIR if reports_dir is None else Path(reports_dir)
    tuning_path = base_dir / "frozen_model_selection.json"
    holdout_path = base_dir / "sealed_holdout_results.json"
    shap_path = base_dir / "shap_summary.json"

    if not tuning_path.is_file() or not holdout_path.is_file():
        raise NotReadyError(
            "ML benchmark reports are not generated yet. Run the Phase 3 benchmark pipeline first.",
            details={
                "missing_files": [str(p) for p in (tuning_path, holdout_path) if not p.is_file()]
            },
        )

    tuning = FrozenModelSelection.model_validate_json(tuning_path.read_text(encoding="utf-8"))
    holdout = SealedHoldoutConformalReport.model_validate_json(
        holdout_path.read_text(encoding="utf-8")
    )
    explainability: HoldoutExplainabilitySummary | None = None
    if shap_path.is_file():
        explainability = HoldoutExplainabilitySummary.model_validate_json(
            shap_path.read_text(encoding="utf-8")
        )

    provenance = build_provenance(
        store,
        source_ids=("un_wpp_2024", "world_bank_wdi", "popintel_ml"),
        year_range=(1960, 2023),
        observation_types=("observed", "estimated"),
        lineage_warnings=(holdout.vintage_caveat,),
    )
    return Envelope(
        data=MlBenchmarksData(
            tuning_selection=tuning,
            sealed_holdout=holdout,
            explainability=explainability,
        ),
        provenance=provenance,
    )


def _resolve_model_record(store: PopIntelStore, model_version: str) -> ModelRegistryRecord:
    if model_version.strip().lower() == "active":
        rec = get_active_model_record(store)
        if rec is None:
            raise NotReadyError(
                "No active ML regression model is registered in DuckDB model_registry."
            )
        return rec

    row = store.execute(
        """
        SELECT
            model_version, model_family, task_type, target_name, horizon_years,
            feature_schema_json, hyperparams_json, metrics_json, dataset_version,
            trained_cutoff_year, artifact_sha256, artifact_path, created_at_utc, is_active
        FROM model_registry
        WHERE model_version = ?
        """,
        [model_version.strip()],
    ).fetchone()
    if row is None:
        raise NotReadyError(
            f"Requested model_version {model_version!r} is not registered in model_registry."
        )
    created_str = row[12].isoformat() if hasattr(row[12], "isoformat") else str(row[12])
    return ModelRegistryRecord(
        model_version=str(row[0]),
        model_family=str(row[1]),
        task_type=row[2],
        target_name=str(row[3]),
        horizon_years=None if row[4] is None else int(row[4]),
        feature_schema_json=str(row[5]),
        hyperparams_json=str(row[6]),
        metrics_json=str(row[7]),
        dataset_version=str(row[8]),
        trained_cutoff_year=int(row[9]),
        artifact_sha256=str(row[10]),
        artifact_path=str(row[11]),
        created_at_utc=created_str,
        is_active=bool(row[13]),
    )


def _fetch_persistence_baseline_pct(
    store: PopIntelStore,
    iso3: str,
    origin_year: int,
    horizon_years: int,
) -> float | None:
    rows = store.execute(
        """
        SELECT year, value
        FROM country_demographics
        WHERE iso3 = ?
          AND indicator_id = 'population_jan1'
          AND year IN (?, ?)
          AND observation_type IN ('observed', 'estimated')
          AND variant = 'medium'
        """,
        [iso3, origin_year - horizon_years, origin_year],
    ).fetchall()
    by_yr = {int(r[0]): float(r[1]) for r in rows if r[1] is not None}
    p_prev = by_yr.get(origin_year - horizon_years)
    p_curr = by_yr.get(origin_year)
    if p_prev is None or p_curr is None or p_prev <= 0.0 or p_curr <= 0.0:
        return None
    return round(float(100.0 * ((p_curr / p_prev) ** (1.0 / float(horizon_years)) - 1.0)), 6)


def predict_ml_growth(
    store: PopIntelStore,
    req: MlPredictRequest,
) -> Envelope[MlPredictData]:
    """Predict 5-year annualized growth + conformal intervals + grouped SHAP for (iso3, origin)."""
    cfg = load_modeling_config()
    hard_cutoff = cfg.temporal_protocol.hard_observed_cutoff_year
    horizon = cfg.temporal_protocol.forecast_horizon_years

    if req.origin_year > hard_cutoff:
        raise ProjectedDataForbiddenError(
            f"ML prediction origin_year={req.origin_year} exceeds hard_observed_cutoff_year="
            f"{hard_cutoff}. Projected years are forbidden as ML origins.",
            details={"origin_year": req.origin_year, "hard_observed_cutoff_year": hard_cutoff},
        )
    if req.origin_year < cfg.temporal_protocol.first_origin_year:
        raise InputOutOfBoundsError(
            f"origin_year={req.origin_year} is earlier than first_origin_year="
            f"{cfg.temporal_protocol.first_origin_year}.",
            details={
                "origin_year": req.origin_year,
                "min_origin_year": cfg.temporal_protocol.first_origin_year,
            },
        )

    code = req.iso3.strip().upper()
    c_row = store.execute(
        "SELECT country_name, is_sovereign_entity FROM countries WHERE iso3 = ?",
        [code],
    ).fetchone()
    if c_row is None:
        raise UnknownCountryCodeError(f"Unknown country code: {code!r}", details={"iso3": code})
    country_name = str(c_row[0])

    rec = _resolve_model_record(store, req.model_version)
    pers_pct = _fetch_persistence_baseline_pct(store, code, req.origin_year, horizon)

    # Fast path: precomputed prediction row stored in DuckDB model_predictions
    pred_row = store.execute(
        """
        SELECT
            point_estimate, pi80_lower, pi80_upper, pi90_lower, pi90_upper,
            predicted_class, class_probs_json, shap_grouped_json
        FROM model_predictions
        WHERE model_version = ? AND iso3 = ? AND origin_year = ?
        """,
        [rec.model_version, code, int(req.origin_year)],
    ).fetchone()

    headline_block: GroupedAttributionBlock | None = None
    tree_block: GroupedAttributionBlock | None = None
    raw_feats: dict[str, float | None] = {}

    if pred_row is not None:
        pt = float(pred_row[0])
        pi80 = (float(pred_row[1]), float(pred_row[2]))
        pi90 = (float(pred_row[3]), float(pred_row[4]))
        growth_cls = str(pred_row[5])
        probs_map: dict[str, float] = json.loads(str(pred_row[6])) if pred_row[6] else {}

        if pred_row[7]:
            shap_payload: dict[str, Any] = json.loads(str(pred_row[7]))
            hl_obj = shap_payload.get("headline_model")
            if isinstance(hl_obj, dict):
                headline_block = GroupedAttributionBlock(
                    model_family=str(hl_obj["model_family"]),
                    method=str(hl_obj["method"]),
                    base_value=float(hl_obj["base_value"]),
                    predicted_value=float(hl_obj["predicted_value"]),
                    grouped_attributions={
                        str(k): float(v) for k, v in hl_obj["grouped_attributions"].items()
                    },
                    additivity_error=float(hl_obj["additivity_error"]),
                )
            tr_obj = shap_payload.get("best_tree_shap")
            if isinstance(tr_obj, dict):
                tree_block = GroupedAttributionBlock(
                    model_family=str(tr_obj["model_family"]),
                    method=str(tr_obj["method"]),
                    base_value=float(tr_obj["base_value"]),
                    predicted_value=float(tr_obj["predicted_value"]),
                    grouped_attributions={
                        str(k): float(v) for k, v in tr_obj["grouped_shap"].items()
                    },
                    additivity_error=float(tr_obj["additivity_error"]),
                )
            raw_obj = shap_payload.get("raw_feature_values")
            if isinstance(raw_obj, dict):
                raw_feats = {str(k): (None if v is None else float(v)) for k, v in raw_obj.items()}
    else:
        # On-the-fly verified inference from SHA-256-checked conformal bundle for any origin <= 2023
        bundle = load_verified_model_artifact(Path(rec.artifact_path), rec.artifact_sha256)
        if not isinstance(bundle, ConformalRegressionBundle):
            raise NotReadyError(
                f"Active artifact {rec.model_version!r} is not a ConformalRegressionBundle."
            )
        panel = _get_observed_panel_cached(store)
        row_df = panel.df.loc[
            (panel.df["iso3"] == code) & (panel.df["year"] == int(req.origin_year))
        ]
        if row_df.empty:
            raise InsufficientDataError(
                f"No ML-eligible observed feature row for {code} at origin_year={req.origin_year} "
                "(requires sovereign country with population >= 1,000,000)."
            )
        preds = bundle.predict_intervals_df(row_df)
        pt = float(preds.point[0])
        pi80 = (float(preds.pi80_lower[0]), float(preds.pi80_upper[0]))
        pi90 = (float(preds.pi90_lower[0]), float(preds.pi90_upper[0]))
        growth_cls = classify_growth_rate(pt, thresholds=cfg.targets.growth_class_thresholds)
        prob_arr = predict_derived_class_probabilities(
            preds.point,
            bundle.signed_calibration_residuals,
            modeling_cfg=cfg,
        )
        probs_map = {
            lbl: round(float(prob_arr[0, idx]), 6) for idx, lbl in enumerate(GROWTH_CLASS_LABELS)
        }

        exp_batch = (
            compute_grouped_ridge_attributions(bundle, row_df, modeling_cfg=cfg)
            if bundle.model_family == "ridge_regression"
            else compute_grouped_tree_shap(bundle, row_df, modeling_cfg=cfg)
        )
        r0 = exp_batch.rows[0]
        headline_block = GroupedAttributionBlock(
            model_family=exp_batch.model_family,
            method=exp_batch.method,
            base_value=r0.base_value,
            predicted_value=r0.predicted_value,
            grouped_attributions=r0.grouped_attributions,
            additivity_error=r0.additivity_error,
        )
        raw_feats = r0.raw_feature_values

    provenance = build_provenance(
        store,
        source_ids=("un_wpp_2024", "world_bank_wdi", "popintel_ml"),
        year_range=(int(req.origin_year), int(req.origin_year) + horizon),
        observation_types=("observed", "estimated"),
        lineage_warnings=(cfg.evaluation.vintage_caveat,),
    )
    return Envelope(
        data=MlPredictData(
            iso3=code,
            country_name=country_name,
            origin_year=int(req.origin_year),
            target_year=int(req.origin_year) + horizon,
            horizon_years=horizon,
            model_version=rec.model_version,
            model_family=rec.model_family,
            point_estimate_pct=round(pt, 6),
            pi80=(round(pi80[0], 6), round(pi80[1], 6)),
            pi90=(round(pi90[0], 6), round(pi90[1], 6)),
            coverage_reported_as=cfg.uncertainty.coverage_reported_as,
            persistence_baseline_pct=pers_pct,
            growth_class=growth_cls,
            class_probabilities=probs_map,
            headline_attributions=headline_block,
            best_tree_shap=tree_block,
            raw_feature_values=raw_feats,
            non_causal_disclaimer=NON_CAUSAL_DISCLAIMER,
        ),
        provenance=provenance,
    )


def get_demographic_twins(
    store: PopIntelStore,
    req: MlTwinsRequest,
) -> Envelope[DemographicTwinResult]:
    """Find top-k historical 20-year Demographic Twins (strictly reference_year <= 2023)."""
    cfg = load_modeling_config()
    hard_cutoff = cfg.temporal_protocol.hard_observed_cutoff_year
    if req.reference_year > hard_cutoff:
        raise ProjectedDataForbiddenError(
            f"Twin reference_year={req.reference_year} exceeds hard_observed_cutoff_year="
            f"{hard_cutoff}.",
            details={
                "reference_year": req.reference_year,
                "hard_observed_cutoff_year": hard_cutoff,
            },
        )
    if req.top_k < 1 or req.top_k > 10:
        raise InputOutOfBoundsError(
            f"top_k={req.top_k} must be within [1, 10].",
            details={"top_k": req.top_k, "min": 1, "max": 10},
        )

    twins_df = _get_twins_panel_cached(store)
    result = find_demographic_twins(
        twins_df,
        iso3=req.iso3,
        reference_year=req.reference_year,
        top_k=req.top_k,
        modeling_cfg=cfg,
    )
    provenance = build_provenance(
        store,
        source_ids=("un_wpp_2024", "world_bank_wdi", "popintel_ml"),
        year_range=(1960, hard_cutoff),
        observation_types=("observed", "estimated"),
    )
    return Envelope(data=result, provenance=provenance)


def get_demographic_clusters(
    store: PopIntelStore,
    *,
    year: int = 2023,
    reports_dir: Path | None = None,
) -> Envelope[DemographicClusteringResult]:
    """Return exploratory demographic regime clusters (strictly year <= 2023)."""
    cfg = load_modeling_config()
    hard_cutoff = cfg.temporal_protocol.hard_observed_cutoff_year
    if year > hard_cutoff:
        raise ProjectedDataForbiddenError(
            f"Clustering year={year} exceeds hard_observed_cutoff_year={hard_cutoff}.",
            details={"year": year, "hard_observed_cutoff_year": hard_cutoff},
        )
    if year < cfg.temporal_protocol.first_origin_year:
        raise InputOutOfBoundsError(
            f"year={year} is earlier than first_origin_year="
            f"{cfg.temporal_protocol.first_origin_year}.",
            details={"year": year, "min_year": cfg.temporal_protocol.first_origin_year},
        )

    base_dir = DEFAULT_REPORTS_DIR if reports_dir is None else Path(reports_dir)
    cached_summary = base_dir / "clustering_summary.json"
    result: DemographicClusteringResult | None = None
    if year == hard_cutoff and cached_summary.is_file():
        loaded = DemographicClusteringResult.model_validate_json(
            cached_summary.read_text(encoding="utf-8")
        )
        if loaded.reference_year == year:
            result = loaded

    if result is None:
        panel = _get_observed_panel_cached(store)
        result = run_demographic_clustering(panel.df, reference_year=year, modeling_cfg=cfg)

    provenance = build_provenance(
        store,
        source_ids=("un_wpp_2024", "world_bank_wdi", "popintel_ml"),
        year_range=(int(year), int(year)),
        observation_types=("observed", "estimated"),
    )
    return Envelope(data=result, provenance=provenance)
