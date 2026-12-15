"""Integration tests for Phase 3 ML & Global Snapshot FastAPI endpoints (T4.8 / API-01)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.unit.test_train_and_registry import _seed_five_country_store

from popintel.api.app import create_app
from popintel.db.store import PopIntelStore
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.clustering import run_demographic_clustering
from popintel.ml.conformal import run_single_sealed_holdout_evaluation
from popintel.ml.explain import populate_holdout_explanations
from popintel.ml.train import tune_and_select_models


def _build_synthetic_phase3_env(tmp_path: Path) -> tuple[Path, Path]:
    """Populate a self-contained synthetic DuckDB + reports_dir with full Phase 3 artifacts."""
    db_path = tmp_path / "phase3_api.duckdb"
    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)

    tiny_grids: dict[str, tuple[dict[str, Any], ...]] = {
        "ridge_regression": ({"alpha": 1.0},),
        "random_forest_regressor": ({"n_estimators": 15, "max_depth": 4, "min_samples_leaf": 2},),
        "lightgbm_regressor": (
            {"n_estimators": 15, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5},
        ),
        "xgboost_regressor": ({"n_estimators": 15, "learning_rate": 0.05, "max_depth": 3},),
    }

    with PopIntelStore(db_path) as store:
        _seed_five_country_store(store)
        # Backfill 1983-1984 from 1985 so contiguous 20-year windows ending <= 2003 exist for twins
        for back_yr in (1983, 1984):
            store.execute(
                """
                INSERT INTO country_demographics
                SELECT iso3, ?, indicator_id, value, observation_type,
                       variant, source_id, ingested_at_utc
                FROM country_demographics
                WHERE year = 1985
                """,
                [back_yr],
            )
            store.execute(
                """
                INSERT INTO country_age_sex_cohorts
                SELECT iso3, ?, age_year, sex, population, asfr_per_1000, survival_ratio,
                       net_migrants, observation_type, variant, source_id
                FROM country_age_sex_cohorts
                WHERE year = 1985
                """,
                [back_yr],
            )
        panel_train = build_ml_feature_panel(store, first_origin_year=1990)

        selection = tune_and_select_models(
            panel_train,
            store,
            param_grids=tiny_grids,
            output_selection_path=reports_dir / "frozen_model_selection.json",
            experiments_csv=reports_dir / "experiments.csv",
        )
        holdout = run_single_sealed_holdout_evaluation(
            panel_train,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=reports_dir / "experiments.csv",
            output_report_path=reports_dir / "sealed_holdout_results.json",
            register_in_store=True,
            write_predictions_to_store=True,
        )
        populate_holdout_explanations(
            store,
            panel_train,
            holdout,
            output_path=reports_dir / "shap_summary.json",
            update_predictions_table=True,
        )

        panel_full = build_ml_feature_panel(store, require_target=False, max_origin_year=2023)
        run_demographic_clustering(
            panel_full.df,
            reference_year=2023,
            output_path=reports_dir / "clustering_summary.json",
        )

    return db_path, reports_dir


@pytest.mark.asyncio
async def test_phase3_api_endpoints_happy_path_and_epistemic_guards(tmp_path: Path) -> None:
    db_path, reports_dir = _build_synthetic_phase3_env(tmp_path)
    app = create_app(db_path=db_path, reports_dir=reports_dir)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. GET /v1/indicators/{id}/snapshot
            snap_r = await client.get("/v1/indicators/tfr/snapshot?year=2023&sovereign_only=true")
            assert snap_r.status_code == 200, snap_r.text
            snap_body = snap_r.json()
            assert snap_body["data"]["total_countries"] == 5
            assert snap_body["provenance"]["year_range"] == [2023, 2023]

            # Unknown indicator -> 404 typed envelope
            bad_ind = await client.get("/v1/indicators/does_not_exist/snapshot")
            assert bad_ind.status_code == 404
            assert bad_ind.json()["error"]["code"] == "unknown_indicator"

            # 2. GET /v1/ml/benchmarks
            bench_r = await client.get("/v1/ml/benchmarks")
            assert bench_r.status_code == 200, bench_r.text
            bench_data = bench_r.json()["data"]
            assert bench_data["sealed_holdout"]["fold_id"] == "fold_3_holdout"
            assert bench_data["explainability"] is not None

            # 3. POST /v1/ml/predict (precomputed 2018 + live <= 2023 + 2024 guard)
            pred_r = await client.post(
                "/v1/ml/predict",
                json={"iso3": "PAK", "origin_year": 2018, "model_version": "active"},
            )
            assert pred_r.status_code == 200, pred_r.text
            pred_data = pred_r.json()["data"]
            assert pred_data["iso3"] == "PAK"
            assert pred_data["coverage_reported_as"] == "empirical_not_guaranteed"
            assert pred_data["headline_attributions"] is not None
            assert pred_data["best_tree_shap"] is not None
            assert pred_data["non_causal_disclaimer"]

            pred_2024 = await client.post(
                "/v1/ml/predict",
                json={"iso3": "PAK", "origin_year": 2024},
            )
            assert pred_2024.status_code == 422
            assert pred_2024.json()["error"]["code"] == "projected_data_forbidden"

            # 4. POST /v1/ml/twins (200 OK + own-country excluded + epistemic/bounds guards)
            twins_r = await client.post(
                "/v1/ml/twins",
                json={"iso3": "PAK", "reference_year": 2023, "top_k": 2},
            )
            assert twins_r.status_code == 200, twins_r.text
            twins_data = twins_r.json()["data"]
            assert twins_data["target_iso3"] == "PAK"
            assert len(twins_data["twins"]) == 2
            assert all(t["twin_iso3"] != "PAK" for t in twins_data["twins"])
            assert all(t["window_end"] <= 2003 for t in twins_data["twins"])

            twins_2024 = await client.post(
                "/v1/ml/twins",
                json={"iso3": "PAK", "reference_year": 2024, "top_k": 3},
            )
            assert twins_2024.status_code == 422
            assert twins_2024.json()["error"]["code"] == "projected_data_forbidden"

            twins_bad_k = await client.post(
                "/v1/ml/twins",
                json={"iso3": "PAK", "reference_year": 2023, "top_k": 20},
            )
            assert twins_bad_k.status_code == 422
            assert twins_bad_k.json()["error"]["code"] == "input_out_of_bounds"

            # 5. GET /v1/ml/clusters (2023 OK + 2024 -> 422)
            cl_r = await client.get("/v1/ml/clusters?year=2023")
            assert cl_r.status_code == 200, cl_r.text
            cl_data = cl_r.json()["data"]
            assert cl_data["exploratory_label"] == "exploratory_profile_not_causal"
            assert cl_data["n_countries"] == 5

            cl_2024 = await client.get("/v1/ml/clusters?year=2024")
            assert cl_2024.status_code == 422
            assert cl_2024.json()["error"]["code"] == "projected_data_forbidden"


@pytest.mark.asyncio
async def test_phase3_benchmarks_returns_503_not_ready_when_reports_missing(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "empty_reports_db.duckdb"
    empty_reports = tmp_path / "empty_reports"
    empty_reports.mkdir(parents=True, exist_ok=True)

    with PopIntelStore(db_path) as store:
        _seed_five_country_store(store)

    app = create_app(db_path=db_path, reports_dir=empty_reports)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.get("/v1/ml/benchmarks")
            assert res.status_code == 503
            assert res.json()["error"]["code"] == "not_ready"
