"""Unit tests for Phase 3 ML analytics service edge cases & on-the-fly inference (T6.4)."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.integration.test_api_phase3 import _build_synthetic_phase3_env

from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    InputOutOfBoundsError,
    InsufficientDataError,
    NotReadyError,
    ProjectedDataForbiddenError,
    UnknownCountryCodeError,
)
from popintel.models import MlPredictRequest, MlTwinsRequest
from popintel.services.catalog import get_health, list_countries, list_indicators
from popintel.services.ml_analytics import (
    _get_observed_panel_cached,
    _get_twins_panel_cached,
    get_demographic_clusters,
    get_demographic_twins,
    get_indicator_snapshot,
    get_ml_benchmarks,
    predict_ml_growth,
)


def test_ml_analytics_on_the_fly_inference_dynamic_clusters_and_caches(tmp_path: Path) -> None:
    """Exercise on-the-fly verified inference, dynamic clustering fallback, and file caching."""
    db_path, reports_dir = _build_synthetic_phase3_env(tmp_path)
    empty_reports = tmp_path / "empty_reports"
    empty_reports.mkdir()

    with PopIntelStore(db_path, read_only=True) as store:
        # 1. File-backed health & panel caches warm cleanly on read-only DB
        h1 = get_health(store)
        h2 = get_health(store)
        assert h1 == h2
        assert h1.status == "ok"

        # Catalog filter branches (sovereign_only=False, income_group, domain, source_id)
        all_c = list_countries(store, sovereign_only=False, income_group="Lower middle income")
        assert all_c.data.total >= 0
        un_i = list_indicators(store, source_id="un_wpp_2024")
        assert un_i.data.total >= 1
        dom_i = list_indicators(store, domain=un_i.data.indicators[0].domain)
        assert dom_i.data.total >= 1

        # 2. Cached observed & twins panels hit cache on second call
        p1 = _get_observed_panel_cached(store)
        p2 = _get_observed_panel_cached(store)
        assert p1 is p2
        t1 = _get_twins_panel_cached(store)
        t2 = _get_twins_panel_cached(store)
        assert t1 is t2

        # 3. On-the-fly verified inference for origin_year=2017 (not pre-stored in DB)
        live_pred = predict_ml_growth(
            store,
            MlPredictRequest(iso3="PAK", origin_year=2017, model_version="active"),
        )
        assert live_pred.data.origin_year == 2017
        assert live_pred.data.target_year == 2022
        assert live_pred.data.headline_attributions is not None
        assert live_pred.data.pi80[0] <= live_pred.data.pi80[1]
        assert live_pred.data.pi90[0] <= live_pred.data.pi90[1]
        assert sum(live_pred.data.class_probabilities.values()) == pytest.approx(1.0, abs=1e-4)

        # 4. Dynamic clustering fallback when reports_dir lacks clustering_summary.json
        dyn_clusters = get_demographic_clusters(store, year=2022, reports_dir=empty_reports)
        assert dyn_clusters.data.reference_year == 2022
        assert dyn_clusters.data.n_countries == 5

        # 5. Missing reports_dir raises NotReadyError for get_ml_benchmarks
        with pytest.raises(NotReadyError):
            get_ml_benchmarks(store, reports_dir=empty_reports)

        # 6. Explicit validation/error paths
        with pytest.raises(InputOutOfBoundsError):
            get_indicator_snapshot(store, "tfr", year=1940)
        with pytest.raises(UnknownCountryCodeError):
            predict_ml_growth(store, MlPredictRequest(iso3="ZZZ", origin_year=2018))
        with pytest.raises(InsufficientDataError):
            predict_ml_growth(store, MlPredictRequest(iso3="PAK", origin_year=1960))
        with pytest.raises(ProjectedDataForbiddenError):
            get_demographic_twins(store, MlTwinsRequest(iso3="PAK", reference_year=2024, top_k=3))
        with pytest.raises(InputOutOfBoundsError):
            get_demographic_twins(store, MlTwinsRequest(iso3="PAK", reference_year=2023, top_k=0))
        with pytest.raises(ProjectedDataForbiddenError):
            get_demographic_clusters(store, year=2024, reports_dir=reports_dir)
        with pytest.raises(InputOutOfBoundsError):
            get_demographic_clusters(store, year=1950, reports_dir=reports_dir)
