"""Unit tests for the thin PopIntel API client and pure Plotly chart builders (T3.3)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from popintel.config import load_modeling_config
from popintel.ui.api_client import ApiClientError, PopIntelApiClient, get_api_base_url
from popintel.ui.components import (
    PLOTLY_TEMPLATE,
    SIM_BOUNDS,
    build_animated_pyramid_figure,
    build_cluster_scatter_figure,
    build_comparison_figure,
    build_global_choropleth_figure,
    build_grouped_shap_figure,
    build_momentum_figure,
    build_pyramid_figure,
    build_simulation_trajectory_figure,
    build_trend_figure,
    build_twin_trajectories_figure,
    format_population,
    format_signed_population,
    format_source_badges,
)
from popintel.ui.views.qa import _format_figure_rows

# ---------------------------------------------------------------------------
# PopIntelApiClient tests (httpx.MockTransport — zero network / zero DuckDB)
# ---------------------------------------------------------------------------


def test_get_api_base_url_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POPINTEL_API_URL", "http://127.0.0.1:9100/")
    assert get_api_base_url() == "http://127.0.0.1:9100"

    monkeypatch.delenv("POPINTEL_API_URL", raising=False)
    assert get_api_base_url() == "http://127.0.0.1:8000"


def test_api_client_all_six_endpoints_happy_path() -> None:
    captured: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured.append((request.method, request.url.path, dict(request.url.params), body))

        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "countries_count": 15})
        if request.url.path == "/v1/countries":
            return httpx.Response(200, json={"data": {"total": 1, "countries": []}})
        if request.url.path == "/v1/countries/PAK":
            return httpx.Response(200, json={"data": {"iso3": "PAK", "year": 2023}})
        if request.url.path == "/v1/countries/PAK/trends":
            return httpx.Response(200, json={"data": {"iso3": "PAK", "series": []}})
        if request.url.path == "/v1/compare":
            return httpx.Response(200, json={"data": {"entries": [], "pairwise_deltas": []}})
        if request.url.path == "/v1/simulate/cohort":
            return httpx.Response(200, json={"data": {"iso3": "PAK", "horizon_years": 30}})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "missing"}})

    client = PopIntelApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    assert client.health()["status"] == "ok"
    assert client.list_countries(region="Asia", sovereign_only=True)["data"]["total"] == 1
    assert client.get_country_profile("pak", year=2023)["data"]["iso3"] == "PAK"
    assert (
        client.get_country_trends(
            "pak",
            indicators=["population_total", "tfr"],
            start_year=1980,
            end_year=2050,
            include_projected=True,
        )["data"]["iso3"]
        == "PAK"
    )
    assert client.compare_countries(["pak", "jpn"], start_year=2000, end_year=2023)["data"] == {
        "entries": [],
        "pairwise_deltas": [],
    }
    assert (
        client.simulate_cohort("pak", horizon_years=30, tfr_target=2.1)["data"]["horizon_years"]
        == 30
    )

    assert captured[0][:2] == ("GET", "/health")
    assert captured[1][:3] == ("GET", "/v1/countries", {"sovereign_only": "true", "region": "Asia"})
    assert captured[2][:3] == ("GET", "/v1/countries/PAK", {"year": "2023"})
    assert captured[3][:3] == (
        "GET",
        "/v1/countries/PAK/trends",
        {
            "start_year": "1980",
            "end_year": "2050",
            "include_projected": "true",
            "indicators": "population_total,tfr",
        },
    )
    assert captured[4][:2] == ("POST", "/v1/compare")
    assert captured[4][3]["iso3_codes"] == ["PAK", "JPN"]
    assert captured[5][:2] == ("POST", "/v1/simulate/cohort")
    assert captured[5][3]["iso3"] == "PAK"
    assert captured[5][3]["tfr_target"] == 2.1


@pytest.mark.parametrize(
    ("status_code", "error_code", "message", "details"),
    [
        (503, "not_ready", "Run popintel ingest --sample first.", {}),
        (422, "input_out_of_bounds", "tfr_target out of bounds", {"tfr_target": 12.0}),
        (404, "unknown_country_code", "Unknown country ZZZ", {"iso3": "ZZZ"}),
    ],
)
def test_api_client_parses_typed_error_envelopes(
    status_code: int,
    error_code: str,
    message: str,
    details: dict[str, Any],
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"code": error_code, "message": message, "details": details}},
        )

    client = PopIntelApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ApiClientError) as exc_info:
        client.health()

    err = exc_info.value
    assert err.code == error_code
    assert err.message == message
    assert err.status_code == status_code
    assert err.details == details


def test_api_client_wraps_network_errors_as_api_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client = PopIntelApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ApiClientError) as exc_info:
        client.health()

    assert exc_info.value.code == "api_unreachable"
    assert exc_info.value.status_code is None


# ---------------------------------------------------------------------------
# Pure Plotly figure builders & formatting tests
# ---------------------------------------------------------------------------


def test_build_trend_figure_distinguishes_estimated_and_projected() -> None:
    series = {
        "indicator_id": "tfr",
        "unit": "births per woman",
        "points": [
            {
                "year": 2021,
                "value": 3.55,
                "observation_type": "estimated",
                "source_id": "un_wpp_2024",
            },
            {
                "year": 2022,
                "value": 3.48,
                "observation_type": "estimated",
                "source_id": "un_wpp_2024",
            },
            {
                "year": 2023,
                "value": 3.41,
                "observation_type": "estimated",
                "source_id": "un_wpp_2024",
            },
            {
                "year": 2024,
                "value": 3.34,
                "observation_type": "projected",
                "source_id": "un_wpp_2024",
            },
            {
                "year": 2025,
                "value": 3.27,
                "observation_type": "projected",
                "source_id": "un_wpp_2024",
            },
        ],
    }

    fig = build_trend_figure(series, title="Pakistan: Total Fertility Rate")

    assert fig.layout.template == PLOTLY_TEMPLATE or fig.to_dict()["layout"]["template"] is not None
    assert fig.layout.showlegend is True
    assert len(fig.data) == 2

    est_trace, proj_trace = fig.data[0], fig.data[1]
    assert est_trace.line.dash == "solid"
    assert proj_trace.line.dash == "dash"
    # Projected trace anchors at 2023 so line connects smoothly with no visual gap
    assert list(proj_trace.x) == [2023, 2024, 2025]
    # Vertical cutoff + shaded projection band are both added as layout shapes
    assert len(fig.layout.shapes) >= 2


def test_build_pyramid_figure_21_buckets_symmetric_male_female() -> None:
    age_groups = [f"{a}-{a + 4}" for a in range(0, 100, 5)] + ["100+"]
    buckets = [
        {
            "age_group": grp,
            "male": 1_000_000.0 - idx * 35_000.0,
            "female": 950_000.0 - idx * 30_000.0,
        }
        for idx, grp in enumerate(age_groups)
    ]

    fig_est = build_pyramid_figure(
        buckets,
        title="Pakistan Pyramid",
        year=2023,
        observation_type="estimated",
    )
    fig_sim = build_pyramid_figure(
        buckets,
        title="Pakistan Pyramid",
        year=2053,
        observation_type="simulated",
    )

    assert len(fig_est.data) == 2
    assert len(fig_est.data[0].y) == 21
    assert all(val <= 0 for val in fig_est.data[0].x)  # Male on left
    assert all(val >= 0 for val in fig_est.data[1].x)  # Female on right
    assert fig_est.layout.xaxis.range[0] == -fig_est.layout.xaxis.range[1]
    # All x-axis tick labels are unsigned (never negative person counts)
    assert all(not str(lbl).startswith("-") for lbl in fig_est.layout.xaxis.ticktext)
    # Simulated pyramid uses outlined semi-transparent bars vs solid estimated bars
    assert fig_est.data[0].marker.line.width == 0.0
    assert fig_sim.data[0].marker.line.width > 0.0


def test_build_comparison_figure_always_pairs_percent_and_absolute() -> None:
    entries = [
        {
            "iso3": "PAK",
            "country_name": "Pakistan",
            "annualized_growth_pct": 1.97,
            "absolute_change_persons": 93_124_000.0,
        },
        {
            "iso3": "JPN",
            "country_name": "Japan",
            "annualized_growth_pct": -0.10,
            "absolute_change_persons": -2_890_000.0,
        },
    ]

    fig = build_comparison_figure(entries, start_year=2000, end_year=2023)

    assert len(fig.data) == 2
    assert fig.data[0].name == "Annualized Growth (%/yr)"
    assert fig.data[1].name == "Absolute Change (persons)"
    assert "2000-2023" in str(fig.layout.title.text)


def test_build_momentum_figure_four_components_and_tfr_repl() -> None:
    momentum = {
        "momentum_contribution": 52_000_000.0,
        "fertility_above_replacement_contribution": 45_000_000.0,
        "migration_contribution": -4_000_000.0,
        "total_change": 93_000_000.0,
        "momentum_share_pct": 55.9,
        "fertility_share_pct": 48.4,
        "migration_share_pct": -4.3,
        "reconciliation_error": 1e-9,
        "replacement_tfr_used": 2.241,
        "replacement_tfr_source": "un_wpp_nrr",
    }

    fig = build_momentum_figure(momentum, year_range=(2023, 2053))

    assert len(fig.data) == 1
    assert list(fig.data[0].x) == [
        "Age-Structure Momentum",
        "Fertility vs. Replacement",
        "Net Migration",
        "Total Change",
    ]
    assert "2.241" in str(fig.layout.title.text)
    assert "2023-2053" in str(fig.layout.title.text)


def test_build_simulation_trajectory_figure_dashed_with_origin_anchor() -> None:
    trajectory = [
        {"year": 2023, "observation_type": "estimated", "total_population": 247_500_000.0},
        {"year": 2024, "observation_type": "simulated", "total_population": 251_200_000.0},
        {"year": 2025, "observation_type": "simulated", "total_population": 255_000_000.0},
    ]

    fig = build_simulation_trajectory_figure(trajectory, title="Pakistan Simulation")

    assert len(fig.data) == 2
    assert fig.data[0].mode == "markers"
    assert fig.data[1].line.dash == "dash"
    assert len(fig.layout.shapes) >= 2


def test_ui_simulator_bounds_match_modeling_yaml_config() -> None:
    """UI-local bounds stay aligned with configs/modeling.yaml without importing config in ui/."""
    modeling = load_modeling_config()
    bounds = modeling.cohort_simulator.input_bounds

    assert SIM_BOUNDS.horizon_max == modeling.cohort_simulator.max_horizon_years
    assert SIM_BOUNDS.horizon_default == modeling.cohort_simulator.default_horizon_years
    assert (SIM_BOUNDS.tfr_min, SIM_BOUNDS.tfr_max) == bounds.tfr_target
    assert (
        SIM_BOUNDS.e0_delta_min,
        SIM_BOUNDS.e0_delta_max,
    ) == bounds.life_expectancy_delta_years
    assert (
        SIM_BOUNDS.migration_mult_min,
        SIM_BOUNDS.migration_mult_max,
    ) == bounds.migration_multiplier
    assert (
        SIM_BOUNDS.migration_shock_min,
        SIM_BOUNDS.migration_shock_max,
    ) == bounds.annual_migration_shock_persons
    assert (
        SIM_BOUNDS.convergence_min,
        SIM_BOUNDS.convergence_max,
    ) == bounds.tfr_convergence_years


def test_formatting_helpers() -> None:
    assert format_population(247_500_000.0) == "247.50M"
    assert format_population(1_438_000_000.0) == "1.44B"
    assert format_population(8_500.0) == "8,500"
    assert format_population(None) == "N/A"
    assert format_signed_population(93_000_000.0) == "+93.00M"
    assert format_signed_population(-2_500_000.0) == "-2.50M"
    assert format_source_badges(["un_wpp_2024", "leslie_cohort_sim", "un_wpp_2024"]) == [
        "UN WPP 2024",
        "Leslie Cohort Sim",
    ]


def test_api_client_phase3_five_endpoints_happy_path() -> None:
    captured: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured.append((request.method, request.url.path, dict(request.url.params), body))
        return httpx.Response(200, json={"data": {"ok": True}, "provenance": {}})

    client = PopIntelApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    assert client.get_indicator_snapshot("tfr", year=2023)["data"]["ok"] is True
    assert client.get_ml_benchmarks()["data"]["ok"] is True
    assert client.predict_ml_growth("pak", origin_year=2018)["data"]["ok"] is True
    assert client.find_demographic_twins("pak", reference_year=2023, top_k=3)["data"]["ok"] is True
    assert client.get_ml_clusters(year=2023)["data"]["ok"] is True

    assert captured[0][:3] == (
        "GET",
        "/v1/indicators/tfr/snapshot",
        {"year": "2023", "sovereign_only": "true"},
    )
    assert captured[1][:2] == ("GET", "/v1/ml/benchmarks")
    assert captured[2][:2] == ("POST", "/v1/ml/predict")
    assert captured[2][3] == {"iso3": "PAK", "origin_year": 2018, "model_version": "active"}
    assert captured[3][:2] == ("POST", "/v1/ml/twins")
    assert captured[3][3] == {"iso3": "PAK", "reference_year": 2023, "top_k": 3}
    assert captured[4][:3] == ("GET", "/v1/ml/clusters", {"year": "2023"})


def test_phase3_plotly_builders_shap_twins_choropleth_and_clusters() -> None:
    shap_fig = build_grouped_shap_figure(
        {"fertility": 0.42, "age_structure": -0.18, "migration": 0.05},
        base_value=1.20,
        predicted_value=1.49,
        title="Grouped SHAP",
    )
    assert shap_fig.layout.showlegend is True
    assert len(shap_fig.data) == 1
    assert "non-causal" in str(shap_fig.layout.title.text).lower()

    twin_fig = build_twin_trajectories_figure(
        {
            "target_iso3": "PAK",
            "target_country_name": "Pakistan",
            "target_window": [2004, 2023],
            "target_trajectory": [
                {
                    "year": 2004,
                    "tfr": 4.5,
                    "median_age": 18.0,
                    "dependency_ratio_total": 80.0,
                    "urban_population_pct": 34.0,
                },
                {
                    "year": 2005,
                    "tfr": 4.4,
                    "median_age": 18.2,
                    "dependency_ratio_total": 79.0,
                    "urban_population_pct": 34.5,
                },
            ],
            "twins": [
                {
                    "rank": 1,
                    "twin_iso3": "PHL",
                    "window_start": 1984,
                    "window_end": 2003,
                    "matched_trajectory": [
                        {
                            "year": 1984,
                            "tfr": 4.6,
                            "median_age": 18.1,
                            "dependency_ratio_total": 81.0,
                            "urban_population_pct": 40.0,
                        },
                        {
                            "year": 1985,
                            "tfr": 4.5,
                            "median_age": 18.3,
                            "dependency_ratio_total": 80.0,
                            "urban_population_pct": 40.5,
                        },
                    ],
                }
            ],
        }
    )
    # 4 subplots x (1 target + 1 twin) = 8 traces
    assert len(twin_fig.data) == 8

    choro_fig = build_global_choropleth_figure(
        [
            {"iso3": "PAK", "country_name": "Pakistan", "value": 3.4},
            {"iso3": "JPN", "country_name": "Japan", "value": 1.2},
        ],
        indicator_label="TFR",
        unit="births/woman",
        year=2025,
        observation_type="projected",
    )
    assert len(choro_fig.data) == 1
    assert "projected" in str(choro_fig.layout.title.text).lower()

    cluster_fig = build_cluster_scatter_figure(
        [
            {
                "iso3": "PAK",
                "country_name": "Pakistan",
                "hdbscan_cluster": 0,
                "gmm_cluster": 0,
                "kmeans_cluster": 0,
                "raw_features": {"median_age": 20.6, "tfr": 3.4},
            },
            {
                "iso3": "QAT",
                "country_name": "Qatar",
                "hdbscan_cluster": -1,
                "gmm_cluster": 1,
                "kmeans_cluster": 1,
                "raw_features": {"median_age": 34.0, "tfr": 1.8},
            },
        ],
        algorithm="hdbscan",
        reference_year=2023,
    )
    assert len(cluster_fig.data) == 2
    assert "exploratory" in str(cluster_fig.layout.title.text).lower()


# ---------------------------------------------------------------------------
# T6.3 UI Polish tests: GET /v1/indicators, POST /v1/ask, animated pyramid, QA formatting
# ---------------------------------------------------------------------------


def test_api_client_list_indicators_and_ask_question() -> None:
    captured: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/v1/indicators":
            return httpx.Response(200, json={"data": {"total": 2, "indicators": []}})
        if request.url.path == "/v1/ask":
            return httpx.Response(
                200,
                json={
                    "data": {"audit_status": "verified", "direct_answer": "OK"},
                    "provenance": {},
                },
            )
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "missing"}})

    client = PopIntelApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    assert client.list_indicators()["data"]["total"] == 2
    assert client.list_indicators(domain="fertility")["data"]["total"] == 2
    assert client.list_indicators(source_id="world_bank_wdi")["data"]["total"] == 2
    assert (
        client.ask_question("  Compare PAK and JPN  ", include_tool_trace=True)["data"][
            "audit_status"
        ]
        == "verified"
    )

    assert captured[0][:3] == ("GET", "/v1/indicators", {})
    assert captured[1][:3] == ("GET", "/v1/indicators", {"domain": "fertility"})
    assert captured[2][:3] == ("GET", "/v1/indicators", {"source_id": "world_bank_wdi"})
    assert captured[3][:2] == ("POST", "/v1/ask")
    assert captured[3][3] == {
        "question": "Compare PAK and JPN",
        "include_tool_trace": True,
    }


def test_build_animated_pyramid_figure_locked_global_scale_and_positive_hover() -> None:
    age_groups = ["0-4", "5-9", "10-14", "15-19"]
    # Frame 2 (+30y) deliberately has 3x larger cohort values than Origin (2023)
    # to prove global max_val locks symmetric xaxis.range across every frame.
    snapshots = [
        {
            "year": 2023,
            "offset_years": 0,
            "observation_type": "estimated",
            "buckets": [
                {"age_group": grp, "male": 1_000_000.0, "female": 950_000.0} for grp in age_groups
            ],
        },
        {
            "year": 2038,
            "offset_years": 15,
            "observation_type": "simulated",
            "buckets": [
                {"age_group": grp, "male": 2_000_000.0, "female": 1_900_000.0} for grp in age_groups
            ],
        },
        {
            "year": 2053,
            "offset_years": 30,
            "observation_type": "simulated",
            "buckets": [
                {"age_group": grp, "male": 3_200_000.0, "female": 3_100_000.0} for grp in age_groups
            ],
        },
    ]

    fig = build_animated_pyramid_figure(
        snapshots,
        country_name="Pakistan",
        iso3="PAK",
        source_badge="Leslie Cohort Sim",
    )

    assert len(fig.frames) == 3
    assert len(fig.data) == 2

    # Locked symmetric x-axis range must accommodate the global max (3.2M) from frame 2
    x_lo, x_hi = fig.layout.xaxis.range
    assert x_lo == -x_hi
    assert x_hi >= 3_200_000.0
    assert all(not str(lbl).startswith("-") for lbl in fig.layout.xaxis.ticktext)

    # Play/Pause controls and 3 slider steps exist
    assert len(fig.layout.updatemenus) == 1
    assert [btn.label for btn in fig.layout.updatemenus[0].buttons] == ["Play", "Pause"]
    assert len(fig.layout.sliders) == 1
    assert len(fig.layout.sliders[0].steps) == 3

    # Base traces and every frame have negative male x, positive female x, positive customdata
    assert all(val <= 0 for val in fig.data[0].x)
    assert all(val >= 0 for val in fig.data[1].x)
    assert all(val > 0 for val in fig.data[0].customdata)
    assert all(val > 0 for val in fig.data[1].customdata)
    assert fig.data[0].marker.line.width == 0.0  # Origin is estimated (solid)

    frame_annotations = [str(f.layout.annotations[0].text) for f in fig.frames]
    assert "ESTIMATED" in frame_annotations[0]
    assert "SIMULATED" in frame_annotations[1]
    assert "SIMULATED" in frame_annotations[2]
    assert fig.frames[1].data[0].marker.line.width > 0.0  # Simulated is outlined/shaded
    for frame in fig.frames:
        assert all(val <= 0 for val in frame.data[0].x)
        assert all(val >= 0 for val in frame.data[1].x)
        assert all(val > 0 for val in frame.data[0].customdata)
        assert all(val > 0 for val in frame.data[1].customdata)


def test_build_animated_pyramid_figure_empty_snapshots_safe() -> None:
    fig = build_animated_pyramid_figure([], country_name="Pakistan", iso3="PAK")
    assert len(fig.data) == 0
    assert len(fig.frames) == 0
    assert len(fig.layout.annotations) >= 1
    assert "No pyramid snapshot" in str(fig.layout.annotations[0].text)


def test_source_badges_extended_and_qa_format_figure_rows() -> None:
    assert format_source_badges(["world_bank_wdi", "popintel_rag", "popintel_agent"]) == [
        "World Bank WDI",
        "PopIntel RAG",
        "PopIntel Agent",
    ]
    rows = _format_figure_rows(
        [
            {
                "label": "Pakistan Population 2023",
                "value": 247504495.0,
                "unit": "persons",
                "country_iso3": "PAK",
                "year_or_range": "2023",
                "observation_type": "estimated",
                "source_id": "un_wpp_2024",
                "evidence_ref": {
                    "tool_trace_id": "trace_1",
                    "json_path": "data.total_population",
                },
            }
        ]
    )
    assert len(rows) == 1
    assert rows[0]["Country"] == "PAK"
    assert rows[0]["Evidence Ref"] == "trace_1:data.total_population"
