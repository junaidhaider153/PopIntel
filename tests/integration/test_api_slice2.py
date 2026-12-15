"""ASGI integration tests for Slice 2 FastAPI endpoints, lifespan locks, and error envelopes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.api.app import create_app
from popintel.db.store import PopIntelStore


def _make_seeded_db(path: Path) -> Path:
    with PopIntelStore(path) as store:
        seed_synthetic_store(store, years=(2019, 2020, 2021, 2022, 2023, 2024))
    return path


async def test_api_endpoints_lifespan_concurrency_and_clean_shutdown(tmp_path: Path) -> None:
    db_path = _make_seeded_db(tmp_path / "api_slice2.duckdb")
    api_app = create_app(db_path=db_path)

    async with (
        api_app.router.lifespan_context(api_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://127.0.0.1:8000",
        ) as client,
    ):
        assert api_app.state.store is not None
        assert api_app.state.store.read_only is True

        # 1. OpenAPI & Swagger /docs available
        docs_res = await client.get("/docs")
        assert docs_res.status_code == 200
        schema_res = await client.get("/openapi.json")
        assert schema_res.status_code == 200
        paths = schema_res.json()["paths"]
        for expected in (
            "/health",
            "/v1/countries",
            "/v1/countries/{iso3}",
            "/v1/countries/{iso3}/trends",
            "/v1/compare",
            "/v1/simulate/cohort",
        ):
            assert expected in paths

        # 2. GET /health
        health_res = await client.get("/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["status"] == "ok"
        assert health["countries_count"] == 3
        assert health["ingest_mode"] == "sample"

        # 3. GET /v1/countries (with region filter)
        c_res = await client.get("/v1/countries", params={"region": "Asia"})
        assert c_res.status_code == 200
        c_body = c_res.json()
        assert c_body["data"]["total"] == 2
        assert {c["iso3"] for c in c_body["data"]["countries"]} == {"PAK", "JPN"}
        assert "provenance" in c_body

        # 4. GET /v1/countries/{iso3}
        prof_res = await client.get("/v1/countries/PAK", params={"year": 2023})
        assert prof_res.status_code == 200
        prof = prof_res.json()
        assert prof["data"]["iso3"] == "PAK"
        assert prof["data"]["observation_type"] == "estimated"
        assert len(prof["data"]["age_sex_pyramid"]) == 21
        assert prof["provenance"]["year_range"] == [2023, 2023]

        # 5. GET /v1/countries/{iso3}/trends (alias + include_projected=false)
        tr_res = await client.get(
            "/v1/countries/PAK/trends",
            params={
                "indicators": "population_total,tfr",
                "start_year": 2020,
                "end_year": 2024,
                "include_projected": "false",
            },
        )
        assert tr_res.status_code == 200
        tr = tr_res.json()
        assert [s["indicator_id"] for s in tr["data"]["series"]] == ["population_jan1", "tfr"]
        assert max(p["year"] for p in tr["data"]["series"][0]["points"]) == 2023

        # 6. POST /v1/compare
        cmp_res = await client.post(
            "/v1/compare",
            json={"iso3_codes": ["PAK", "JPN"], "start_year": 2020, "end_year": 2023},
        )
        assert cmp_res.status_code == 200
        cmp_body = cmp_res.json()
        assert [e["iso3"] for e in cmp_body["data"]["entries"]] == ["PAK", "JPN"]
        assert "absolute_change_persons" in cmp_body["data"]["entries"][0]
        assert "annualized_growth_pct" in cmp_body["data"]["entries"][0]

        # 7. POST /v1/simulate/cohort
        sim_res = await client.post(
            "/v1/simulate/cohort",
            json={
                "iso3": "PAK",
                "origin_year": 2023,
                "horizon_years": 20,
                "tfr_target": 2.1,
                "life_expectancy_delta_years": 2.0,
                "annual_migration_shock": -5000.0,
            },
        )
        assert sim_res.status_code == 200
        sim_body = sim_res.json()
        assert sim_body["data"]["target_year"] == 2043
        assert len(sim_body["data"]["trajectory"]) == 21
        assert sim_body["data"]["trajectory"][0]["observation_type"] == "estimated"
        assert sim_body["data"]["trajectory"][-1]["observation_type"] == "simulated"
        assert sim_body["data"]["momentum_decomposition"] is not None
        assert sim_body["provenance"]["observation_types"] == ["estimated", "simulated"]

        # 8. Concurrent reads under FastAPI must complete cleanly with zero DuckDB race errors.
        concurrent_responses = await asyncio.gather(
            client.get("/v1/countries/PAK"),
            client.get("/v1/countries/JPN"),
            client.get("/v1/countries/NAM"),
            client.post(
                "/v1/compare",
                json={"iso3_codes": ["PAK", "JPN"], "start_year": 2020, "end_year": 2023},
            ),
            client.post(
                "/v1/simulate/cohort",
                json={"iso3": "PAK", "origin_year": 2023, "horizon_years": 10},
            ),
        )
        assert all(r.status_code == 200 for r in concurrent_responses)

    # After lifespan shutdown, store MUST be closed and Windows file lock completely released.
    assert api_app.state.store is None
    with PopIntelStore(db_path, read_only=False) as rw_store:
        rw_store.set_schema_meta("api_shutdown_check", "unlocked")
        assert rw_store.get_schema_meta()["api_shutdown_check"] == "unlocked"


async def test_api_typed_error_envelopes_404_422_and_503(tmp_path: Path) -> None:
    db_path = _make_seeded_db(tmp_path / "api_errors.duckdb")
    api_app = create_app(db_path=db_path)

    async with (
        api_app.router.lifespan_context(api_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://127.0.0.1:8000",
        ) as client,
    ):
        # 404 unknown_country_code
        r404 = await client.get("/v1/countries/ZZZ")
        assert r404.status_code == 404
        assert r404.json()["error"]["code"] == "unknown_country_code"

        # 404 unknown_indicator
        r_ind = await client.get("/v1/countries/PAK/trends", params={"indicators": "not_real"})
        assert r_ind.status_code == 404
        assert r_ind.json()["error"]["code"] == "unknown_indicator"

        # 422 input_out_of_bounds
        r_oob = await client.post(
            "/v1/simulate/cohort",
            json={"iso3": "PAK", "origin_year": 2023, "horizon_years": 99},
        )
        assert r_oob.status_code == 422
        assert r_oob.json()["error"]["code"] == "input_out_of_bounds"

        # 422 invalid_year_range
        r_yr = await client.post(
            "/v1/compare",
            json={"iso3_codes": ["PAK", "JPN"], "start_year": 2023, "end_year": 2020},
        )
        assert r_yr.status_code == 422
        assert r_yr.json()["error"]["code"] == "invalid_year_range"

        # 422 invalid_request (FastAPI RequestValidationError mapped to standard ErrorEnvelope)
        r_val = await client.post(
            "/v1/simulate/cohort", json={"iso3": "PAK", "horizon_years": "bad"}
        )
        assert r_val.status_code == 422
        assert r_val.json()["error"]["code"] == "invalid_request"
        assert "errors" in r_val.json()["error"]["details"]

    # 503 not_ready when DB file does not exist
    missing_app = create_app(db_path=tmp_path / "missing.duckdb")
    async with (
        missing_app.router.lifespan_context(missing_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=missing_app),
            base_url="http://127.0.0.1:8000",
        ) as client,
    ):
        r503 = await client.get("/health")
        assert r503.status_code == 503
        assert r503.json()["error"]["code"] == "not_ready"

    # 503 not_ready when DB exists with schema but zero data rows
    empty_db = tmp_path / "empty.duckdb"
    with PopIntelStore(empty_db) as s:
        s.bootstrap_schema()
    empty_app = create_app(db_path=empty_db)
    async with (
        empty_app.router.lifespan_context(empty_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=empty_app),
            base_url="http://127.0.0.1:8000",
        ) as client,
    ):
        r503_empty = await client.get("/health")
        assert r503_empty.status_code == 503
        assert r503_empty.json()["error"]["code"] == "not_ready"


@pytest.mark.parametrize("bad_iso", ["PK", "123"])
async def test_api_rejects_malformed_iso3_as_404(tmp_path: Path, bad_iso: str) -> None:
    db_path = _make_seeded_db(tmp_path / f"iso_{bad_iso}.duckdb")
    api_app = create_app(db_path=db_path)
    async with (
        api_app.router.lifespan_context(api_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://127.0.0.1:8000",
        ) as client,
    ):
        resp = await client.get(f"/v1/countries/{bad_iso}")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "unknown_country_code"
