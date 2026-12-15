"""ASGI integration tests for Phase 4 POST /v1/ask endpoint (T5.4 / API-01 / AGENT-02).

Triggers real FastAPI lifespan startup/shutdown over a temporary DuckDB file with offline
PydanticAI ``FunctionModel`` overrides (zero live LLM API calls, clean Windows lock release).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.api.app import create_app
from popintel.config import RuntimeSettings
from popintel.db.store import PopIntelStore


def _last_tool_return(messages: list[ModelMessage]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for msg in messages:
        for part in msg.parts:
            if getattr(part, "part_kind", "") == "tool-return" and isinstance(part.content, dict):
                found = part.content
    return found


def _pak_answer(tool_ret: dict[str, Any], prose: str) -> dict[str, Any]:
    trace_id = str(tool_ret["tool_trace_id"])
    pop_val = float(tool_ret["data"]["total_population"])
    return {
        "direct_answer": prose,
        "key_figures": [
            {
                "label": "Pakistan 2023 population",
                "value": pop_val,
                "unit": "persons",
                "country_iso3": "PAK",
                "year_or_range": "2023",
                "observation_type": "estimated",
                "source_id": "un_wpp_2024",
                "evidence_ref": {
                    "tool_trace_id": trace_id,
                    "json_path": "data.total_population",
                },
            }
        ],
        "methodology_citations": [],
        "assumptions": ["Synthetic fixture."],
        "limitations": [],
        "audit_status": "verified",
        "audit_notes": [],
        "tool_trace_ids": [trace_id],
    }


def _seed_temp_db(db_path: Path) -> None:
    with PopIntelStore(db_path) as store:
        seed_synthetic_store(store)


@pytest.mark.asyncio
async def test_api_ask_verified_repaired_abstained_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "phase4_test.duckdb"
    _seed_temp_db(db_path)

    mode_state = {"mode": "verified", "draft_calls": 0}

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_ret = _last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "PAK", "year": 2023}
                    )
                ]
            )
        pop_val = float(tool_ret["data"]["total_population"])
        mode_state["draft_calls"] += 1
        mode = mode_state["mode"]

        if mode == "verified":
            payload = _pak_answer(
                tool_ret, f"Pakistan's estimated 2023 population was {pop_val:,.0f}."
            )
        elif mode == "repair":
            if mode_state["draft_calls"] == 1:
                payload = _pak_answer(tool_ret, "Pakistan's estimated 2023 population was 777M.")
            else:
                payload = _pak_answer(
                    tool_ret, f"Pakistan's estimated 2023 population was {pop_val:,.0f}."
                )
        else:
            payload = _pak_answer(
                tool_ret, "Pakistan had 777M people in 2023, which proves that policy failed."
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    app = create_app(
        db_path=db_path,
        llm_model_override=FunctionModel(_model_fn),
        runtime_settings=RuntimeSettings(popintel_llm_provider="gemini"),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Verified
            r1 = await client.post(
                "/v1/ask",
                json={
                    "question": "What was Pakistan's population in 2023?",
                    "include_tool_trace": True,
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["data"]["audit_status"] == "verified"
            assert body1["data"]["repair_attempted"] is False
            assert len(body1["data"]["key_figures"]) == 1
            assert len(body1["data"]["tool_traces"]) == 1
            assert "provenance" in body1

            # 2. Repaired & verified
            mode_state["mode"] = "repair"
            mode_state["draft_calls"] = 0
            r2 = await client.post(
                "/v1/ask",
                json={
                    "question": "What was Pakistan's population in 2023?",
                    "include_tool_trace": False,
                },
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["data"]["audit_status"] == "repaired_verified"
            assert body2["data"]["repair_attempted"] is True
            assert body2["data"]["tool_traces"] == []

            # 3. Fail-closed abstention
            mode_state["mode"] = "abstain"
            mode_state["draft_calls"] = 0
            r3 = await client.post(
                "/v1/ask",
                json={"question": "What was Pakistan's population in 2023?"},
            )
            assert r3.status_code == 200
            body3 = r3.json()
            assert body3["data"]["audit_status"] == "abstained"
            assert "777M" not in body3["data"]["direct_answer"]
            assert len(body3["data"]["key_figures"]) == 1

            # 4. 422 on invalid question
            r4 = await client.post("/v1/ask", json={"question": "  "})
            assert r4.status_code == 422
            assert "error" in r4.json()

    # Confirm DuckDB connection closed cleanly on Windows (can re-open write lock)
    with PopIntelStore(db_path) as check_store:
        assert check_store.query_df("SELECT iso3 FROM countries").shape[0] == 3


@pytest.mark.asyncio
async def test_api_ask_returns_503_not_ready_when_cloud_key_missing(tmp_path: Path) -> None:
    db_path = tmp_path / "phase4_nokey.duckdb"
    _seed_temp_db(db_path)

    app = create_app(
        db_path=db_path,
        runtime_settings=RuntimeSettings(
            popintel_llm_provider="gemini",
            gemini_api_key=None,
        ),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/ask",
                json={"question": "What was Pakistan's population in 2023?"},
            )
            assert resp.status_code == 503
            err = resp.json()["error"]
            assert err["code"] == "not_ready"
            assert "GEMINI_API_KEY" in err["message"]


@pytest.mark.asyncio
async def test_api_indicators_catalog_wb_trends_and_model_artifact_invalid(tmp_path: Path) -> None:
    """Verify GET /v1/indicators, multi-source WB trends+lineage, and 500 model_artifact_invalid."""
    db_path = tmp_path / "phase4_catalog_wb.duckdb"
    with PopIntelStore(db_path) as store:
        seed_synthetic_store(store)
        store.register_data_source(
            source_id="world_bank_wdi",
            publisher="World Bank Group",
            dataset_name="World Development Indicators",
            release_version="2026.12",
            source_url="https://api.worldbank.org/v2",
            license_name="CC BY 4.0",
        )
        store.execute(
            """
            INSERT INTO indicators (
                indicator_id, source_id, source_code, indicator_name,
                domain, unit, frequency, is_derived
            ) VALUES (
                'wb_tfr', 'world_bank_wdi', 'SP.DYN.TFRT.IN', 'WB Total Fertility Rate',
                'fertility', 'births_per_woman', 'annual', FALSE
            )
            """
        )
        store.execute(
            """
            INSERT INTO indicator_lineage (
                indicator_id, upstream_source_id, relationship_type, notes
            ) VALUES (
                'wb_tfr', 'un_wpp_2024', 'republished', 'Derived from UN WPP'
            )
            """
        )
        store.execute(
            """
            INSERT INTO country_demographics (
                iso3, year, indicator_id, value, observation_type,
                variant, source_id, ingested_at_utc
            ) VALUES (
                'PAK', 2023, 'wb_tfr', 3.45, 'observed',
                'medium', 'world_bank_wdi', CURRENT_TIMESTAMP
            )
            """
        )
        # Register a tampered model artifact so POST /v1/ml/predict triggers model_artifact_invalid
        bad_artifact = tmp_path / "tampered.joblib"
        bad_artifact.write_bytes(b"corrupted-bytes")
        store.execute(
            """
            INSERT INTO model_registry (
                model_version, model_family, task_type, target_name, horizon_years,
                feature_schema_json, hyperparams_json, metrics_json, dataset_version,
                trained_cutoff_year, artifact_sha256, artifact_path, created_at_utc, is_active
            ) VALUES (
                'ridge_tampered', 'ridge_regression', 'regression',
                'annualized_5y_growth_pct', 5, '{}', '{}', '{}', '2026.12',
                2023, '0000000000000000000000000000000000000000000000000000000000000000',
                ?, CURRENT_TIMESTAMP, TRUE
            )
            """,
            [str(bad_artifact)],
        )

    app = create_app(db_path=db_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. GET /v1/indicators includes UN + WB indicators, coverage %, and lineage warnings
            r_ind = await client.get("/v1/indicators")
            assert r_ind.status_code == 200
            ind_body = r_ind.json()
            assert ind_body["data"]["total"] >= 8
            wb_item = next(
                i for i in ind_body["data"]["indicators"] if i["indicator_id"] == "wb_tfr"
            )
            assert wb_item["source_id"] == "world_bank_wdi"
            assert wb_item["coverage_pct"] == 100.0
            assert len(wb_item["lineage_warnings"]) == 1
            assert "un_wpp_2024" in wb_item["lineage_warnings"][0]

            # 2. GET /v1/countries/PAK/trends returns multi-source WB + UN series & lineage warning
            r_tr = await client.get(
                "/v1/countries/PAK/trends",
                params={"indicators": "tfr,wb_tfr", "start_year": 2022, "end_year": 2023},
            )
            assert r_tr.status_code == 200
            tr_body = r_tr.json()
            by_id = {s["indicator_id"]: s for s in tr_body["data"]["series"]}
            assert len(by_id["wb_tfr"]["points"]) == 1
            assert by_id["wb_tfr"]["points"][0]["value"] == pytest.approx(3.45)
            assert set(tr_body["provenance"]["source_ids"]) == {"un_wpp_2024", "world_bank_wdi"}
            assert any("wb_tfr" in w for w in tr_body["provenance"]["lineage_warnings"])

            # 3. Tampered artifact returns HTTP 500 with error.code == 'model_artifact_invalid'
            r_bad = await client.post(
                "/v1/ml/predict",
                json={"iso3": "PAK", "origin_year": 2018, "model_version": "active"},
            )
            assert r_bad.status_code == 500
            assert r_bad.json()["error"]["code"] == "model_artifact_invalid"
