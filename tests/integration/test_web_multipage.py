"""Integration tests for FastAPI-served multi-page web/ frontend and multi-turn /v1/ask."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.api.app import create_app
from popintel.db.store import PopIntelStore


def _make_multiturn_capturing_model(
    captured_prompts: list[str],
    *,
    fabricate_from_history: bool = False,
) -> FunctionModel:
    """Offline PydanticAI FunctionModel that records prompts and tests ledger binding."""

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        # Capture all user text parts sent to the model on step 0
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                content = getattr(part, "content", None)
                if isinstance(content, str) and "Current user question:" in content:
                    captured_prompts.append(content)

        # Look for an existing tool return from get_country_profile
        tool_payload: dict[str, Any] | None = None
        for msg in messages:
            for part in getattr(msg, "parts", ()):
                if getattr(part, "part_kind", "") == "tool-return":
                    raw = getattr(part, "content", None)
                    if isinstance(raw, dict):
                        tool_payload = raw
                    elif isinstance(raw, str):
                        tool_payload = json.loads(raw)

        if fabricate_from_history:
            # Adversarial: try to cite a number from prior chat history WITHOUT calling a tool
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_grounded_answer",
                        args={
                            "direct_answer": (
                                "From our earlier chat, Japan's population was 999.9M in 2023."
                            ),
                            "key_figures": [],
                            "tool_trace_ids": [],
                        },
                    )
                ]
            )

        if tool_payload is None:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile",
                        args={"iso3": "JPN", "year": 2023},
                    )
                ]
            )

        trace_id = str(tool_payload["tool_trace_id"])
        pop_val = float(tool_payload["data"]["total_population"])
        tfr_val = float(tool_payload["data"]["tfr"])
        pop_m = f"{pop_val / 1_000_000:.2f}M"
        tfr_s = f"{tfr_val:.2f}"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_grounded_answer",
                    args={
                        "direct_answer": (
                            f"### Japan Demographic Snapshot\n\n"
                            f"Following up on Japan (JPN), its estimated 2023 population was "
                            f"**{pop_m}** with a Total Fertility Rate of **{tfr_s}**."
                        ),
                        "key_figures": [
                            {
                                "label": "Japan 2023 Population",
                                "value": pop_val,
                                "unit": "persons",
                                "country_iso3": "JPN",
                                "year_or_range": "2023",
                                "observation_type": "estimated",
                                "source_id": "un_wpp_2024",
                                "evidence_ref": {
                                    "tool_trace_id": trace_id,
                                    "json_path": "data.total_population",
                                },
                            },
                            {
                                "label": "Japan 2023 TFR",
                                "value": tfr_val,
                                "unit": "births per woman",
                                "country_iso3": "JPN",
                                "year_or_range": "2023",
                                "observation_type": "estimated",
                                "source_id": "un_wpp_2024",
                                "evidence_ref": {
                                    "tool_trace_id": trace_id,
                                    "json_path": "data.tfr",
                                },
                            },
                        ],
                        "tool_trace_ids": [trace_id],
                    },
                )
            ]
        )

    return FunctionModel(_model_fn)


@pytest.mark.asyncio
async def test_web_multipage_routes_static_assets_and_api_coexistence(tmp_path: Path) -> None:
    """Verify GET /, GET /chat, and GET /static/* serve cleanly alongside /v1/* and /docs."""
    db_path = tmp_path / "web_synth.duckdb"
    with PopIntelStore(db_path) as store:
        seed_synthetic_store(store, years=(2021, 2022, 2023, 2024))

    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Landing page (GET /)
            r_home = await client.get("/")
            assert r_home.status_code == 200
            assert "text/html" in r_home.headers["content-type"]
            home_html = r_home.text
            assert "PopIntel" in home_html
            assert "Embedded DuckDB" in home_html
            assert "PostgreSQL" not in home_html
            assert 'href="/chat"' in home_html
            assert 'href="/docs"' in home_html
            assert "Leslie Pyramid Simulator" in home_html
            assert "/static/styles.css" in home_html
            assert "/static/landing.js" in home_html
            assert "/static/img/logo.png" in home_html
            assert "/static/img/icon.png" in home_html

            # 2. Gemini-style chatbot page (GET /chat)
            r_chat = await client.get("/chat")
            assert r_chat.status_code == 200
            assert "text/html" in r_chat.headers["content-type"]
            chat_html = r_chat.text
            assert "New Chat" in chat_html
            assert "What is the reason India has the most population?" in chat_html
            assert "Why is Japan's population shrinking?" in chat_html
            assert "/static/chat.js" in chat_html
            assert "/static/img/logo.png" in chat_html
            assert "/static/img/icon.png" in chat_html

            # 3. Static assets (CSS + JS + reduced-motion + XSS guard + live simulator wiring)
            r_css = await client.get("/static/styles.css")
            assert r_css.status_code == 200
            assert "prefers-reduced-motion: reduce" in r_css.text
            assert ".galaxy-star" in r_css.text

            r_galaxy = await client.get("/static/galaxy.js")
            assert r_galaxy.status_code == 200
            assert "initGalaxyLayers" in r_galaxy.text

            r_landing = await client.get("/static/landing.js")
            assert r_landing.status_code == 200
            assert "/v1/simulate/cohort" in r_landing.text
            assert "/chat?q=" in r_landing.text

            r_chat_js = await client.get("/static/chat.js")
            assert r_chat_js.status_code == 200
            assert "renderSafeMarkdown" in r_chat_js.text
            assert "escapeHtml" in r_chat_js.text
            assert "/v1/ask" in r_chat_js.text
            assert "/static/img/icon.png" in r_chat_js.text

            # 3b. Brand assets & favicon
            r_logo = await client.get("/static/img/logo.png")
            assert r_logo.status_code == 200
            assert "image/png" in r_logo.headers["content-type"]
            assert len(r_logo.content) > 1000

            r_icon = await client.get("/static/img/icon.png")
            assert r_icon.status_code == 200
            assert "image/png" in r_icon.headers["content-type"]
            assert len(r_icon.content) > 1000

            r_fav = await client.get("/favicon.ico")
            assert r_fav.status_code == 200
            assert len(r_fav.content) > 500

            # 4. Existing REST API & OpenAPI docs remain untouched
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_docs = await client.get("/docs")
            assert r_docs.status_code == 200

            r_countries = await client.get("/v1/countries")
            assert r_countries.status_code == 200
            assert r_countries.json()["data"]["total"] == 3


@pytest.mark.asyncio
async def test_ask_multiturn_history_forwarding_and_strict_current_turn_auditing(
    tmp_path: Path,
) -> None:
    """Verify AskRequest.history resolves follow-ups while never bypassing the Claim Auditor."""
    db_path = tmp_path / "web_qa.duckdb"
    with PopIntelStore(db_path) as store:
        seed_synthetic_store(store, years=(2021, 2022, 2023))

    captured: list[str] = []
    app_ok = create_app(
        db_path=db_path,
        llm_model_override=_make_multiturn_capturing_model(captured, fabricate_from_history=False),
    )

    history = [
        {"role": "user", "content": "Tell me about Pakistan's 2023 population."},
        {"role": "assistant", "content": "Pakistan had a large youthful population in 2023."},
    ]

    async with app_ok.router.lifespan_context(app_ok):
        transport = httpx.ASGITransport(app=app_ok)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r = await client.post(
                "/v1/ask",
                json={
                    "question": "And what about Japan?",
                    "include_tool_trace": True,
                    "history": history,
                },
            )
            assert r.status_code == 200, r.text
            data = r.json()["data"]
            assert data["audit_status"] == "verified"
            assert len(data["key_figures"]) == 2
            assert any("Pakistan" in p and "And what about Japan?" in p for p in captured)

            # History length cap (> 10 turns) rejected cleanly with HTTP 422
            too_long = [{"role": "user", "content": f"Turn {i}"} for i in range(11)]
            r_422 = await client.post(
                "/v1/ask",
                json={"question": "What about Japan?", "history": too_long},
            )
            assert r_422.status_code == 422

    # Adversarial check: numbers copied from prior history without a fresh tool call MUST abstain
    app_adv = create_app(
        db_path=db_path,
        llm_model_override=_make_multiturn_capturing_model([], fabricate_from_history=True),
    )
    async with app_adv.router.lifespan_context(app_adv):
        transport = httpx.ASGITransport(app=app_adv)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_adv = await client.post(
                "/v1/ask",
                json={
                    "question": "And what about Japan?",
                    "include_tool_trace": True,
                    "history": [
                        {"role": "assistant", "content": "Japan's population was 999.9M in 2023."}
                    ],
                },
            )
            assert r_adv.status_code == 200, r_adv.text
            adv_data = r_adv.json()["data"]
            assert adv_data["audit_status"] == "abstained"
            assert "999.9M" not in adv_data["direct_answer"]
