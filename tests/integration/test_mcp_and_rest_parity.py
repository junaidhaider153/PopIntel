"""Integration tests for REST <-> MCP payload parity, mounted /mcp HTTP, and stdio CLI (T6.2).

Verifies ``API-01`` & ``API-02`` end-to-end offline against a shared synthetic Phase 3+4 DuckDB:
1. 1:1 data & provenance parity across all 7 MCP tools (including ``search_methodology_docs`` vs
   ``PopIntelAgentToolset``), both MCP catalog resources, and typed error codes.
2. Live mounted Streamable HTTP ``http://127.0.0.1:<port>/mcp`` via FastMCP 4.2.9's
   ``StreamableHttpTransport``, CORS enforcement, and clean DuckDB write-lock release on shutdown.
3. Real subprocess ``python -m popintel.cli mcp --db <path>`` stdio JSON-RPC handshake bounded by
   a 30s timeout, confirming zero stdout banner/log corruption and clean DuckDB lock release.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from tests.integration.test_api_phase3 import _build_synthetic_phase3_env

from popintel.agent.tools import PopIntelAgentToolset
from popintel.api.app import create_app
from popintel.db.store import PopIntelStore
from popintel.mcp.server import EXPECTED_MCP_RESOURCE_URIS, EXPECTED_MCP_TOOL_NAMES
from popintel.rag.embedder import HashingEmbedder
from popintel.rag.indexer import DocumentSpec, index_documents
from popintel.rag.retriever import build_rag_search_fn


def _strip_volatile_ts(envelope: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow Envelope copy with volatile generated_at_utc removed for comparison."""
    out = dict(envelope)
    prov = out.get("provenance")
    if isinstance(prov, dict):
        prov_copy = dict(prov)
        prov_copy.pop("generated_at_utc", None)
        out["provenance"] = prov_copy
    return out


def _extract_tool_json(result: Any) -> dict[str, Any]:
    if getattr(result, "structured_content", None) is not None:
        sc = result.structured_content
        if isinstance(sc, dict):
            return sc
    for item in getattr(result, "content", ()):
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parsed: Any = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not decode JSON from MCP tool result: {result!r}")


def _extract_resource_json(contents: Any) -> dict[str, Any]:
    for item in contents:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parsed: Any = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not decode JSON from MCP resource result: {contents!r}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def parity_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Build one shared synthetic Phase 3+4 DB (UN + WB + ML + RAG) for all T6.2 tests."""
    root = tmp_path_factory.mktemp("mcp_rest_parity")
    db_path, reports_dir = _build_synthetic_phase3_env(root)

    md_path = root / "methodology_brief.md"
    md_path.write_text(
        "# Demographic Momentum\n"
        "Demographic momentum isolates population growth attributable to a youthful age "
        "structure when fertility drops immediately to replacement level.\n\n"
        "# Historical Cutoff\n"
        "UN WPP 2024 historical estimates end in 2023; years from 2024 onward are projections.\n",
        encoding="utf-8",
    )
    with PopIntelStore(db_path) as store:
        index_documents(
            store,
            [
                DocumentSpec(
                    doc_id="parity_methodology_brief",
                    path=md_path,
                    title="PopIntel Parity Methodology Brief",
                    publisher="PopIntel",
                )
            ],
            embedder=HashingEmbedder(dim=384),
            clear_existing=True,
        )
    return db_path, reports_dir


@pytest.mark.asyncio
async def test_rest_and_mcp_in_memory_payload_parity(parity_env: tuple[Path, Path]) -> None:
    """Assert 1:1 parity across all 7 MCP tools, 2 resources, and typed error codes."""
    db_path, reports_dir = parity_env
    app = create_app(db_path=db_path, reports_dir=reports_dir)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client,
            Client(app.state.mcp_server) as mcp_client,
        ):
            # Verify exact tool & resource rosters on the mounted FastAPI MCP server
            tools = await mcp_client.list_tools()
            resources = await mcp_client.list_resources()
            assert {t.name for t in tools} == set(EXPECTED_MCP_TOOL_NAMES)
            assert {str(r.uri) for r in resources} == set(EXPECTED_MCP_RESOURCE_URIS)

            # 1. get_country_profile <-> GET /v1/countries/PAK?year=2023
            rest_prof = (await http_client.get("/v1/countries/PAK", params={"year": 2023})).json()
            mcp_prof = _extract_tool_json(
                await mcp_client.call_tool("get_country_profile", {"iso3": "PAK", "year": 2023})
            )
            assert _strip_volatile_ts(mcp_prof) == _strip_volatile_ts(rest_prof)

            # 2. compare_countries <-> POST /v1/compare
            cmp_req = {"iso3_codes": ["PAK", "JPN"], "start_year": 2015, "end_year": 2023}
            rest_cmp = (await http_client.post("/v1/compare", json=cmp_req)).json()
            mcp_cmp = _extract_tool_json(await mcp_client.call_tool("compare_countries", cmp_req))
            assert _strip_volatile_ts(mcp_cmp) == _strip_volatile_ts(rest_cmp)

            # 3. decompose_demographic_momentum <-> POST /v1/simulate/cohort (baseline)
            rest_mom = (
                await http_client.post(
                    "/v1/simulate/cohort",
                    json={
                        "iso3": "PAK",
                        "origin_year": 2023,
                        "horizon_years": 15,
                        "tfr_target": None,
                        "include_momentum_decomposition": True,
                    },
                )
            ).json()
            mcp_mom = _extract_tool_json(
                await mcp_client.call_tool(
                    "decompose_demographic_momentum",
                    {"iso3": "PAK", "origin_year": 2023, "horizon_years": 15},
                )
            )
            assert _strip_volatile_ts(mcp_mom) == _strip_volatile_ts(rest_mom)

            # 4. run_cohort_simulation <-> POST /v1/simulate/cohort (active scenario + migration)
            sim_req = {
                "iso3": "PAK",
                "origin_year": 2023,
                "horizon_years": 20,
                "tfr_target": 2.1,
                "tfr_convergence_years": 10,
                "migration_multiplier": 1.2,
                "annual_migration_shock": -5000.0,
                "life_expectancy_delta_years": 2.0,
                "mortality_convergence_years": 10,
                "include_momentum_decomposition": True,
            }
            rest_sim = (await http_client.post("/v1/simulate/cohort", json=sim_req)).json()
            mcp_sim = _extract_tool_json(
                await mcp_client.call_tool("run_cohort_simulation", sim_req)
            )
            assert _strip_volatile_ts(mcp_sim) == _strip_volatile_ts(rest_sim)

            # 5. predict_5y_growth <-> POST /v1/ml/predict
            pred_req = {"iso3": "PAK", "origin_year": 2018, "model_version": "active"}
            rest_pred = (await http_client.post("/v1/ml/predict", json=pred_req)).json()
            mcp_pred = _extract_tool_json(await mcp_client.call_tool("predict_5y_growth", pred_req))
            assert _strip_volatile_ts(mcp_pred) == _strip_volatile_ts(rest_pred)

            # 6. find_demographic_twins <-> POST /v1/ml/twins
            twins_req = {"iso3": "PAK", "reference_year": 2023, "top_k": 2}
            rest_twins = (await http_client.post("/v1/ml/twins", json=twins_req)).json()
            mcp_twins = _extract_tool_json(
                await mcp_client.call_tool("find_demographic_twins", twins_req)
            )
            assert _strip_volatile_ts(mcp_twins) == _strip_volatile_ts(rest_twins)

            # 7. search_methodology_docs <-> PopIntelAgentToolset.search_methodology_docs
            rag_query = "demographic momentum replacement level"
            mcp_rag = _extract_tool_json(
                await mcp_client.call_tool(
                    "search_methodology_docs",
                    {"query": rag_query, "top_k": 3},
                )
            )
            agent_toolset = PopIntelAgentToolset(
                app.state.store,
                reports_dir=reports_dir,
                rag_search_fn=build_rag_search_fn(app.state.store, store_lock=app.state.store_lock),
                store_lock=app.state.store_lock,
            )
            agent_rag = agent_toolset.search_methodology_docs(rag_query, top_k=3)
            assert agent_rag["status"] == "ok"
            assert (
                mcp_rag["data"]["protocol_boundaries"] == agent_rag["data"]["protocol_boundaries"]
            )
            assert (
                mcp_rag["data"]["untrusted_text_notice"]
                == agent_rag["data"]["untrusted_text_notice"]
            )
            assert mcp_rag["data"]["total_passages"] == agent_rag["data"]["total_passages"] >= 1
            mcp_passages = mcp_rag["data"]["passages"]
            agent_passages = agent_rag["data"]["passages"]
            assert [p["chunk_id"] for p in mcp_passages] == [p["chunk_id"] for p in agent_passages]
            assert [p["rrf_score"] for p in mcp_passages] == [
                p["rrf_score"] for p in agent_passages
            ]
            assert [p["untrusted_data_notice"] for p in mcp_passages] == [
                p["untrusted_data_notice"] for p in agent_passages
            ]

            # Resource 1: popintel://catalog/countries <-> GET /v1/countries?sovereign_only=true
            rest_countries = (
                await http_client.get("/v1/countries", params={"sovereign_only": True})
            ).json()
            mcp_countries = _extract_resource_json(
                await mcp_client.read_resource("popintel://catalog/countries")
            )
            assert _strip_volatile_ts(mcp_countries) == _strip_volatile_ts(rest_countries)

            # Resource 2: popintel://catalog/indicators <-> GET /v1/indicators
            rest_indicators = (await http_client.get("/v1/indicators")).json()
            mcp_indicators = _extract_resource_json(
                await mcp_client.read_resource("popintel://catalog/indicators")
            )
            assert _strip_volatile_ts(mcp_indicators) == _strip_volatile_ts(rest_indicators)

            # Error code parity across REST & MCP
            rest_404 = await http_client.get("/v1/countries/ZZZ")
            mcp_404 = _extract_tool_json(
                await mcp_client.call_tool("get_country_profile", {"iso3": "ZZZ", "year": 2023})
            )
            assert rest_404.status_code == 404
            assert (
                rest_404.json()["error"]["code"]
                == mcp_404["error"]["code"]
                == ("unknown_country_code")
            )

            rest_proj = await http_client.post(
                "/v1/ml/predict", json={"iso3": "PAK", "origin_year": 2025}
            )
            mcp_proj = _extract_tool_json(
                await mcp_client.call_tool(
                    "predict_5y_growth", {"iso3": "PAK", "origin_year": 2025}
                )
            )
            assert rest_proj.status_code == 422
            assert (
                rest_proj.json()["error"]["code"]
                == mcp_proj["error"]["code"]
                == ("projected_data_forbidden")
            )

            rest_oob = await http_client.post(
                "/v1/simulate/cohort",
                json={"iso3": "PAK", "origin_year": 2023, "horizon_years": 99},
            )
            mcp_oob = _extract_tool_json(
                await mcp_client.call_tool(
                    "run_cohort_simulation",
                    {"iso3": "PAK", "origin_year": 2023, "horizon_years": 99},
                )
            )
            assert rest_oob.status_code == 422
            assert (
                rest_oob.json()["error"]["code"]
                == mcp_oob["error"]["code"]
                == ("input_out_of_bounds")
            )


@pytest.mark.asyncio
async def test_mounted_http_mcp_endpoint_cors_and_clean_shutdown(
    parity_env: tuple[Path, Path],
) -> None:
    """Verify real Streamable HTTP at http://127.0.0.1:<port>/mcp, CORS, and DuckDB lock release."""
    db_path, reports_dir = parity_env
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app = create_app(db_path=db_path, reports_dir=reports_dir)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        # Poll /health until Uvicorn + combined lifespans are ready
        deadline = time.monotonic() + 20.0
        ready = False
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except httpx.RequestError:
                pass
            time.sleep(0.15)
        assert ready, f"Uvicorn server failed to start on {base_url}"

        # CORS check: allow localhost:8501, reject unknown origin
        async with httpx.AsyncClient(base_url=base_url) as client:
            ok_cors = await client.get("/health", headers={"Origin": "http://127.0.0.1:8501"})
            assert ok_cors.status_code == 200
            assert ok_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8501"

            bad_cors = await client.get("/health", headers={"Origin": "https://untrusted.example"})
            assert bad_cors.status_code == 200
            assert bad_cors.headers.get("access-control-allow-origin") is None

            rest_prof = (await client.get("/v1/countries/PAK", params={"year": 2023})).json()
            rest_inds = (await client.get("/v1/indicators")).json()

        # Real FastMCP 4.2.9 StreamableHttpTransport directly against /mcp (no trailing-slash hack)
        mcp_transport = StreamableHttpTransport(url=f"{base_url}/mcp")
        async with Client(mcp_transport) as mcp_client:
            tools = await mcp_client.list_tools()
            resources = await mcp_client.list_resources()
            assert {t.name for t in tools} == set(EXPECTED_MCP_TOOL_NAMES)
            assert {str(r.uri) for r in resources} == set(EXPECTED_MCP_RESOURCE_URIS)

            mcp_prof = _extract_tool_json(
                await mcp_client.call_tool("get_country_profile", {"iso3": "PAK", "year": 2023})
            )
            assert _strip_volatile_ts(mcp_prof) == _strip_volatile_ts(rest_prof)

            mcp_inds = _extract_resource_json(
                await mcp_client.read_resource("popintel://catalog/indicators")
            )
            assert _strip_volatile_ts(mcp_inds) == _strip_volatile_ts(rest_inds)
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "Uvicorn thread did not exit cleanly."

    # Verify Windows DuckDB file lock released cleanly on shutdown
    with PopIntelStore(db_path, read_only=False) as rw_store:
        assert rw_store.query_df("SELECT iso3 FROM countries").shape[0] == 5


@pytest.mark.asyncio
async def test_stdio_mcp_subprocess_clean_jsonrpc_handshake(
    parity_env: tuple[Path, Path],
) -> None:
    """Verify real stdio subprocess `python -m popintel.cli mcp` (30s cap & lock release)."""
    db_path, _ = parity_env

    async def _run_stdio_roundtrip() -> None:
        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "popintel.cli", "mcp", "--db", str(db_path)],
            keep_alive=False,
        )
        try:
            async with Client(transport) as mcp_client:
                tools = await mcp_client.list_tools()
                resources = await mcp_client.list_resources()
                assert {t.name for t in tools} == set(EXPECTED_MCP_TOOL_NAMES)
                assert {str(r.uri) for r in resources} == set(EXPECTED_MCP_RESOURCE_URIS)

                prof = _extract_tool_json(
                    await mcp_client.call_tool("get_country_profile", {"iso3": "PAK", "year": 2023})
                )
                assert prof["data"]["iso3"] == "PAK"
                assert prof["data"]["year"] == 2023
                assert "provenance" in prof
        finally:
            await transport.close()

    await asyncio.wait_for(_run_stdio_roundtrip(), timeout=30.0)

    # Confirm subprocess closed its read-only DuckDB handle cleanly (Windows write lock check)
    deadline = time.monotonic() + 5.0
    while True:
        try:
            with PopIntelStore(db_path, read_only=False) as rw_store:
                assert rw_store.query_df("SELECT iso3 FROM countries").shape[0] == 5
            break
        except Exception:
            if time.monotonic() >= deadline:
                raise
            await asyncio.sleep(0.1)
