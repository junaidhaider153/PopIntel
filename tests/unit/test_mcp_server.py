"""Unit tests for PopIntel FastMCP 4.x server (T6.1 / API-02).

Uses FastMCP's in-memory ``Client(mcp)`` transport against synthetic DuckDB stores to verify:
1. Exact 7 tools and 2 resources per docs/API_DOCUMENTATION.md §3.
2. 1:1 parameter parity (including ``migration_multiplier`` on ``run_cohort_simulation``).
3. Typed ``PopIntelError`` envelopes returned without crashing MCP sessions.
4. Non-reentrant ``threading.Lock`` safety on ``search_methodology_docs``.
5. Standalone lifespan & ``run_stdio_mcp_server`` clean DuckDB close + ``show_banner=False``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from tests.fixtures.synthetic_panel import seed_synthetic_store
from typer.testing import CliRunner

from popintel.cli import app as cli_app
from popintel.db.store import PopIntelStore
from popintel.mcp.server import (
    EXPECTED_MCP_RESOURCE_URIS,
    EXPECTED_MCP_TOOL_NAMES,
    create_mcp_server,
    run_stdio_mcp_server,
)
from popintel.rag.embedder import HashingEmbedder
from popintel.rag.indexer import DocumentSpec, index_documents


def _extract_tool_json(result: Any) -> dict[str, Any]:
    """Extract JSON dict from FastMCP 4.x CallToolResult."""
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
    raise AssertionError(f"Could not extract JSON dict from MCP tool result: {result!r}")


def _extract_resource_json(contents: Any) -> dict[str, Any]:
    """Extract JSON dict from FastMCP 4.x read_resource() result."""
    for item in contents:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parsed: Any = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not extract JSON dict from MCP resource result: {contents!r}")


def _seed_store_with_rag_and_lineage(store: PopIntelStore, tmp_path: Path) -> None:
    seed_synthetic_store(store, years=(2021, 2022, 2023, 2024))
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
        ) VALUES ('wb_tfr', 'un_wpp_2024', 'republished', 'Shared upstream UN WPP')
        """
    )
    md_path = tmp_path / "momentum_note.md"
    md_path.write_text(
        "# Demographic Momentum\n"
        "Demographic momentum isolates population growth attributable to a youthful age "
        "structure when fertility drops immediately to replacement level.\n",
        encoding="utf-8",
    )
    index_documents(
        store,
        [
            DocumentSpec(
                doc_id="synth_momentum_doc",
                path=md_path,
                title="Synthetic Momentum Methodology",
                publisher="PopIntel",
            )
        ],
        embedder=HashingEmbedder(dim=384),
        clear_existing=True,
    )


@pytest.mark.asyncio
async def test_mcp_registers_exact_7_tools_and_2_resources(tmp_path: Path) -> None:
    lock = threading.Lock()
    with PopIntelStore(":memory:") as store:
        _seed_store_with_rag_and_lineage(store, tmp_path)
        mcp = create_mcp_server(
            store_provider=lambda: (store, lock),
            rag_embedder=HashingEmbedder(dim=384),
        )
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tool_names = tuple(t.name for t in tools)
            assert len(tool_names) == 7
            assert set(tool_names) == set(EXPECTED_MCP_TOOL_NAMES)

            # Verify migration_multiplier parameter parity on run_cohort_simulation
            sim_tool = next(t for t in tools if t.name == "run_cohort_simulation")
            sim_props = (sim_tool.input_schema or {}).get("properties") or {}
            assert "migration_multiplier" in sim_props
            assert "annual_migration_shock" in sim_props
            assert "life_expectancy_delta_years" in sim_props

            resources = await client.list_resources()
            res_uris = tuple(str(r.uri) for r in resources)
            assert len(res_uris) == 2
            assert set(res_uris) == set(EXPECTED_MCP_RESOURCE_URIS)


@pytest.mark.asyncio
async def test_mcp_tools_resources_typed_errors_and_rag_lock_safety(tmp_path: Path) -> None:
    lock = threading.Lock()
    with PopIntelStore(":memory:") as store:
        _seed_store_with_rag_and_lineage(store, tmp_path)
        mcp = create_mcp_server(
            store_provider=lambda: (store, lock),
            rag_embedder=HashingEmbedder(dim=384),
        )
        async with Client(mcp) as client:
            # 1. Tools happy path
            prof = _extract_tool_json(
                await client.call_tool("get_country_profile", {"iso3": "PAK", "year": 2023})
            )
            assert prof["data"]["iso3"] == "PAK"
            assert prof["data"]["year"] == 2023
            assert "provenance" in prof

            cmp_res = _extract_tool_json(
                await client.call_tool(
                    "compare_countries",
                    {"iso3_codes": ["PAK", "JPN"], "start_year": 2022, "end_year": 2023},
                )
            )
            assert [e["iso3"] for e in cmp_res["data"]["entries"]] == ["PAK", "JPN"]
            assert len(cmp_res["data"]["pairwise_deltas"]) == 1

            mom = _extract_tool_json(
                await client.call_tool(
                    "decompose_demographic_momentum",
                    {"iso3": "PAK", "origin_year": 2023, "horizon_years": 10},
                )
            )
            assert mom["data"]["momentum_decomposition"] is not None

            sim = _extract_tool_json(
                await client.call_tool(
                    "run_cohort_simulation",
                    {
                        "iso3": "PAK",
                        "origin_year": 2023,
                        "horizon_years": 10,
                        "tfr_target": 2.5,
                        "migration_multiplier": 1.1,
                    },
                )
            )
            assert sim["data"]["target_year"] == 2033

            # Non-reentrant lock must never deadlock on search_methodology_docs
            rag = _extract_tool_json(
                await client.call_tool(
                    "search_methodology_docs",
                    {"query": "demographic momentum replacement level", "top_k": 3},
                )
            )
            assert not lock.locked()
            assert rag["data"]["total_passages"] == 1
            assert rag["data"]["protocol_boundaries"]["historical_cutoff_year"] == 2023
            assert rag["data"]["protocol_boundaries"]["projection_start_year"] == 2024

            # 2. Resources: 1:1 with services/catalog.py list_countries & list_indicators
            countries_res = _extract_resource_json(
                await client.read_resource("popintel://catalog/countries")
            )
            assert countries_res["data"]["total"] == 3
            assert {c["iso3"] for c in countries_res["data"]["countries"]} == {"PAK", "JPN", "NAM"}

            indicators_res = _extract_resource_json(
                await client.read_resource("popintel://catalog/indicators")
            )
            assert indicators_res["data"]["total"] >= 8
            wb_ind = next(
                i for i in indicators_res["data"]["indicators"] if i["indicator_id"] == "wb_tfr"
            )
            assert len(wb_ind["lineage_warnings"]) == 1

            # 3. Typed PopIntelError dicts returned cleanly without crashing session
            err_unknown = _extract_tool_json(
                await client.call_tool("get_country_profile", {"iso3": "ZZZ", "year": 2023})
            )
            assert err_unknown["error"]["code"] == "unknown_country_code"

            err_bounds = _extract_tool_json(
                await client.call_tool(
                    "run_cohort_simulation",
                    {"iso3": "PAK", "origin_year": 2023, "horizon_years": 99},
                )
            )
            assert err_bounds["error"]["code"] == "input_out_of_bounds"

            err_proj_pred = _extract_tool_json(
                await client.call_tool("predict_5y_growth", {"iso3": "PAK", "origin_year": 2025})
            )
            assert err_proj_pred["error"]["code"] == "projected_data_forbidden"

            err_proj_twins = _extract_tool_json(
                await client.call_tool(
                    "find_demographic_twins", {"iso3": "PAK", "reference_year": 2025}
                )
            )
            assert err_proj_twins["error"]["code"] == "projected_data_forbidden"


@pytest.mark.asyncio
async def test_standalone_mcp_lifespan_and_stdio_banner_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "mcp_standalone.duckdb"
    with PopIntelStore(db_path) as seed_store:
        seed_synthetic_store(seed_store, years=(2022, 2023))

    # 1. Standalone lifespan opens read-only store and releases Windows file lock cleanly on exit
    mcp = create_mcp_server(db_path=db_path)
    async with Client(mcp) as client:
        prof = _extract_tool_json(
            await client.call_tool("get_country_profile", {"iso3": "PAK", "year": 2023})
        )
        assert prof["data"]["iso3"] == "PAK"

    with PopIntelStore(db_path) as rw_check:
        assert rw_check.query_df("SELECT iso3 FROM countries").shape[0] == 3

    # 2. run_stdio_mcp_server suppresses banner (show_banner=False), keeps stdout clean, closes DB
    captured_calls: list[dict[str, Any]] = []

    def _fake_run(
        self: FastMCP,
        transport: Any = None,
        show_banner: bool | None = None,
        **kwargs: Any,
    ) -> None:
        del self
        captured_calls.append({"transport": transport, "show_banner": show_banner, **kwargs})

    monkeypatch.setattr(FastMCP, "run", _fake_run)
    run_stdio_mcp_server(db_path=db_path)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured_calls == [{"transport": "stdio", "show_banner": False}]

    # Verify DB lock released after stdio exit
    with PopIntelStore(db_path) as rw_check2:
        assert rw_check2.query_df("SELECT iso3 FROM countries").shape[0] == 3

    # 3. CLI `popintel mcp --help` works cleanly
    runner = CliRunner()
    res = runner.invoke(cli_app, ["mcp", "--help"])
    assert res.exit_code == 0
    assert "--db" in res.stdout
