"""Offline unit tests for PopIntelOrchestrator (T5.4 / AGENT-02).

Uses PydanticAI ``FunctionModel`` against an in-memory synthetic DuckDB store — zero live API calls.
Verifies:
1. First-pass ``verified`` + per-tool-call DuckDB lock (lock NEVER held during LLM waits).
2. Single targeted repair reusing the exact same ``ToolEvidenceLedger`` -> ``repaired_verified``.
3. Double violation -> fail-closed ``abstained`` with sanitized prose & causal metadata.
4. Honest abstention on unknown country code (``ZZZ``) with typed error trace.
5. Transient HTTP 503 retry recovery vs non-retry on HTTP 400 client error.
"""

from __future__ import annotations

import threading
from typing import Any

from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.agent.orchestrator import PopIntelOrchestrator, is_transient_transport_error
from popintel.db.store import PopIntelStore


def _extract_last_tool_return(messages: list[ModelMessage]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for msg in messages:
        for part in msg.parts:
            if getattr(part, "part_kind", "") == "tool-return" and isinstance(part.content, dict):
                found = part.content
    return found


def _make_verified_pak_payload(
    tool_payload: dict[str, Any], *, prose: str, limitations: list[str] | None = None
) -> dict[str, Any]:
    trace_id = str(tool_payload["tool_trace_id"])
    pop_val = float(tool_payload["data"]["total_population"])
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
        "assumptions": ["UN WPP 2024 historical estimate."],
        "limitations": limitations if limitations is not None else [],
        "audit_status": "verified",
        "audit_notes": [],
        "tool_trace_ids": [trace_id],
    }


def test_orchestrator_first_pass_verified_and_per_tool_lock() -> None:
    """DuckDB lock must NEVER be held while the LLM call executes."""
    lock = threading.Lock()
    lock_was_held_during_llm = False

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal lock_was_held_during_llm
        if lock.locked():
            lock_was_held_during_llm = True

        tool_ret = _extract_last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "PAK", "year": 2023}
                    )
                ]
            )
        pop_val = float(tool_ret["data"]["total_population"])
        payload = _make_verified_pak_payload(
            tool_ret,
            prose=f"Pakistan's estimated 2023 population was {pop_val:,.0f}.",
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        orch = PopIntelOrchestrator(
            store,
            store_lock=lock,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_model_fn),
            backoff_base_seconds=0.01,
        )
        res = orch.ask("What was Pakistan's population in 2023?", include_tool_trace=True)

    assert not lock_was_held_during_llm
    assert not lock.locked()
    assert res.answer.audit_status == "verified"
    assert res.repair_attempted is False
    assert len(res.answer.key_figures) == 1
    assert len(res.tool_traces) == 1
    assert res.tool_traces[0].tool_trace_id == "t01_get_country_profile"
    assert res.tool_traces[0].status == "ok"


def test_orchestrator_single_repair_pass_reuses_same_ledger() -> None:
    """First-pass violation triggers 1 targeted repair reusing the exact same ledger."""
    draft_calls = 0

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal draft_calls
        tool_ret = _extract_last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "PAK", "year": 2023}
                    )
                ]
            )
        draft_calls += 1
        pop_val = float(tool_ret["data"]["total_population"])
        if draft_calls == 1:
            # Deliberate hallucinated prose number -> fails Stage B
            payload = _make_verified_pak_payload(
                tool_ret,
                prose="Pakistan's estimated 2023 population was 999,999,999.",
            )
        else:
            # Repair turn fixes prose using exact ledger value without re-calling tools
            payload = _make_verified_pak_payload(
                tool_ret,
                prose=f"Pakistan's estimated 2023 population was {pop_val:,.0f}.",
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        orch = PopIntelOrchestrator(
            store,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_model_fn),
            backoff_base_seconds=0.01,
        )
        res = orch.ask("What was Pakistan's population in 2023?", include_tool_trace=True)

    assert draft_calls == 2
    assert res.repair_attempted is True
    assert res.answer.audit_status == "repaired_verified"
    assert len(res.tool_traces) == 1
    assert res.answer.tool_trace_ids == ("t01_get_country_profile",)


def test_orchestrator_double_violation_fails_closed_to_abstained() -> None:
    """Two consecutive audit failures strip unverified prose & causal text, keeping valid figs."""

    def _always_bad_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_ret = _extract_last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "PAK", "year": 2023}
                    )
                ]
            )
        payload = _make_verified_pak_payload(
            tool_ret,
            prose="Pakistan had 888M people in 2023, which proves that policy failed.",
            limitations=[
                "Single data vintage.",
                "Fertility is the sole cause of macroeconomic shifts.",
            ],
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        orch = PopIntelOrchestrator(
            store,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_always_bad_fn),
            backoff_base_seconds=0.01,
        )
        res = orch.ask("What was Pakistan's population in 2023?", include_tool_trace=True)

    assert res.repair_attempted is True
    assert res.answer.audit_status == "abstained"
    assert "888M" not in res.answer.direct_answer
    assert "proves that" not in res.answer.direct_answer.lower()
    # Stage-A-verified figure survives, causal limitation was sanitized
    assert len(res.answer.key_figures) == 1
    assert res.answer.limitations == ("Single data vintage.",)
    assert len(res.answer.audit_notes) >= 2


def test_orchestrator_honest_abstention_on_unknown_country_zzz() -> None:
    """Unknown country code triggers typed error trace and clean honest abstention."""

    def _abstain_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_ret = _extract_last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "ZZZ", "year": 2023}
                    )
                ]
            )
        trace_id = str(tool_ret["tool_trace_id"])
        payload = {
            "direct_answer": (
                "No demographic data is available for country code ZZZ in the PopIntel database."
            ),
            "key_figures": [],
            "methodology_citations": [],
            "assumptions": [],
            "limitations": ["Country code ZZZ does not exist in the sovereign catalog."],
            "audit_status": "abstained",
            "audit_notes": ["Tool returned unknown_country_code."],
            "tool_trace_ids": [trace_id],
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        orch = PopIntelOrchestrator(
            store,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_abstain_fn),
            backoff_base_seconds=0.01,
        )
        res = orch.ask("What was the 2023 population of ZZZ?", include_tool_trace=True)

    assert res.answer.audit_status == "abstained"
    assert res.repair_attempted is False
    assert res.answer.key_figures == ()
    assert len(res.tool_traces) == 1
    assert res.tool_traces[0].status == "error"
    assert res.tool_traces[0].error_code == "unknown_country_code"


def test_orchestrator_retries_transient_503_and_does_not_retry_400() -> None:
    """Transient 503 recovers via retry; 4xx client error fails closed without retry."""
    assert is_transient_transport_error(
        ModelHTTPError(status_code=503, model_name="gemini-3.5-flash-lite", body="high demand")
    )
    assert is_transient_transport_error(
        ModelHTTPError(status_code=429, model_name="gemini-3.5-flash-lite", body="quota")
    )
    assert not is_transient_transport_error(
        ModelHTTPError(status_code=400, model_name="gemini-3.5-flash-lite", body="bad request")
    )

    # 1. Transient 503 on first call, then succeeds
    calls_503 = 0

    def _flaky_503_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls_503
        calls_503 += 1
        if calls_503 == 1:
            raise ModelHTTPError(
                status_code=503,
                model_name="gemini-3.5-flash-lite",
                body="This model is currently experiencing high demand.",
            )
        tool_ret = _extract_last_tool_return(messages)
        if not tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile", args={"iso3": "PAK", "year": 2023}
                    )
                ]
            )
        pop_val = float(tool_ret["data"]["total_population"])
        payload = _make_verified_pak_payload(
            tool_ret,
            prose=f"Pakistan's estimated 2023 population was {pop_val:,.0f}.",
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
        )

    # 2. Permanent 400 error -> must NOT retry
    calls_400 = 0

    def _fail_400_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls_400
        calls_400 += 1
        raise ModelHTTPError(
            status_code=400,
            model_name="gemini-3.5-flash-lite",
            body="Invalid request.",
        )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)

        orch_503 = PopIntelOrchestrator(
            store,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_flaky_503_fn),
            backoff_base_seconds=0.01,
        )
        res_ok = orch_503.ask("What was Pakistan's population in 2023?")
        assert res_ok.answer.audit_status == "verified"
        assert calls_503 == 3

        orch_400 = PopIntelOrchestrator(
            store,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            output_mode="tool",
            model_override=FunctionModel(_fail_400_fn),
            backoff_base_seconds=0.01,
        )
        res_err = orch_400.ask("What was Pakistan's population in 2023?")
        assert res_err.answer.audit_status == "abstained"
        assert calls_400 == 1
