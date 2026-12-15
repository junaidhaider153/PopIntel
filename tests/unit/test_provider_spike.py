"""Offline unit tests for PydanticAI 2.x provider routing and the T5.3 provider spike harness.

Uses PydanticAI's deterministic ``TestModel`` and ``FunctionModel`` — zero live API calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from pydantic_ai import NativeOutput, PromptedOutput, ToolOutput
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.agent.provider import (
    DEFAULT_GEMINI_MODEL,
    ProviderConfigError,
    build_llm_model,
    build_model_settings,
    create_popintel_agent,
    resolve_output_type,
)
from popintel.agent.spike import (
    SPIKE_PROMPTS,
    SpikePromptSpec,
    classify_spike_exception,
    run_provider_spike,
)
from popintel.config import RuntimeSettings
from popintel.db.store import PopIntelStore


def test_build_llm_model_routes_all_providers_and_rejects_missing_keys() -> None:
    """Verify provider factory maps all 4 providers cleanly and never leaks secrets in errors."""
    secret_val = "sk-test-super-secret-do-not-leak"
    settings = RuntimeSettings(
        gemini_api_key=SecretStr(secret_val),
        openai_api_key=SecretStr(secret_val),
        anthropic_api_key=SecretStr(secret_val),
        ollama_base_url="http://127.0.0.1:11434/v1",
    )

    gem = build_llm_model("gemini", DEFAULT_GEMINI_MODEL, settings)
    assert isinstance(gem, GoogleModel)
    assert gem.model_name == DEFAULT_GEMINI_MODEL

    oll = build_llm_model("ollama", "qwen2.5:7b-instruct", settings)
    assert isinstance(oll, OpenAIChatModel)

    oai = build_llm_model("openai", "gpt-4.1-mini", settings)
    assert isinstance(oai, OpenAIChatModel)

    ant = build_llm_model("anthropic", "claude-3-5-sonnet-latest", settings)
    assert isinstance(ant, AnthropicModel)

    # Missing keys raise ProviderConfigError without echoing any secret
    empty_settings = RuntimeSettings()
    for prov in ("gemini", "openai", "anthropic"):
        with pytest.raises(ProviderConfigError) as exc_info:
            build_llm_model(prov, "dummy-model", empty_settings)
        assert secret_val not in str(exc_info.value)

    ms_gem = build_model_settings("gemini")
    ms_oll = build_model_settings("ollama")
    assert ms_gem.get("timeout") == 45.0
    assert ms_oll.get("timeout") == 240.0


def test_resolve_output_type_modes_and_test_model_smoke() -> None:
    """Verify ToolOutput / PromptedOutput / NativeOutput resolution and TestModel wiring."""
    assert isinstance(resolve_output_type("tool"), ToolOutput)
    assert isinstance(resolve_output_type("prompted"), PromptedOutput)
    assert isinstance(resolve_output_type("native"), NativeOutput)

    # Ensure Agent constructs cleanly with TestModel and output_type (never result_type)
    agent = create_popintel_agent(TestModel(), output_mode="tool")
    assert agent is not None


def test_classify_spike_exception_separates_429_transport_from_schema() -> None:
    """Verify 429 rate limits and transport errors are distinct from schema validation errors."""
    err_429 = ModelHTTPError(status_code=429, model_name="gemini-3.8-flash", body="quota exceeded")
    err_503 = ModelHTTPError(status_code=503, model_name="gemini-3.8-flash", body="unavailable")
    err_schema = UnexpectedModelBehavior("Exceeded maximum retries for output validation")

    assert classify_spike_exception(err_429) == "rate_limit_429"
    assert classify_spike_exception(err_503) == "transport_or_api"
    assert classify_spike_exception(err_schema) == "schema_validation"
    assert classify_spike_exception(TimeoutError("request timed out")) == "timeout"
    assert classify_spike_exception(RuntimeError("RESOURCE_EXHAUSTED 429")) == "rate_limit_429"


def test_run_provider_spike_offline_with_function_model(tmp_path: Path) -> None:
    """End-to-end offline spike across tool + prompted modes using FunctionModel on synthetic DB."""
    assert len(SPIKE_PROMPTS) == 10

    def _deterministic_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Turn 1: invoke query_country_profile("PAK", 2023)
        has_tool_return = any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages
            for part in msg.parts
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_country_profile",
                        args={"iso3": "PAK", "year": 2023},
                    )
                ]
            )

        # Turn 2: extract exact value & trace_id from tool return and emit GroundedAnswer
        tool_payload: dict[str, Any] = {}
        for msg in messages:
            for part in msg.parts:
                if getattr(part, "part_kind", "") == "tool-return" and isinstance(
                    part.content, dict
                ):
                    tool_payload = part.content
        trace_id = str(tool_payload["tool_trace_id"])
        pop_val = float(tool_payload["data"]["total_population"])

        answer_payload = {
            "direct_answer": f"Pakistan's estimated 2023 population was {pop_val:,.0f}.",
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
            "assumptions": ["Synthetic test fixture."],
            "limitations": [],
            "audit_status": "verified",
            "audit_notes": [],
            "tool_trace_ids": [trace_id],
        }

        if info.output_tools:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args=answer_payload,
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=json.dumps(answer_payload))])

    out_json = tmp_path / "provider_spike.json"
    mini_prompts = (
        SpikePromptSpec(
            prompt_id="p01_profile_pak_2023",
            category="country_profile",
            question="What was Pakistan's population in 2023?",
        ),
        SpikePromptSpec(
            prompt_id="p02_profile_pak_repeat",
            category="country_profile",
            question="Report Pakistan's estimated 2023 population.",
        ),
    )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)

        report = run_provider_spike(
            store,
            provider="gemini",
            model_name=DEFAULT_GEMINI_MODEL,
            output_modes=("tool", "prompted"),
            prompts=mini_prompts,
            delay_seconds=0.0,
            output_path=out_json,
            model_override=FunctionModel(_deterministic_model_fn),
        )

    assert report.passes_spike_gate is True
    assert report.winning_output_mode == "tool"
    assert len(report.modes) == 2
    for mode_sum in report.modes:
        assert mode_sum.total_prompts == 2
        assert mode_sum.transport_error_count == 0
        assert mode_sum.schema_valid_rate == 1.0
        assert mode_sum.first_pass_audit_rate == 1.0
        assert mode_sum.meets_min_schema_valid_rate is True

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["passes_spike_gate"] is True
    assert loaded["winning_output_mode"] == "tool"
