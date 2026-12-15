"""Shared Q&A service wrapping PopIntelOrchestrator with provenance envelopes (T5.4 / AGENT-02).

Heavy LLM/RAG runtime modules (``pydantic_ai``, provider SDKs, ``fastembed``) are imported lazily
inside ``answer_question_async()`` so ``popintel.api.app`` and ``popintel serve`` / ``demo`` start
in ~1-2 seconds without paying cold SDK import overhead until ``POST /v1/ask`` is called.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from popintel.config import AgentConfig, RuntimeSettings
from popintel.db.store import PopIntelStore
from popintel.exceptions import InputOutOfBoundsError, NotReadyError
from popintel.models import AskRequest, AskResponseData, Envelope
from popintel.services.catalog import build_provenance

if TYPE_CHECKING:
    from popintel.agent.provider import OutputModeName, ProviderName
    from popintel.agent.tools import RagSearchFn


async def answer_question_async(
    store: PopIntelStore,
    request: AskRequest,
    *,
    reports_dir: Path | None = None,
    rag_search_fn: RagSearchFn | None = None,
    store_lock: threading.Lock | None = None,
    agent_cfg: AgentConfig | None = None,
    runtime_settings: RuntimeSettings | None = None,
    provider: ProviderName | None = None,
    model_name: str | None = None,
    output_mode: OutputModeName | None = None,
    model_override: Any | None = None,
) -> Envelope[AskResponseData]:
    """Answer a natural-language demographic question with deterministic claim auditing."""
    cleaned_question = request.question.strip()
    if len(cleaned_question) < 3:
        raise InputOutOfBoundsError(
            "question must contain at least 3 non-whitespace characters.",
            details={"min_length": 3},
        )

    from popintel.agent.orchestrator import PopIntelOrchestrator
    from popintel.agent.provider import ProviderConfigError
    from popintel.rag.retriever import build_rag_search_fn

    eff_rag_fn = (
        rag_search_fn
        if rag_search_fn is not None
        else build_rag_search_fn(
            store,
            store_lock=store_lock,
            agent_cfg=agent_cfg,
        )
    )

    orchestrator = PopIntelOrchestrator(
        store,
        reports_dir=reports_dir,
        rag_search_fn=eff_rag_fn,
        store_lock=store_lock,
        agent_cfg=agent_cfg,
        runtime_settings=runtime_settings,
        provider=provider,
        model_name=model_name,
        output_mode=output_mode,
        model_override=model_override,
    )

    try:
        orch_res = await orchestrator.ask_async(
            cleaned_question,
            include_tool_trace=request.include_tool_trace,
            history=request.history,
        )
    except ProviderConfigError as exc:
        raise NotReadyError(exc.message, details=dict(exc.details)) from exc

    ans = orch_res.answer
    data = AskResponseData(
        direct_answer=ans.direct_answer,
        key_figures=ans.key_figures,
        methodology_citations=ans.methodology_citations,
        assumptions=ans.assumptions,
        limitations=ans.limitations,
        audit_status=ans.audit_status,
        audit_notes=ans.audit_notes,
        tool_trace_ids=ans.tool_trace_ids,
        repair_attempted=orch_res.repair_attempted,
        provider_used=orch_res.provider_used,
        model_used=orch_res.model_used,
        output_mode_used=orch_res.output_mode_used,
        tool_traces=orch_res.tool_traces,
    )

    eff_year_range = orch_res.year_range or (2023, 2023)
    if store_lock is not None:
        with store_lock:
            provenance = build_provenance(
                store,
                source_ids=orch_res.source_ids or ("un_wpp_2024",),
                year_range=eff_year_range,
                observation_types=orch_res.observation_types or ("derived",),
            )
    else:
        provenance = build_provenance(
            store,
            source_ids=orch_res.source_ids or ("un_wpp_2024",),
            year_range=eff_year_range,
            observation_types=orch_res.observation_types or ("derived",),
        )
    return Envelope[AskResponseData](data=data, provenance=provenance)


def answer_question(
    store: PopIntelStore,
    request: AskRequest,
    *,
    reports_dir: Path | None = None,
    rag_search_fn: RagSearchFn | None = None,
    store_lock: threading.Lock | None = None,
    agent_cfg: AgentConfig | None = None,
    runtime_settings: RuntimeSettings | None = None,
    provider: ProviderName | None = None,
    model_name: str | None = None,
    output_mode: OutputModeName | None = None,
    model_override: Any | None = None,
) -> Envelope[AskResponseData]:
    """Synchronous convenience wrapper around answer_question_async()."""
    return asyncio.run(
        answer_question_async(
            store,
            request,
            reports_dir=reports_dir,
            rag_search_fn=rag_search_fn,
            store_lock=store_lock,
            agent_cfg=agent_cfg,
            runtime_settings=runtime_settings,
            provider=provider,
            model_name=model_name,
            output_mode=output_mode,
            model_override=model_override,
        )
    )
