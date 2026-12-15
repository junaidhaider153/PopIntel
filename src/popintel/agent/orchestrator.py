"""Evidence-bound PydanticAI 2.x orchestrator with 1-retry Claim Auditor repair (T5.4 / AGENT-02).

Execution lifecycle for every question:
1. Build one ``PopIntelAgentToolset`` (with optional per-tool ``store_lock`` so DuckDB reads are
   serialized without ever holding the lock across async LLM network I/O).
2. Run PydanticAI ``Agent(..., output_type=...)`` with at most 2 short jittered retries strictly on
   transient HTTP 429 / 503 errors (never retrying 4xx request errors or schema failures).
3. Run deterministic ``audit_grounded_answer()`` unconditionally on the draft output.
4. On any violation, run at most ``max_repair_retries`` (1) targeted repair pass reusing the
   EXACT SAME ``ToolEvidenceLedger`` and message history.
5. On a second failure (or unrecoverable LLM error), fail closed via ``build_abstained_answer()``,
   returning only Stage-A-verified figures and sanitized metadata.
"""

from __future__ import annotations

import asyncio
import random
import threading
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from popintel.agent.auditor import (
    AuditReport,
    AuditViolation,
    audit_grounded_answer,
    build_abstained_answer,
)
from popintel.agent.provider import (
    DEFAULT_GEMINI_MODEL,
    OutputModeName,
    ProviderConfigError,
    ProviderName,
    build_llm_model,
    create_popintel_agent,
)
from popintel.agent.schemas import GroundedAnswer, ToolEvidenceLedger, ToolTraceSummary
from popintel.agent.tools import PopIntelAgentToolset, RagSearchFn
from popintel.config import AgentConfig, RuntimeSettings, load_agent_config, load_runtime_settings
from popintel.db.store import PopIntelStore
from popintel.models import ChatTurn

_MAX_TRANSIENT_TRANSPORT_RETRIES = 2
_TRANSIENT_BACKOFF_BASE_SECONDS = 1.5
_MAX_HISTORY_TURNS = 10
_MAX_HISTORY_TURN_CHARS = 1200


def _build_prompt_with_history(
    question: str,
    history: Sequence[ChatTurn],
) -> str:
    """Prepend capped prior chat turns as context-only framing (never numeric evidence)."""
    if not history:
        return question
    recent = history[-_MAX_HISTORY_TURNS:]
    lines = [
        "<conversation_context>",
        "Prior turns are provided ONLY to resolve follow-up intent (such as which country or "
        "scenario the user means). NEVER copy statistics or years from prior turns without "
        "calling fresh deterministic tools in THIS turn.",
    ]
    for turn in recent:
        role_label = "User" if turn.role == "user" else "Assistant"
        snippet = turn.content.strip()[:_MAX_HISTORY_TURN_CHARS]
        if snippet:
            lines.append(f"{role_label}: {snippet}")
    lines.append("</conversation_context>")
    lines.append("")
    lines.append(f"Current user question: {question}")
    return "\n".join(lines)


class _FrozenOrchestratorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrchestratorResult(_FrozenOrchestratorModel):
    """Typed return payload from PopIntelOrchestrator.ask()."""

    answer: GroundedAnswer
    provider_used: str
    model_used: str
    output_mode_used: OutputModeName
    repair_attempted: bool
    tool_traces: tuple[ToolTraceSummary, ...] = ()
    source_ids: tuple[str, ...] = ()
    year_range: tuple[int, int] | None = None
    observation_types: tuple[str, ...] = ()


def is_transient_transport_error(exc: BaseException) -> bool:
    """Return True strictly for transient HTTP 429 / 503 errors (never 4xx or schema errors)."""
    if isinstance(exc, UnexpectedModelBehavior):
        return False
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in (429, 503)
    if type(exc).__name__.lower() == "modelunavailableerror":
        return True
    msg_lower = str(exc).lower()
    return any(
        marker in msg_lower
        for marker in (
            "status_code: 429",
            "status_code: 503",
            "resource_exhausted",
            "modelunavailableerror",
            "high demand",
        )
    )


def _resolve_provider_and_model(
    *,
    provider: ProviderName | None,
    model_name: str | None,
    output_mode: OutputModeName | None,
    settings: RuntimeSettings,
    agent_cfg: AgentConfig,
) -> tuple[ProviderName, str, OutputModeName]:
    eff_provider: ProviderName = provider or settings.popintel_llm_provider
    if model_name is not None:
        eff_model = model_name
    elif eff_provider == "gemini" and settings.popintel_llm_model == "qwen2.5:7b-instruct":
        eff_model = DEFAULT_GEMINI_MODEL
    else:
        eff_model = settings.popintel_llm_model
    eff_mode: OutputModeName = (
        output_mode or settings.popintel_llm_output_mode or agent_cfg.orchestrator.output_mode
    )
    return eff_provider, eff_model, eff_mode


def _build_repair_prompt(
    question: str,
    report: AuditReport,
    ledger: ToolEvidenceLedger,
) -> str:
    """Construct a targeted single-pass repair prompt quoting exact violations & trace IDs."""
    violation_lines = "\n".join(f"- [{v.code}] {v.message}" for v in report.violations)
    trace_lines = ", ".join(ledger.trace_ids) if ledger.trace_ids else "(none)"
    return (
        "Your previous draft failed PopIntel's deterministic Numeric Claim Auditor. "
        "Fix EVERY violation listed below and return a corrected GroundedAnswer using ONLY the "
        "tool outputs already returned in this conversation (do NOT invent numbers or re-fetch "
        "unless a needed tool was never called).\n\n"
        f"Original user question: {question}\n"
        f"Available tool_trace_ids in this turn's ledger: {trace_lines}\n\n"
        f"Exact audit violations to fix:\n{violation_lines}\n\n"
        "Checklist for your repaired GroundedAnswer:\n"
        "1. Do NOT re-call tools whose data is already in the ledger above—directly output the "
        "repaired final_grounded_answer.\n"
        "2. For every 'does not match any verified key_figure' violation: either ADD that exact "
        "number's VerifiedFigure to key_figures (with exact tool_trace_id + json_path from the "
        "ledger) OR fix its rounding / remove it from direct_answer. Keep prose numbers cleanly "
        "rounded to 1-2 decimals (e.g. 1.43 billion, 72.0 years, 25.3%, 1.98)—never raw 6+ decimal "
        "floats in prose.\n"
        "3. Every VerifiedFigure.evidence_ref must use an exact tool_trace_id from above and a "
        "valid dotted json_path starting with 'data.' or 'provenance.' with the exact float.\n"
        "4. Every year >= 2024 must be labeled projected/simulated in both key_figures and prose.\n"
        "5. Never use 'proves that', 'directly caused', or 'is the sole cause of'.\n"
        "6. Include every cited tool_trace_id in tool_trace_ids."
    )


def _extract_ledger_provenance(
    ledger: ToolEvidenceLedger,
) -> tuple[tuple[str, ...], tuple[int, int] | None, tuple[str, ...]]:
    sources: list[str] = []
    obs_types: list[str] = []
    all_years: list[int] = []

    for rec in ledger.records:
        if rec.status != "ok":
            continue
        prov = rec.payload.get("provenance")
        if not isinstance(prov, dict):
            continue
        for sid in prov.get("source_ids") or ():
            if isinstance(sid, str) and sid and sid not in sources:
                sources.append(sid)
        for ot in prov.get("observation_types") or ():
            if isinstance(ot, str) and ot and ot not in obs_types:
                obs_types.append(ot)
        yr_rng = prov.get("year_range")
        if isinstance(yr_rng, (list, tuple)):
            for yr in yr_rng:
                if isinstance(yr, int) and not isinstance(yr, bool):
                    all_years.append(yr)

    year_range: tuple[int, int] | None = (min(all_years), max(all_years)) if all_years else None
    return tuple(sources), year_range, tuple(obs_types)


def _summarize_traces(ledger: ToolEvidenceLedger) -> tuple[ToolTraceSummary, ...]:
    return tuple(
        ToolTraceSummary(
            tool_trace_id=rec.tool_trace_id,
            tool_name=rec.tool_name,
            status=rec.status,
            arguments=dict(rec.arguments),
            error_code=rec.error_code,
        )
        for rec in ledger.records
    )


async def _run_with_transient_retry(
    agent: Agent[PopIntelAgentToolset, GroundedAnswer],
    prompt: str,
    *,
    deps: PopIntelAgentToolset,
    usage_limits: UsageLimits,
    timeout_seconds: float,
    message_history: list[ModelMessage] | None = None,
    max_retries: int = _MAX_TRANSIENT_TRANSPORT_RETRIES,
    backoff_base_seconds: float = _TRANSIENT_BACKOFF_BASE_SECONDS,
) -> tuple[GroundedAnswer, list[ModelMessage]]:
    """Invoke PydanticAI agent with max 2 short jittered retries strictly on 429/503."""
    for attempt in range(max_retries + 1):
        try:
            result = await asyncio.wait_for(
                agent.run(
                    prompt,
                    deps=deps,
                    usage_limits=usage_limits,
                    message_history=message_history,
                ),
                timeout=timeout_seconds,
            )
            return result.output, list(result.all_messages())
        except Exception as exc:  # noqa: BLE001
            if is_transient_transport_error(exc) and attempt < max_retries:
                delay = backoff_base_seconds * (2**attempt) + random.uniform(0.2, 1.0)
                await asyncio.sleep(delay)
                continue
            raise
    raise RuntimeError("Unreachable retry exhaustion.")


class PopIntelOrchestrator:
    """Provider-agnostic PydanticAI 2.x orchestrator bound to the Numeric Claim Auditor."""

    def __init__(
        self,
        store: PopIntelStore,
        *,
        reports_dir: Path | None = None,
        rag_search_fn: RagSearchFn | None = None,
        store_lock: threading.Lock | None = None,
        agent_cfg: AgentConfig | None = None,
        runtime_settings: RuntimeSettings | None = None,
        provider: ProviderName | None = None,
        model_name: str | None = None,
        output_mode: OutputModeName | None = None,
        model_override: Model | None = None,
        backoff_base_seconds: float = _TRANSIENT_BACKOFF_BASE_SECONDS,
    ) -> None:
        self.store = store
        self.reports_dir = reports_dir
        self._rag_search_fn = rag_search_fn
        self._store_lock = store_lock if store_lock is not None else threading.Lock()
        self._agent_cfg = agent_cfg or load_agent_config()
        if runtime_settings is not None:
            self._settings = runtime_settings
        else:
            env_path = Path(".env")
            self._settings = load_runtime_settings(env_file=env_path if env_path.exists() else None)
        self._provider, self._model_name, self._output_mode = _resolve_provider_and_model(
            provider=provider,
            model_name=model_name,
            output_mode=output_mode,
            settings=self._settings,
            agent_cfg=self._agent_cfg,
        )
        self._model_override = model_override
        self._backoff_base_seconds = backoff_base_seconds

    async def ask_async(
        self,
        question: str,
        *,
        include_tool_trace: bool = False,
        history: Sequence[ChatTurn] = (),
    ) -> OrchestratorResult:
        """Answer a demographic question through deterministic tools + Claim Auditor + repair."""
        cleaned_q = question.strip()
        turn_prompt = _build_prompt_with_history(cleaned_q, history)
        # Resolve LLM model upfront so ProviderConfigError propagates cleanly (HTTP 503 not_ready).
        model: Model = (
            self._model_override
            if self._model_override is not None
            else build_llm_model(
                self._provider,
                self._model_name,
                self._settings,
                agent_cfg=self._agent_cfg,
            )
        )
        model_label = (
            getattr(model, "model_name", self._model_name)
            if self._model_override is not None
            else self._model_name
        )

        # One shared ledger + per-tool DuckDB lock for the entire turn (initial + optional repair).
        toolset = PopIntelAgentToolset(
            self.store,
            reports_dir=self.reports_dir,
            rag_search_fn=self._rag_search_fn,
            store_lock=self._store_lock,
        )
        agent = create_popintel_agent(model, output_mode=self._output_mode, retries=2)
        timeout_s = float(self._agent_cfg.orchestrator.timeout_seconds.get(self._provider, 45))
        max_tools = self._agent_cfg.orchestrator.max_tool_calls_per_turn
        # Reserve headroom for ToolOutput finalizer + schema validation retries.
        limits = UsageLimits(tool_calls_limit=max_tools + 3, request_limit=max_tools + 6)

        # ------------------------------------------------------------------
        # Turn 1: Initial grounded draft
        # ------------------------------------------------------------------
        try:
            draft, msg_history = await _run_with_transient_retry(
                agent,
                turn_prompt,
                deps=toolset,
                usage_limits=limits,
                timeout_seconds=timeout_s,
                backoff_base_seconds=self._backoff_base_seconds,
            )
        except ProviderConfigError:
            raise
        except Exception as exc:  # noqa: BLE001
            err_report = AuditReport(
                passed=False,
                violations=(
                    AuditViolation(
                        code="orchestrator_runtime_error",
                        stage="provenance",
                        message=f"LLM execution failed safely ({type(exc).__name__}).",
                    ),
                ),
                summary_notes=(f"LLM execution failed safely ({type(exc).__name__}).",),
            )
            abstained = build_abstained_answer(
                toolset.ledger,
                err_report,
                agent_cfg=self._agent_cfg,
            )
            return self._wrap_result(
                abstained,
                toolset.ledger,
                model_label=str(model_label),
                repair_attempted=False,
                include_tool_trace=include_tool_trace,
            )

        first_report = audit_grounded_answer(
            draft,
            toolset.ledger,
            cleaned_q,
            agent_cfg=self._agent_cfg,
        )
        if first_report.passed:
            # Preserve honest abstention when the model itself abstained cleanly (e.g., ZZZ).
            final_status = "abstained" if draft.audit_status == "abstained" else "verified"
            final_ans = draft.model_copy(
                update={
                    "audit_status": final_status,
                    "audit_notes": draft.audit_notes or first_report.summary_notes,
                    "tool_trace_ids": draft.tool_trace_ids or toolset.ledger.trace_ids,
                }
            )
            return self._wrap_result(
                final_ans,
                toolset.ledger,
                model_label=str(model_label),
                repair_attempted=False,
                include_tool_trace=include_tool_trace,
            )

        # ------------------------------------------------------------------
        # Turn 2 (optional): At most max_repair_retries (1) targeted repair
        # reusing the EXACT SAME ToolEvidenceLedger & message history.
        # ------------------------------------------------------------------
        max_repairs = self._agent_cfg.claim_auditor.max_repair_retries
        repair_attempted = False
        final_report = first_report
        last_draft = draft

        if max_repairs >= 1:
            repair_attempted = True
            repair_prompt = _build_repair_prompt(cleaned_q, first_report, toolset.ledger)
            repair_limits = UsageLimits(
                tool_calls_limit=max_tools + 3,
                request_limit=max_tools + 6,
            )
            try:
                repaired_draft, _ = await _run_with_transient_retry(
                    agent,
                    repair_prompt,
                    deps=toolset,
                    usage_limits=repair_limits,
                    timeout_seconds=timeout_s,
                    message_history=msg_history,
                    backoff_base_seconds=self._backoff_base_seconds,
                )
                repair_report = audit_grounded_answer(
                    repaired_draft,
                    toolset.ledger,
                    cleaned_q,
                    agent_cfg=self._agent_cfg,
                )
                if repair_report.passed:
                    repaired_status = (
                        "abstained"
                        if repaired_draft.audit_status == "abstained"
                        else "repaired_verified"
                    )
                    repair_notes = (
                        f"Repaired {len(first_report.violations)} initial claim-audit "
                        "violation(s) and verified against turn ledger.",
                    )
                    repaired_ans = repaired_draft.model_copy(
                        update={
                            "audit_status": repaired_status,
                            "audit_notes": repair_notes,
                            "tool_trace_ids": (
                                repaired_draft.tool_trace_ids or toolset.ledger.trace_ids
                            ),
                        }
                    )
                    return self._wrap_result(
                        repaired_ans,
                        toolset.ledger,
                        model_label=str(model_label),
                        repair_attempted=True,
                        include_tool_trace=include_tool_trace,
                    )
                final_report = repair_report
                last_draft = repaired_draft
            except Exception as exc:  # noqa: BLE001
                final_report = AuditReport(
                    passed=False,
                    violations=first_report.violations
                    + (
                        AuditViolation(
                            code="orchestrator_repair_error",
                            stage="provenance",
                            message=f"Repair attempt failed safely ({type(exc).__name__}).",
                        ),
                    ),
                    verified_figures=first_report.verified_figures,
                    checked_prose_tokens=first_report.checked_prose_tokens,
                    unverified_numeric_count=first_report.unverified_numeric_count,
                    causal_violations=first_report.causal_violations,
                    provenance_violations=first_report.provenance_violations,
                    summary_notes=first_report.summary_notes
                    + (f"Repair attempt failed safely ({type(exc).__name__}).",),
                )

        # ------------------------------------------------------------------
        # Fail-closed abstention: strip unverified prose & causal metadata
        # ------------------------------------------------------------------
        abstained = build_abstained_answer(
            toolset.ledger,
            final_report,
            last_draft,
            agent_cfg=self._agent_cfg,
        )
        return self._wrap_result(
            abstained,
            toolset.ledger,
            model_label=str(model_label),
            repair_attempted=repair_attempted,
            include_tool_trace=include_tool_trace,
        )

    def ask(
        self,
        question: str,
        *,
        include_tool_trace: bool = False,
        history: Sequence[ChatTurn] = (),
    ) -> OrchestratorResult:
        """Synchronous wrapper around ask_async()."""
        return asyncio.run(
            self.ask_async(
                question,
                include_tool_trace=include_tool_trace,
                history=history,
            )
        )

    def _wrap_result(
        self,
        answer: GroundedAnswer,
        ledger: ToolEvidenceLedger,
        *,
        model_label: str,
        repair_attempted: bool,
        include_tool_trace: bool,
    ) -> OrchestratorResult:
        sources, yr_range, obs_types = _extract_ledger_provenance(ledger)
        traces = _summarize_traces(ledger) if include_tool_trace else ()
        return OrchestratorResult(
            answer=answer,
            provider_used=self._provider,
            model_used=model_label,
            output_mode_used=self._output_mode,
            repair_attempted=repair_attempted,
            tool_traces=traces,
            source_ids=sources,
            year_range=yr_range,
            observation_types=obs_types,
        )
