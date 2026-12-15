"""10-prompt LLM provider spike harness (T5.3 / AGENT-04 / ADR-009).

Evaluates a candidate provider/model across ``tool`` and ``prompted`` PydanticAI 2.x output modes
against PopIntel's real deterministic toolset and Numeric Claim Auditor.
Separates HTTP 429 / transport errors from genuine schema validation failures and applies
free-tier RPM pacing + jittered exponential backoff on 429 responses.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from popintel.agent.auditor import audit_grounded_answer
from popintel.agent.provider import (
    OutputModeName,
    ProviderName,
    build_llm_model,
    create_popintel_agent,
)
from popintel.agent.tools import PopIntelAgentToolset
from popintel.config import AgentConfig, RuntimeSettings, load_agent_config, load_runtime_settings
from popintel.db.store import PopIntelStore

SpikeErrorCategory = Literal[
    "none",
    "schema_validation",
    "rate_limit_429",
    "timeout",
    "transport_or_api",
    "other",
]


class _FrozenSpikeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpikePromptSpec(_FrozenSpikeModel):
    prompt_id: str
    category: str
    question: str


class SpikePromptResult(_FrozenSpikeModel):
    prompt_id: str
    category: str
    output_mode: OutputModeName
    schema_valid: bool
    first_pass_audit_passed: bool
    error_category: SpikeErrorCategory = "none"
    error_message: str | None = None
    tool_calls_count: int = 0
    latency_ms: float = 0.0
    attempts: int = 1
    audit_violation_codes: tuple[str, ...] = ()


class SpikeModeSummary(_FrozenSpikeModel):
    output_mode: OutputModeName
    total_prompts: int
    transport_error_count: int
    evaluable_prompts: int
    schema_valid_count: int
    schema_valid_rate: float
    schema_valid_rate_evaluable: float
    first_pass_audit_count: int
    first_pass_audit_rate: float
    p50_ms: float
    p95_ms: float
    meets_min_schema_valid_rate: bool
    results: tuple[SpikePromptResult, ...]


class ProviderSpikeReport(_FrozenSpikeModel):
    provider: ProviderName
    model_name: str
    executed_at_utc: str
    min_schema_valid_rate: float
    delay_seconds: float
    winning_output_mode: OutputModeName | None
    passes_spike_gate: bool
    modes: tuple[SpikeModeSummary, ...]


SPIKE_PROMPTS: tuple[SpikePromptSpec, ...] = (
    SpikePromptSpec(
        prompt_id="p01_profile_pak_2023",
        category="country_profile",
        question=(
            "What was Pakistan's (PAK) estimated population, total fertility rate, and median age "
            "in 2023?"
        ),
    ),
    SpikePromptSpec(
        prompt_id="p02_compare_pak_jpn",
        category="compare_countries",
        question="Compare Pakistan (PAK) and Japan (JPN) population growth from 2000 to 2023.",
    ),
    SpikePromptSpec(
        prompt_id="p03_momentum_pak_30y",
        category="demographic_momentum",
        question=(
            "What is Pakistan's (PAK) demographic momentum decomposition over a 30-year horizon "
            "starting in 2023?"
        ),
    ),
    SpikePromptSpec(
        prompt_id="p04_sim_jpn_2053",
        category="cohort_simulation",
        question=(
            "Simulate Japan's (JPN) cohort population from 2023 over a 30-year horizon under "
            "baseline fertility and report the simulated 2053 total population."
        ),
    ),
    SpikePromptSpec(
        prompt_id="p05_ml_predict_pak_2018",
        category="ml_prediction",
        question=(
            "What is the active ML model's 5-year annualized growth prediction and 80% conformal "
            "interval for Pakistan (PAK) from origin year 2018, and how does it compare to the "
            "persistence baseline?"
        ),
    ),
    SpikePromptSpec(
        prompt_id="p06_twins_pak_2023",
        category="demographic_twins",
        question=(
            "Find Pakistan's (PAK) top 3 historical demographic twins as of 2023 and summarize "
            "the top twin's observed 20-year fertility change."
        ),
    ),
    SpikePromptSpec(
        prompt_id="p07_trends_ind_tfr",
        category="country_trends",
        question="Report India's (IND) total fertility rate in 2015 and 2023.",
    ),
    SpikePromptSpec(
        prompt_id="p08_ml_benchmarks",
        category="ml_benchmarks",
        question=(
            "Summarize the sealed 2018-2023 holdout MAE of the active headline ML model versus "
            "the persistence and demographic momentum baselines."
        ),
    ),
    SpikePromptSpec(
        prompt_id="p09_unknown_country_abstain",
        category="unknown_country_abstention",
        question="What was the 2023 population of country code ZZZ?",
    ),
    SpikePromptSpec(
        prompt_id="p10_compare_nga_deu",
        category="compare_countries",
        question=(
            "Compare Nigeria (NGA) and Germany (DEU) populations and annualized growth rates "
            "between 2010 and 2023."
        ),
    ),
)


def _sanitize_error_message(exc: BaseException) -> str:
    """Return a concise, secret-safe error summary (max 240 chars)."""
    text = f"{type(exc).__name__}: {exc}"
    text = " ".join(text.split())
    return text[:240]


def classify_spike_exception(exc: BaseException) -> SpikeErrorCategory:
    """Separate transport/429/timeout failures from genuine schema-validation failures."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, ModelHTTPError):
        if exc.status_code == 429:
            return "rate_limit_429"
        return "transport_or_api"
    if isinstance(exc, (UnexpectedModelBehavior, ValidationError)):
        return "schema_validation"

    msg_lower = str(exc).lower()
    if "429" in msg_lower or "resource_exhausted" in msg_lower or "rate limit" in msg_lower:
        return "rate_limit_429"
    if "timed out" in msg_lower or "timeout" in msg_lower:
        return "timeout"
    if any(
        kw in msg_lower
        for kw in (
            "connection",
            "connecterror",
            "503",
            "502",
            "500",
            "unavailable",
            "network",
            "http",
        )
    ):
        return "transport_or_api"
    if any(kw in msg_lower for kw in ("validation", "schema", "output", "json", "parse")):
        return "schema_validation"
    return "other"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


async def _run_single_prompt(
    store: PopIntelStore,
    model: Model,
    prompt: SpikePromptSpec,
    *,
    output_mode: OutputModeName,
    agent_cfg: AgentConfig,
    reports_dir: Path | None,
    max_rate_limit_retries: int,
    rate_limit_base_seconds: float,
    timeout_seconds: float,
) -> SpikePromptResult:
    agent = create_popintel_agent(model, output_mode=output_mode, retries=2)
    limits = UsageLimits(
        tool_calls_limit=agent_cfg.orchestrator.max_tool_calls_per_turn,
        request_limit=agent_cfg.orchestrator.max_tool_calls_per_turn + 6,
    )

    last_exc: BaseException | None = None
    last_cat: SpikeErrorCategory = "other"
    attempts = 0

    for attempt in range(1, max_rate_limit_retries + 2):
        attempts = attempt
        toolset = PopIntelAgentToolset(store, reports_dir=reports_dir)
        t0 = time.perf_counter()
        try:
            run_result = await asyncio.wait_for(
                agent.run(prompt.question, deps=toolset, usage_limits=limits),
                timeout=timeout_seconds,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            answer = run_result.output
            audit_report = audit_grounded_answer(
                answer,
                toolset.ledger,
                prompt.question,
                agent_cfg=agent_cfg,
            )
            return SpikePromptResult(
                prompt_id=prompt.prompt_id,
                category=prompt.category,
                output_mode=output_mode,
                schema_valid=True,
                first_pass_audit_passed=audit_report.passed,
                error_category="none",
                error_message=None,
                tool_calls_count=len(toolset.ledger.trace_ids),
                latency_ms=elapsed_ms,
                attempts=attempts,
                audit_violation_codes=tuple(sorted({v.code for v in audit_report.violations})),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            last_exc = exc
            last_cat = classify_spike_exception(exc)
            if last_cat == "rate_limit_429" and attempt <= max_rate_limit_retries:
                backoff = min(
                    90.0,
                    rate_limit_base_seconds * (2 ** (attempt - 1)) + random.uniform(1.0, 5.0),
                )
                await asyncio.sleep(backoff)
                continue
            return SpikePromptResult(
                prompt_id=prompt.prompt_id,
                category=prompt.category,
                output_mode=output_mode,
                schema_valid=False,
                first_pass_audit_passed=False,
                error_category=last_cat,
                error_message=_sanitize_error_message(exc),
                tool_calls_count=len(toolset.ledger.trace_ids),
                latency_ms=elapsed_ms,
                attempts=attempts,
                audit_violation_codes=(),
            )

    return SpikePromptResult(
        prompt_id=prompt.prompt_id,
        category=prompt.category,
        output_mode=output_mode,
        schema_valid=False,
        first_pass_audit_passed=False,
        error_category=last_cat,
        error_message=_sanitize_error_message(last_exc) if last_exc else "Unknown failure.",
        tool_calls_count=0,
        latency_ms=0.0,
        attempts=attempts,
        audit_violation_codes=(),
    )


async def run_provider_spike_async(
    store: PopIntelStore,
    *,
    provider: ProviderName,
    model_name: str,
    output_modes: tuple[OutputModeName, ...] = ("tool", "prompted"),
    prompts: tuple[SpikePromptSpec, ...] | None = None,
    delay_seconds: float | None = None,
    max_rate_limit_retries: int = 4,
    rate_limit_base_seconds: float = 15.0,
    reports_dir: Path | None = None,
    output_path: Path | None = None,
    agent_cfg: AgentConfig | None = None,
    runtime_settings: RuntimeSettings | None = None,
    model_override: Model | None = None,
) -> ProviderSpikeReport:
    """Run the 10-prompt spike across output_modes and optionally persist JSON report."""
    cfg = agent_cfg or load_agent_config()
    settings = runtime_settings or load_runtime_settings()
    selected_prompts = (
        prompts if prompts is not None else SPIKE_PROMPTS[: cfg.orchestrator.spike.prompts]
    )
    min_rate = cfg.orchestrator.spike.min_schema_valid_rate
    effective_delay = (
        delay_seconds
        if delay_seconds is not None
        else (14.0 if provider == "gemini" and model_override is None else 0.0)
    )
    timeout_s = float(cfg.orchestrator.timeout_seconds.get(provider, 45))

    model = (
        model_override
        if model_override is not None
        else build_llm_model(provider, model_name, settings, agent_cfg=cfg)
    )

    mode_summaries: list[SpikeModeSummary] = []
    for mode_idx, mode in enumerate(output_modes):
        mode_results: list[SpikePromptResult] = []
        for p_idx, prompt in enumerate(selected_prompts):
            if (mode_idx > 0 or p_idx > 0) and effective_delay > 0.0:
                await asyncio.sleep(effective_delay)
            res = await _run_single_prompt(
                store,
                model,
                prompt,
                output_mode=mode,
                agent_cfg=cfg,
                reports_dir=reports_dir,
                max_rate_limit_retries=max_rate_limit_retries,
                rate_limit_base_seconds=rate_limit_base_seconds,
                timeout_seconds=timeout_s,
            )
            mode_results.append(res)

        total = len(mode_results)
        transport_errs = sum(
            1
            for r in mode_results
            if r.error_category in ("rate_limit_429", "timeout", "transport_or_api")
        )
        evaluable = total - transport_errs
        schema_ok = sum(1 for r in mode_results if r.schema_valid)
        audit_ok = sum(1 for r in mode_results if r.first_pass_audit_passed)
        latencies = [r.latency_ms for r in mode_results if r.latency_ms > 0.0]

        schema_rate = round(schema_ok / total, 4) if total > 0 else 0.0
        schema_rate_eval = round(schema_ok / evaluable, 4) if evaluable > 0 else 0.0
        audit_rate = round(audit_ok / total, 4) if total > 0 else 0.0
        p50 = round(statistics.median(latencies), 2) if latencies else 0.0
        p95 = _percentile(latencies, 95.0)

        mode_summaries.append(
            SpikeModeSummary(
                output_mode=mode,
                total_prompts=total,
                transport_error_count=transport_errs,
                evaluable_prompts=evaluable,
                schema_valid_count=schema_ok,
                schema_valid_rate=schema_rate,
                schema_valid_rate_evaluable=schema_rate_eval,
                first_pass_audit_count=audit_ok,
                first_pass_audit_rate=audit_rate,
                p50_ms=p50,
                p95_ms=p95,
                meets_min_schema_valid_rate=schema_rate >= min_rate,
                results=tuple(mode_results),
            )
        )

    passing_modes = [m for m in mode_summaries if m.meets_min_schema_valid_rate]
    winning_mode: OutputModeName | None = None
    if passing_modes:
        best = max(
            passing_modes,
            key=lambda m: (
                m.schema_valid_rate,
                m.first_pass_audit_rate,
                1 if m.output_mode == cfg.orchestrator.output_mode else 0,
                -m.p50_ms,
            ),
        )
        winning_mode = best.output_mode

    report = ProviderSpikeReport(
        provider=provider,
        model_name=model_name,
        executed_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        min_schema_valid_rate=min_rate,
        delay_seconds=effective_delay,
        winning_output_mode=winning_mode,
        passes_spike_gate=winning_mode is not None,
        modes=tuple(mode_summaries),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def run_provider_spike(
    store: PopIntelStore,
    *,
    provider: ProviderName,
    model_name: str,
    output_modes: tuple[OutputModeName, ...] = ("tool", "prompted"),
    prompts: tuple[SpikePromptSpec, ...] | None = None,
    delay_seconds: float | None = None,
    max_rate_limit_retries: int = 4,
    rate_limit_base_seconds: float = 15.0,
    reports_dir: Path | None = None,
    output_path: Path | None = None,
    agent_cfg: AgentConfig | None = None,
    runtime_settings: RuntimeSettings | None = None,
    model_override: Model | None = None,
) -> ProviderSpikeReport:
    """Synchronous convenience wrapper around run_provider_spike_async()."""
    return asyncio.run(
        run_provider_spike_async(
            store,
            provider=provider,
            model_name=model_name,
            output_modes=output_modes,
            prompts=prompts,
            delay_seconds=delay_seconds,
            max_rate_limit_retries=max_rate_limit_retries,
            rate_limit_base_seconds=rate_limit_base_seconds,
            reports_dir=reports_dir,
            output_path=output_path,
            agent_cfg=agent_cfg,
            runtime_settings=runtime_settings,
            model_override=model_override,
        )
    )
