"""CLI runner for the Phase 4 10-prompt LLM provider spike (T5.3 / AGENT-04).

Defaults to Google Gemini API (``gemini-3.8-flash``) with free-tier RPM pacing
(``--delay-seconds 14.0``) and jittered 429 exponential backoff.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from popintel.agent.provider import DEFAULT_GEMINI_MODEL, OutputModeName, ProviderName
from popintel.agent.spike import SPIKE_PROMPTS, run_provider_spike
from popintel.config import load_runtime_settings
from popintel.db.store import PopIntelStore


def _parse_modes(raw: str) -> tuple[OutputModeName, ...]:
    allowed = {"tool", "prompted", "native"}
    modes: list[OutputModeName] = []
    for item in raw.split(","):
        cleaned = item.strip().lower()
        if not cleaned:
            continue
        if cleaned not in allowed:
            raise ValueError(f"Unsupported output mode {cleaned!r}; expected one of {allowed}.")
        modes.append(cast(OutputModeName, cleaned))
    if not modes:
        raise ValueError("At least one output mode must be specified.")
    return tuple(modes)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PopIntel's 10-prompt LLM provider spike (T5.3)."
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "ollama", "openai", "anthropic"),
        default="gemini",
        help="LLM provider to benchmark (default: gemini).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Model ID (default: {DEFAULT_GEMINI_MODEL}; e.g. gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--modes",
        default="tool,prompted",
        help="Comma-separated PydanticAI 2.x output modes to test (default: tool,prompted).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=None,
        help="Pause between prompts in seconds (default: 14.0 for gemini, 0.0 otherwise).",
    )
    parser.add_argument(
        "--prompts",
        type=int,
        default=10,
        help="Number of canonical prompts to run (1..10, default: 10).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/processed/popintel.duckdb"),
        help="Path to PopIntel DuckDB database.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing Phase 3 benchmark reports.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/provider_spike.json"),
        help="Output JSON report path (default: reports/provider_spike.json).",
    )
    args = parser.parse_args()

    if args.prompts < 1 or args.prompts > len(SPIKE_PROMPTS):
        raise SystemExit(f"--prompts must be between 1 and {len(SPIKE_PROMPTS)}.")

    modes = _parse_modes(args.modes)
    provider = cast(ProviderName, args.provider)
    env_file = Path(".env") if Path(".env").exists() else None
    settings = load_runtime_settings(env_file=env_file)

    with PopIntelStore(args.db, read_only=True) as store:
        report = run_provider_spike(
            store,
            provider=provider,
            model_name=args.model,
            output_modes=modes,
            prompts=SPIKE_PROMPTS[: args.prompts],
            delay_seconds=args.delay_seconds,
            reports_dir=args.reports_dir,
            output_path=args.out,
            runtime_settings=settings,
        )

    print(
        f"Provider Spike: provider={report.provider} model={report.model_name} "
        f"delay={report.delay_seconds}s gate={'PASS' if report.passes_spike_gate else 'FAIL'} "
        f"winner={report.winning_output_mode}"
    )
    print(
        f"{'mode':<10} {'schema_ok':<12} {'eval_ok':<12} {'audit_ok':<12} "
        f"{'xport_err':<10} {'p50_ms':<10} {'p95_ms':<10} {'gate'}"
    )
    for m in report.modes:
        ev_pct = m.schema_valid_rate_evaluable * 100.0
        print(
            f"{m.output_mode:<10} "
            f"{m.schema_valid_count}/{m.total_prompts} ({m.schema_valid_rate * 100:5.1f}%) "
            f"{m.schema_valid_count}/{m.evaluable_prompts} ({ev_pct:5.1f}%) "
            f"{m.first_pass_audit_count}/{m.total_prompts} ({m.first_pass_audit_rate * 100:5.1f}%) "
            f"{m.transport_error_count:<10} "
            f"{m.p50_ms:<10.1f} {m.p95_ms:<10.1f} "
            f"{'PASS' if m.meets_min_schema_valid_rate else 'FAIL'}"
        )
    print(f"Wrote {args.out}")
    return 0 if report.passes_spike_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
