---
name: phase-4-agent-auditor
description: "Phase 4 of PopIntel: evidence-bound Numeric Claim Auditor (built first), provider spike, PydanticAI orchestrator, /v1/ask and hybrid RAG with pypdf and in-process BM25. Use for tickets T5.1 to T5.5."
---
# /phase-4-agent-auditor — Agent, Auditor & RAG (tickets T5.1–T5.5, 16–22 h)

Prerequisites: `pip install -e ".[agent,api,ui,ml,dev]"`. Read: `docs/AI_AGENT_ARCHITECTURE.md` (all, incl. §8), `docs/TRD.md` (§6), `docs/SRS.md` (`AGENT-*`), `configs/agent.yaml`, `.agents/rules/ai-agent-grounding.md`.

Order matters: auditor first (pure Python, offline), model last.
1. Tools (T5.1): wrap service functions, record results in the `ToolEvidenceLedger` under `tool_trace_id`; payloads have stable JSON paths and pre-computed differences/ratios.
2. `agent/auditor.py` (T5.2): Stage A evidence binding, Stage B precision-aware matching, causal-phrase scan, one repair pass, fail-closed abstention. Write `tests/evals/test_claim_auditor.py` with 30+ cases: hallucinated digit, right number wrong country/year, fabricated `evidence_ref`, tampered figure, rounding (`240.5M` ok, `241M` fails), projected-year confusion, causal phrasing, missing data abstention.
3. Provider spike (T5.3): 10 prompts against the candidate model in `tool` and `prompted` output modes; record schema-valid rate; if below 90% switch model/provider before writing more code. Local 7–8B models are slow on CPU: use the per-provider timeouts in config.
4. `agent/orchestrator.py` + `/v1/ask` + Q&A screen (T5.4): `Agent(..., output_type=GroundedAnswer)`; never `result_type`.
5. RAG (T5.5, cut first if time is short): `pypdf` indexer, in-process BM25, FastEmbed cosine, RRF; hashing embedder stub in CI; retrieved text is untrusted.

Exit gate: `make gate` and `make test-eval` green; a live question abstains instead of hallucinating.
