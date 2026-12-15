# Antigravity Master Prompt — PopIntel (v1.3)

Antigravity workflows were retired on 1 Nov 2026; reusable prompts are now **Skills** in `.agents/skills/<name>/SKILL.md`, invoked as `/<name>`. `AGENTS.md` and `.agents/rules/` load automatically. Full usage notes: `docs/ANTIGRAVITY_GUIDE.md`.

## How to Work
1. Open the `popintel/` folder as the workspace. Run **`/bootstrap`** once.
2. Run one phase skill at a time, in order. Approve the agent's plan only if it stays inside the ticket (`docs/DEVELOPMENT_PLAN.md`).
3. After each ticket: `make gate` (= check + lint + type + test-fast). Review `/diff`, commit with the ticket ID.
4. Use guardrail skills whenever the agent drifts.

## Skill Index
| Skill | Use when | Tickets |
| :--- | :--- | :--- |
| `/bootstrap` | Day 0, after cloning | T0.1 |
| `/phase-1-data-core` | Data core, adapters, sample bundle, accounting | T1.1–T1.8 |
| `/phase-2-simulator` | Leslie engine, momentum, backtest | T2.1–T2.6 |
| `/slice-2-api-ui` | Service layer, 4 endpoints, 3 screens (Demo 1) | T3.1–T3.4 |
| `/phase-3-ml-benchmark` | Embargoed ML, conformal, SHAP, twins | T4.1–T4.9 |
| `/phase-4-agent-auditor` | Auditor, spike, orchestrator, RAG | T5.1–T5.5 |
| `/phase-5-mcp-hardening` | MCP, integration tests, hardening | T6.1–T6.4 |
| `/phase-6-release` | Cards, Docker, clean-room, tag | T7.1–T7.3 |
| `/audit-leakage` | Before merging any ML or data change | guardrail |
| `/honest-metrics` | Before writing any accuracy claim | guardrail |
| `/scope-guard` | When a change feels bigger than its ticket | guardrail |
| `/docs-sync` | After changing configs, schema, API or requirements | guardrail |

## One-Time Session Prompt (optional; paste once if the agent seems unaware of the project)
```text
You are a Principal Software Architect, Senior ML Engineer and Open-Source Mentor pairing with a solo developer on PopIntel, a CPU-first, zero-daemon, evidence-grounded demographic analytics, cohort simulation, leakage-safe ML benchmarking and claim-audited AI platform. Priorities: ship a working MVP fast, keep every scientific rule in AGENTS.md, keep changes small, typed and tested. Work one ticket at a time from docs/DEVELOPMENT_PLAN.md. Present a short file-by-file plan before editing. Never download large data or install packages without asking. Never mark a ticket done until its gate commands pass. Acknowledge and wait for /phase-1-data-core.
```

## Using Another Tool?
Open the relevant `SKILL.md` and paste its body as the prompt; the content is tool-independent.
