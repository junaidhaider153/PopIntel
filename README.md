# PopIntel — AI-Powered Country Population Intelligence

[![CI](https://github.com/your-org/popintel/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**PopIntel** is a CPU-first, zero-daemon, evidence-first platform for demographic analytics: auditable country accounting, a real-time Leslie cohort-component simulator with exact momentum decomposition, a leakage-safe embargoed ML benchmark that reports honestly against baselines, and a claim-audited AI Q&A layer exposed through REST and MCP.

> **Status: documentation v1.3.1, development-ready.** No application code beyond the scaffold exists yet; no performance number is claimed until measured (`reports/`).

## Start Here (Solo Developer + Antigravity)
1. Read `docs/MVP_FAST_TRACK.md` (10 min), then `docs/DEVELOPMENT_PLAN.md` (tickets, hours, tiers).
2. Day 0:
   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate     # Windows: use WSL2
   pip install -e ".[dev]"
   python scripts/check_consistency.py && pytest -q          # must be green
   ```
3. Open the folder in **Google Antigravity** → run `/bootstrap` → `/phase-1-data-core` (`docs/ANTIGRAVITY_GUIDE.md`).
4. Realistic effort: Demo 1 in 37–49 h, full v0.1.0 in 94–127 h.

## Quickstart (After Phase 1–2, Zero API Keys)
`data/sample/` is empty in this repo. Build it once (after the first full UN ingest, ticket T1.6: `popintel build-sample`) and commit it; **`ingest --sample` only works after that**. Until then use `python scripts/download_un_wpp.py --check`, the real download, and `popintel ingest --full`.
```bash
popintel ingest --sample      # committed 15-country sample, offline, < 60 s (after T1.6)
popintel serve                # API at http://127.0.0.1:8000/docs
make ui                       # Streamlit dashboard (second terminal)
popintel mcp                  # MCP server over stdio for Claude Desktop
```
Full science requires `popintel ingest --full` (UN files about 0.6 GB) and `pip install -e ".[ml]"`.

## Scientific Guarantees (Enforced by Tests and `scripts/check_consistency.py`)
1. **Hard 2023 cutoff:** UN WPP 2024 values for 2024+ are projections and never ML ground truth.
2. **Three-way embargoed validation:** fit / calibration / evaluation origins separated by 5-year gaps; country holdout reported separately.
3. **Brutal baselines and a sealed holdout:** persistence and demographic-momentum baselines on identical folds; relative MAE with bootstrap CI; tuning and model choice on folds 1–2 only, the final fold evaluated once; COVID-19 and other shocks flagged; losses reported honestly.
4. **Honest uncertainty:** MAPIE v1 conformal intervals, coverage reported as empirical, single-vintage (pseudo-out-of-sample) limitation stated.
5. **Zero-tolerance numeric auditing:** every number in an AI answer is bound to a tool result (evidence reference) and matched at its printed precision, or the system abstains.
6. **No causal claims;** lineage of UN-derived World Bank series always disclosed.

## Documentation Map
| Need | Document |
| :--- | :--- |
| What to build, in what order | `docs/MVP_FAST_TRACK.md`, `docs/ROADMAP.md`, `docs/DEVELOPMENT_PLAN.md` |
| Why / for whom | `docs/PRD.md` (`FR-01`–`FR-10`), `docs/SRS.md` (binding IDs + traceability) |
| Exact formulas and stack | `docs/TRD.md`, `docs/TDD.md`, `docs/DATABASE_SCHEMA.md`, `sql/schema.sql` |
| Data sources and legal | `docs/DATA_GOVERNANCE_AND_LINEAGE.md`, `configs/sources.yaml` |
| AI, auditor, MCP | `docs/AI_AGENT_ARCHITECTURE.md`, `docs/API_DOCUMENTATION.md`, `configs/agent.yaml` |
| UI | `docs/UI_SPEC.md` |
| Quality | `docs/TESTING_STRATEGY.md`, `scripts/check_consistency.py` |
| Decisions and review | `docs/decision_log.md` (ADR-001–022), `docs/PROJECT_REVIEW_v1.3.md`, `docs/RESEARCH_AND_VERIFICATION.md` |
| Working with Antigravity | `AGENTS.md`, `.agents/rules/`, `.agents/skills/`, `docs/ANTIGRAVITY_GUIDE.md`, `ANTIGRAVITY_MASTER_PROMPT.md` |
| Release artefact templates | `docs/templates/MODEL_CARD.template.md`, `docs/templates/DATA_CARD.template.md` |

**Precedence on conflict:** `AGENTS.md` + rules → `configs/*.yaml` → `sql/schema.sql`/TRD/TDD → SRS/PRD/API → roadmap/ADRs.

## Stack
Python 3.12 · DuckDB · pandas 3 · scikit-learn / LightGBM / XGBoost · MAPIE v1 · SHAP · PydanticAI 2 · FastEmbed · FastAPI · FastMCP 4 · Streamlit + Plotly. Install extras per slice: `[api,ui]` (Slice 2), `[ml]` (Phase 3), `[agent]` (Phase 4), `[all]` for CI.

## Licensing and Data Attribution
- **Code:** MIT. Dependencies are permissive only (no AGPL/GPL; PDF parsing uses `pypdf`, not PyMuPDF).
- **UN WPP 2024:** CC BY 3.0 IGO. **World Bank WDI:** CC BY 4.0.
- **Deferred to v0.2.0:** Wittgenstein Centre WCDE comparator (pin version + md5); IHME GBD 2021 only as a user-supplied local file (non-commercial, never redistributed).
- **Ethics:** statistical associations only, never causal claims; always show uncertainty.
