<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="web/static/img/logo-card.png" />
    <img src="web/static/img/logo.png" alt="PopIntel" width="320" />
  </picture>
</p>

# PopIntel — Evidence-First Global Population Intelligence

[![CI](https://github.com/junaidhaider153/PopIntel/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Release](https://img.shields.io/badge/release-v0.1.0-sky)

**PopIntel** is a CPU-first, zero-daemon, evidence-first demographic analytics, simulation, and AI intelligence platform. It combines UN WPP 2024 and World Bank WDI data inside embedded DuckDB with a vectorized Leslie cohort-component simulator, leakage-safe embargoed ML benchmarking (MAPIE v1 conformal intervals + Grouped TreeSHAP), Demographic Twins, and a claim-audited AI Q&A assistant exposed through a multi-page web app (`/` & `/chat`), 12 REST API endpoints (`/v1/*`), FastMCP (`/mcp` & stdio), and a 7-screen Streamlit analytics console.

## Quickstart (Zero API Keys Required)

PopIntel ships with a committed SHA-256-verified 15-country offline sample bundle (`data/sample/popintel_sample_v1.parquet`, 3.9 MB) so you can run the entire platform locally in under 60 seconds:

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[api,ui,ml,agent,dev]"

popintel ingest --sample         # Build local DuckDB offline (< 60 s)
popintel index-docs              # Index curated methodology corpus for hybrid RAG
popintel serve                   # Launch Web UI (/ & /chat), REST API (/docs), and MCP (/mcp)
```

- **Landing Page & Live Leslie Pyramid:** `http://127.0.0.1:8000/`
- **Grounded AI Chat Workspace:** `http://127.0.0.1:8000/chat`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **7-Screen Analytics Dashboard:** `popintel demo` (starts FastAPI + Streamlit together)
- **MCP Server (stdio):** `popintel mcp`
- **Full 200-Country Dataset:** `python scripts/download_un_wpp.py --download && popintel ingest --full && popintel ingest --wb`

### Optional Cloud LLM & Vercel Deployment
- **Local-first default:** Works with local Ollama or drop-in Gemini / OpenAI / Anthropic keys via `.env` (copy from `.env.example`).
- **Vercel Serverless:** Ready out of the box via `api/index.py` + `vercel.json` (zero-config sample DuckDB bootstrap into `/tmp/popintel.duckdb`, or set `POPINTEL_DB_URL` to stream a full 200-country DuckDB release).
- **Docker Compose:** `docker compose up --build` (localhost-bound read-only API + API-only Streamlit UI).

## Scientific Guarantees (Enforced by Tests and `scripts/check_consistency.py`)
1. **Hard 2023 cutoff:** UN WPP 2024 values for 2024+ are projections and never ML ground truth.
2. **Three-way embargoed validation:** fit / calibration / evaluation origins separated by 5-year gaps; country holdout reported separately.
3. **Brutal baselines and a sealed holdout:** persistence and demographic-momentum baselines on identical folds; relative MAE with bootstrap CI; tuning and model choice on folds 1–2 only, the final fold evaluated once (`holdout_reuse = False`); COVID-19 and other shocks flagged; losses reported honestly.
4. **Honest uncertainty:** MAPIE v1 conformal intervals, coverage reported as empirical (`empirical_not_guaranteed`), single-vintage (pseudo-out-of-sample) limitation stated.
5. **Zero-tolerance numeric auditing:** every number in an AI answer is bound to a tool result (`ToolEvidenceLedger` evidence reference) and matched at its printed precision, or the system abstains.
6. **No causal claims:** statistical associations only; lineage of UN-derived World Bank series always disclosed.

## Documentation Map

| Area | Document |
| :--- | :--- |
| System & AI Architecture | `docs/ARCHITECTURE.md`, `docs/AI_AGENT_ARCHITECTURE.md`, `docs/API_DOCUMENTATION.md` |
| Measured Release Cards & Benchmarks | `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `reports/ml_benchmark.md` |
| Requirements & Roadmap | `docs/PRD.md` (`FR-01`–`FR-10`), `docs/SRS.md`, `docs/ROADMAP.md` |
| Technical & Database Specs | `docs/TRD.md`, `docs/TDD.md`, `docs/DATABASE_SCHEMA.md`, `sql/schema.sql` |
| Data Governance & Quality | `docs/DATA_GOVERNANCE_AND_LINEAGE.md`, `docs/TESTING_STRATEGY.md`, `docs/UI_SPEC.md` |
| Architecture Decisions | `docs/decision_log.md` (ADR-001–ADR-023) |
| Executable Configs & Checker | `configs/sources.yaml`, `configs/modeling.yaml`, `configs/agent.yaml`, `scripts/check_consistency.py` |

## Stack
Python 3.12 · DuckDB · pandas 3 · NumPy · scikit-learn / LightGBM / XGBoost · MAPIE v1 · SHAP · PydanticAI 2 · FastEmbed / BM25 · FastAPI · FastMCP 4 · Streamlit + Plotly.

## Licensing and Data Attribution
- **Code:** MIT. Dependencies are permissive only (no AGPL/GPL; PDF parsing uses `pypdf`, not PyMuPDF).
- **UN WPP 2024:** CC BY 3.0 IGO. **World Bank WDI:** CC BY 4.0.
- **Ethics:** statistical associations only, never causal claims; always report uncertainty and provenance.
