# Technical Design Document (TDD) — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Target Environments:** Local CPU (macOS / Linux / Windows) & Single-Host Docker Compose

---

## 1. High-Level Architectural Design Principles

1. **Library-First Modular Monolith:** Every core capability lives inside `src/popintel/` as typed, unit-testable Python modules. FastAPI, FastMCP, Typer CLI, and Streamlit are thin presentation/transport adapters over the exact same service layer.
2. **Zero-Daemon Local Storage:** DuckDB (`data/processed/popintel.duckdb`) serves as the single unified relational, analytical, full-text, and vector store, backed by immutable versioned Parquet exports (`data/processed/parquet/`) and SHA-256 ingestion manifests (`data/manifests/`).
3. **Hard Epistemic Firewalls in Code:** Data guards (`observation_type`, `year <= 2023`, `embargo_gap == 5`, `NumericClaimAuditor`) are enforced at runtime via Python assertions and Pydantic/Pandera validators—never merely documented as conventions.
4. **Extensible Open-Source Plugin Contracts:** Abstract base classes (`DataSourceAdapter`, `BaseForecaster`, `LLMProviderAdapter`) allow external contributors to add subnational census feeds, alternative fertility models, or custom local LLMs without modifying core code.

---

## 2. Monorepo Structure & Module Responsibilities

```text
popintel/
├── AGENTS.md                        # Always-on agent constitution (kept lean: Antigravity 24 KB/file, 20k-token always-on budget)
├── ANTIGRAVITY_MASTER_PROMPT.md     # Index of skills + one-time session prompt + guardrail prompts
├── .agents/
│   ├── rules/                       # Flat *.md with frontmatter (ml-protocol, python-quality, ai-agent-grounding, ui-and-deploy)
│   └── skills/<name>/SKILL.md       # /bootstrap, /phase-1-data-core ... /phase-6-release, /audit-leakage, /honest-metrics, /scope-guard, /docs-sync
├── configs/                         # sources.yaml, modeling.yaml, agent.yaml (executable source of truth)
├── sql/schema.sql                   # Canonical DuckDB / PostgreSQL-portable DDL
├── data/
│   ├── raw/ processed/ manifests/   # git-ignored (SHA-256 manifests are committed)
│   └── sample/                      # COMMITTED 15-country parquet (<= 15 MB) + manifest (ADR-016)
├── scripts/check_consistency.py     # Cross-file drift checker (CI enforced)
├── src/popintel/
│   ├── config.py                    # Typed Pydantic Settings + YAML config loader
│   ├── exceptions.py                # Typed domain exceptions -> stable HTTP/MCP error codes
│   ├── models.py                    # Pydantic result envelopes shared by services, API, MCP, agent (ProvenanceMeta, ...)
│   ├── cli.py                       # Typer CLI (ingest, build-sample, quality-report, compare, simulate, backtest-sim, benchmark, serve, mcp, demo)
│   ├── db/{store.py,queries.py}     # DuckDB manager, DDL bootstrap, parameterized queries with mandatory observation_type filters
│   ├── data/
│   │   ├── base.py                  # DataSourceAdapter Protocol + SHA-256 manifest writer
│   │   ├── contracts.py             # Pandera DataFrameSchemas (import pandera.pandas as pa)
│   │   └── adapters/{un_wpp.py, sample_builder.py, world_bank.py}   # world_bank.py arrives in Phase 3 (T4.0); wcde.py / ihme.py in v0.2.0
│   ├── analytics/{accounting.py, comparisons.py}
│   ├── simulation/{leslie.py, momentum.py, backtest.py}
│   ├── features/builder.py          # Origin-safe lags/rolling, VIF audit, observed-only guard
│   ├── ml/{splits.py, baselines.py, train.py, explain.py, clustering.py}
│   ├── rag/{indexer.py, retriever.py}   # pypdf + in-process BM25 + FastEmbed cosine + RRF
│   ├── services/                    # THE shared layer: catalog, profiles, compare, simulate, ml, docs (pure functions over a Store)
│   ├── agent/{schemas.py, tools.py, auditor.py, orchestrator.py}   # tools = services + ledger recording
│   ├── api/{app.py, schemas.py, routers/}   # thin: validate -> call service -> envelope
│   ├── mcp/server.py                # thin: 7 tools + 2 resources -> services
│   └── ui/{api_client.py, app.py, pages/}   # httpx only; zero duckdb/ml imports
└── tests/
    ├── unit/                        # offline pure-function & contract tests (<10 s)
    ├── integration/                 # sample DuckDB, FastAPI httpx ASGI, FastMCP in-memory client
    ├── evals/                       # deterministic claim-auditor suite (zero LLM cost)
    └── fixtures/                    # synthetic panels (deterministic, license-free)
```

---

## 3. Core Component Designs

### 3.0 Shared Service Layer (`services/`, ADR-019)
Every capability is implemented **once** as a pure, typed function `fn(store, request) -> Result` returning a Pydantic model that already contains the provenance block and stable field names. The CLI, FastAPI routers, MCP tools and agent tools are four thin callers of the same function; the agent additionally records each result in the `ToolEvidenceLedger`. This removes the triple implementation implied by v1.2 (agent tools, MCP wrappers and REST handlers) and is what makes `evidence_ref` paths stable. Rule: no SQL or business logic in `api/`, `mcp/`, `ui/` or `cli.py`.

### 3.1 DuckDB Storage & Provenance Manager (`db/store.py`)
- Opens `popintel.duckdb` with configurable `read_only=True` for serving workers and `read_only=False` for ingestion/training CLI jobs.
- Writes `schema_meta` (`schema_version`, `dataset_version`, `ingest_mode`). Stores 384-dim `FLOAT[384]` embeddings in `document_chunks` and uses built-in `array_cosine_similarity()` (no vector DB). The `fts` extension is optional (needs network on first install); the default BM25 is in-process.
- Exposes `fetch_ml_panel(cutoff_year: int = 2023)` which hard-codes `WHERE cd.observation_type IN ('observed', 'estimated') AND cd.year <= ?` and raises `ProjectedDataForbiddenError` if a caller attempts `cutoff_year > 2023`.

### 3.2 Ingestion Adapters & Contracts (`data/`)
```python
class DataSourceAdapter(Protocol):
    source_id: str
    def fetch_raw(self, raw_dir: Path) -> list[Path]: ...
    def normalize(self, raw_paths: list[Path]) -> NormalizedBundle: ...
```
- Every raw file is hashed (`SHA-256`) and written to `data/manifests/{source_id}_{timestamp}.json`.
- **UN adapter:** DuckDB `read_csv` over `*.csv.gz` with explicit `names=[...]`, column projection and `LocTypeName` filter pushdown; assert published headers; convert thousands to persons; derive `p(x)=lx(x+1)/lx(x)` and cross-check against `px`; tag `observation_type` by year; overlay Togo count tables only. Never load a whole UN file into pandas (the ASFR file expands to several GB).
- **Sample bundle (ADR-016):** `popintel build-sample` extracts the 15 configured countries from a completed full ingest into `data/sample/popintel_sample_v1.parquet` (+ manifest with SHA-256, row counts, source release). `ingest --sample` loads it offline. Unit tests use synthetic fixtures instead, so CI never needs UN data.
- `contracts.py` runs Pandera validation before upserting into DuckDB: rejects duplicate `(iso3, year, indicator_id, variant, source_id)` keys, non-ISO-3 codes, negative populations, or World Bank aggregate codes.

### 3.3 Vectorized Leslie Matrix Simulator (`simulation/leslie.py`)
- Pure stateless NumPy engine accepting a typed `CohortState(age_0_to_100_male, age_0_to_100_female, asfr_15_to_49, survival_male, survival_female, birth_survival_male, birth_survival_female, srb, net_migration_male, net_migration_female)` and `ScenarioParams(horizon_years, tfr_target, tfr_convergence_years, migration_multiplier, annual_migration_shock, life_expectancy_delta_years, mortality_convergence_years)`; equations and conventions in `docs/TRD.md` §4. `momentum.py` runs the engine three times for the exact decomposition; `backtest.py` runs `oracle_rates` and `frozen_rates` modes.
- Performance budget: design target ~5 ms typical; binding SLO `< 20 ms` p95 (`NFR-01`); CI regression guard `< 50 ms` (slower shared runners) for a 1 country × 50-year single-age simulation on one CPU core, enabling instant slider interactivity and live agent tool calls.

### 3.4 Embargoed ML Training & Registry (`ml/train.py`)
- `EmbargoedTimeSplitter` yields `(fit, calibration, eval)` origin sets from `configs/modeling.yaml` and validates `fit_max + 5 <= calibration_min`, `calibration_max + 5 <= eval_origin` and `origin + 5 <= 2023` on every split; raises `LeakageViolationError` otherwise. MAPIE `.fit` uses fit origins, `.conformalize` uses calibration origins.
- Each training run computes a deterministic `run_id = sha256(dataset_version + split_config + model_family + hyperparams)[:12]`, serializes the fitted `Pipeline` + `MAPIE` conformal wrapper via `joblib`, computes `artifact_sha256`, writes `reports/experiments.csv`, and inserts metadata into `model_registry`.
- Artifacts are loaded strictly after SHA-256 checksum verification (`verify_artifact_hash()`).

### 3.5 AI Agent Orchestrator & Claim Auditor (`agent/`)
- Single-agent **PydanticAI** orchestrator with structured `output_type=GroundedAnswer`, configurable output mode (`tool` with `prompted` fallback) and strict tool access (`max_tool_calls_per_turn=6`). Agent tools are the service functions plus ledger recording.
- Every tool call returns a typed Pydantic payload recorded in a per-turn `ToolEvidenceLedger`.
- Before releasing the response, `NumericClaimAuditor.audit(answer, ledger)` runs Stage A (every `key_figures[i].evidence_ref` resolves to the same value in the ledger) and Stage B (every numeric token in `answer.direct_answer` matches a verified figure at its printed precision), checks forbidden causal phrases, and either marks `audit_status="verified"`, runs 1 targeted repair pass, or fails closed (`audit_status="abstained"`).

### 3.6 Dual FastAPI + FastMCP Gateway (`api/app.py` & `mcp/server.py`)
- `mcp = FastMCP("popintel-mcp")` defines 7 focused, LLM-ergonomic tools delegating directly to the same service functions used by FastAPI routes.
- Mount FastMCP 4.x using its built-in `combine_lifespans` utility (verified against FastMCP 4.2.7 docs):
  ```python
  from fastmcp.utilities.lifespan import combine_lifespans
  mcp_app = mcp.http_app(path="/")
  app = FastAPI(lifespan=combine_lifespans(app_lifespan, mcp_app.lifespan))
  app.mount("/mcp", mcp_app)  # Serves Streamable HTTP MCP at /mcp (NOT /mcp/mcp)
  ```
  Both REST (`/v1/...`) and MCP share the exact same read-only DuckDB pool and SHA-256-verified model bundle.
- Standalone `popintel mcp` launches the exact same `mcp` instance over `stdio` transport for Claude Desktop, Cursor, and Gemini CLI.

### 3.7 Thin UI Separation (`ui/`)
- `src/popintel/ui/api_client.py` is the sole external interface for Streamlit pages.
- Automated unit test (`tests/unit/test_ui_decoupling.py`) inspects AST imports across `src/popintel/ui/` and fails CI if `duckdb`, `sklearn`, `xgboost`, `lightgbm`, or `popintel.db` is ever imported directly by the UI.

---

## 4. Deployment Design

- **Local Development & Contributor Quickstart:** `pip install -e ".[all]"` + `popintel ingest --sample` + `popintel serve` + `make ui`. Zero containers, zero external services.
- **Single-Host Production / Demo (`docker-compose.yml`, Phase 6):**
  - Service `api`: Python 3.12-slim running Uvicorn (`FastAPI` + `/mcp`) with read-only mount to `/data/popintel.duckdb` and `/artifacts`.
  - Service `ui`: Python 3.12-slim running Streamlit pointing at `http://api:8000`.
  - Optional local Ollama sidecar or host gateway (`host.docker.internal:11434`) for zero-cost AI Q&A.
