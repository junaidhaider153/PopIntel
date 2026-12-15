# AGENTS.md — PopIntel Engineering Constitution

Always-on rules for every AI coding agent (Google Antigravity, Claude Code, Cursor) and human contributor. No frontmatter on purpose (Antigravity loads it globally); keep it lean (24 KB per-file limit). Phase prompts live in `.agents/skills/` (invoke `/phase-1-data-core`, ...).

**PopIntel** = reusable CPU-first demographic analytics, cohort-component simulation, leakage-safe ML benchmarking, and claim-audited AI intelligence platform.

## 0. Read Order & Conflict Precedence
Read before modifying code: `AGENTS.md` -> `.agents/rules/*.md` -> `configs/*.yaml` -> phase-specific sections of `docs/TRD.md`, `docs/TDD.md`, and `docs/SRS.md`. Work **one ticket at a time** from `docs/DEVELOPMENT_PLAN.md`; present a brief plan and wait for approval before editing across multiple modules. Do not download large datasets or install packages without asking.

**Conflict Precedence (higher always wins; report any drift and fix via `make check`):**
1. `AGENTS.md` + `.agents/rules/*.md` (non-negotiable scientific, anti-leakage, grounding, and code quality rules)
2. `configs/sources.yaml`, `configs/modeling.yaml`, `configs/agent.yaml` (single executable source of truth for codes, split years, embargo gaps, thresholds, and model lists)
3. `sql/schema.sql` & `docs/TRD.md` & `docs/TDD.md` (exact contracts, schemas, formulas, module interfaces)
4. `docs/SRS.md` & `docs/PRD.md` & `docs/API_DOCUMENTATION.md` (binding requirements & API contracts)
5. `docs/ROADMAP.md`, `docs/DEVELOPMENT_PLAN.md`, `docs/ARCHITECTURE.md`, `docs/decision_log.md` (schedule, diagrams, ADRs)

## 1. Zero-Tolerance Scientific & Epistemic Rules
1. **Hard 2023 Ground-Truth Cutoff (UN WPP 2024):** UN WPP 2024 historical estimates end in **2023**; values for `year >= 2024` are official UN projections (`observation_type = 'projected'`). NEVER train, tune, or evaluate ML models using `year >= 2024` or `observation_type = 'projected'` as ground truth. Every ML query MUST filter `WHERE observation_type IN ('observed', 'estimated') AND year <= 2023`.
2. **Mandatory 5-Year Embargo Gap:** For any target predicting horizon `h = 5` years (`P(t+5) / P(t)`), fit and calibration origins MUST satisfy the three-way structure in `configs/modeling.yaml` (`fit_max + 5 <= calibration_min`, `calibration_max + 5 <= eval_origin`). Overlapping targets across train/validation/test splits is forbidden. Random row splits on country-year panels are forbidden as primary validation.
3. **World Bank Aggregate Exclusion:** World Bank API v2 mixes regional/income aggregates (`WLD`, `SSF`, `HIC`) with countries. Ingestion MUST exclude every entity where `region.id == "NA"` or `is_sovereign_entity = FALSE` from country-level ML, clustering, and ranking.
4. **Upstream Lineage Honesty:** Never present World Bank or OWID series derived from UN WPP as independent statistical corroboration. Always query `indicator_lineage` and disclose shared upstream provenance.
5. **Brutal Baselines First:** Never claim an ML model is "accurate" or "state-of-the-art" without reporting side-by-side MAE, RMSE, RelMAE (`rel_mae_vs_persistence`, with bootstrap CI), and Bias against both the **Persistence Baseline** (`Y_hat(t, t+5) = Y(t-5, t)`) and **Demographic Momentum Baseline** on identical embargoed folds. Honest reporting when simple demographic math beats XGBoost is mandatory. State that evaluation is pseudo-out-of-sample (single data vintage).
6. **Zero Causal Overreach:** Correlation, regression coefficients, and SHAP attributions describe statistical associations in the model—NEVER causal effects. Forbidden phrasing in code, UI, and LLM outputs: *"proves that"*, *"directly caused"*, *"is the sole cause of"*.
7. **Deterministic Truth Over LLM Generation:** The LLM NEVER invents numbers, computes math in-token, or queries raw unstructured text for numerical statistics. Exact figures MUST originate from DuckDB SQL or deterministic Python engines, verified by the **Numeric Claim Auditor** (`max_unverified_numeric_claims: 0`).

## 2. Compute, Runtime & Local-First Policy
- **Python 3.12** (`>=3.12,<3.14`), CPU-only execution. No PyTorch/CUDA dependencies in core or agent paths (use `fastembed` ONNX Runtime for local embeddings).
- **Zero-Daemon Core:** Embedded **DuckDB + Parquet** is the primary analytical and hybrid search engine. Do not introduce PostgreSQL, ChromaDB, Redis, Kafka, or Kubernetes into MVP or local dev setup.
- **Zero Paid API Lock-in:** Every workflow—including ingestion (`--sample`), ML benchmarking, cohort simulation, REST API, MCP server, and AI Q&A (via local Ollama)—must run locally without paid third-party API keys. Cloud LLMs (Gemini/OpenAI/Anthropic) are optional drop-in providers via `.env`.
- **Conventions:** population is stored in persons (UN thousands x 1000), stocks are Jan-1 (`TPopulation1Jan`), flows are calendar-year; read the big UN files with DuckDB and explicit column names (`lx`/`Lx` collide); join on ISO3 (ISO2 `NA` is Namibia).
- **Licences:** permissive dependencies only (no AGPL/GPL: use `pypdf`, never PyMuPDF). Never commit datasets or weights, **except** `data/sample/` (<= 15 MB, manifest with SHA-256) and tiny synthetic fixtures.
- **Secrets Hygiene:** Never commit `.env`, API keys, or bearer tokens. Never log raw prompts containing secrets.

## 3. Engineering Standards
- **Library-First Architecture:** All domain logic lives in `src/popintel/`. FastAPI (`api/`), FastMCP (`mcp/`), CLI (`cli.py`), and Streamlit (`ui/`) are thin adapters calling the shared typed `services/` layer (one implementation per capability). Zero business logic or SQL queries inside Streamlit UI files.
- **Strict Typing & Linting:** `mypy --strict src` and `ruff check src tests scripts` must pass before any phase exit gate.
- **Config-Driven:** Never hardcode split years, indicator codes, or growth thresholds in Python; load via `popintel.config` from `configs/*.yaml`.
- **Consistency Gate:** Run `python scripts/check_consistency.py` whenever editing configs, `pyproject.toml`, `sql/schema.sql`, or docs.
