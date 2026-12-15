# AI Agent Architecture & Documentation — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Orchestrator:** PydanticAI (`>=2.0`) | **Protocol:** FastMCP (`>=4.2`)

---

## 1. Design Philosophy: Why Single Typed Orchestrator + Deterministic Tools

PopIntel deliberately avoids complex multi-agent swarms or opaque LangChain wrappers. Demographic question answering requires **high numerical precision, low latency, strict type validation, and deterministic auditability**, not open-ended agent chatter:
1. **PydanticAI over LangGraph/LangChain:** Native runtime-validated Pydantic output schemas (`output_type=GroundedAnswer`), FastAPI-like developer ergonomics, minimal prompt token overhead, and first-class model-agnostic routing (local **Ollama** default + **Gemini / OpenAI / Anthropic** via `.env`).
2. **Strict Numeric vs. Unstructured Channel Separation:**
   - **Structured Channel (DuckDB SQL + Pure Python Engines):** Answers every quantitative question (population totals, growth rates, comparisons, cohort projections, ML predictions, grouped SHAP, demographic twins).
   - **Unstructured Channel (DuckDB Hybrid RAG):** Answers methodology, indicator definition, and caveat questions from indexed PDFs (UN WPP 2024 Methodology Report, World Bank metadata glossaries).
3. **Fail-Closed Verification:** The LLM is treated as an untrusted narrator whose output MUST pass the deterministic **Numeric Claim Auditor** before reaching the user.

---

## 2. Deterministic Tool Catalog (`src/popintel/agent/tools.py`)

Every tool is a **service-layer function** (`docs/TDD.md` §3.0) wrapped only to validate inputs (Pydantic v2) and append its typed result to the turn's immutable `ToolEvidenceLedger` under a `tool_trace_id`. Payloads carry stable JSON paths (e.g. `rows[1].population_total`) and **pre-computed** differences, ratios and shares, so the model never does arithmetic in-token and every figure is addressable by `evidence_ref`.

| Tool Name | Input Schema | Output Payload | Backing Engine |
| :--- | :--- | :--- | :--- |
| `get_country_profile` | `iso3: str`, `year: int \| None` | Latest observed indicators, age shares, dependency ratio, source provenance | `db/queries.py` |
| `compare_countries` | `iso3_list: list[str]`, `start_year: int`, `end_year: int` | Side-by-side % growth, absolute change, natural increase vs. migration, crude-rate caveats | `analytics/comparisons.py` |
| `decompose_demographic_momentum` | `iso3: str`, `horizon_years: int = 30` | Natural increase, net migration, locked-in age momentum (`TFR=2.1, M=0`), dividend window | `simulation/momentum.py` |
| `run_cohort_simulation` | `iso3: str`, `horizon_years: int`, `tfr_target: float`, `annual_migration_shock: float = 0.0` | Trajectory table (`total_pop`, `median_age`, `dependency_ratio`, `working_age_share`) + assumptions | `simulation/leslie.py` |
| `predict_5y_growth` | `iso3: str`, `origin_year: int <= 2018` | Point estimate, 80%/90% MAPIE conformal intervals, persistence comparison, grouped SHAP | `ml/train.py` + `ml/explain.py` |
| `find_demographic_twins` | `iso3: str`, `reference_year: int = 2023`, `top_k: int = 3` | Top-k historical 20-year trajectory twins + what happened in their subsequent 20 years | `ml/clustering.py` |
| `search_methodology_docs` | `query: str`, `top_k: int = 5` | Hybrid RRF-ranked methodology passages with `doc_id`, `title`, `page_number`, `source_url` | `rag/retriever.py` |

---

## 3. Hybrid Methodology RAG Pipeline (`src/popintel/rag/`)

Pure dense vector search frequently misses exact UN/World Bank codes (`SP.DYN.TFRT.IN`, `LocTypeName`), while pure keyword search misses conceptual synonyms (*"age-structure inertia"* vs. *"demographic momentum"*). PopIntel combines both inside DuckDB with zero separate vector DB daemon:
1. **Ingestion (`indexer.py`):** `pypdf` (BSD-3; AGPL PDF libraries are excluded, ADR-021) extracts text page-by-page -> recursive character chunking (`1000` chars, `150` char overlap) -> **FastEmbed** (`TextEmbedding(model_name="BAAI/bge-small-en-v1.5")`, ONNX Runtime, CPU-only, 384 dims, verified on `0.9.1`) computes normalized embeddings -> upserts into `documents` & `document_chunks` -> optionally builds a DuckDB FTS index (`INSTALL AND LOAD fts; PRAGMA create_fts_index(...)`, needs network on first install; failed offline in verification).
2. **Retrieval (`retriever.py`):**
   - Branch A (Lexical): **in-process BM25 by default** (about 40 lines, no extension, works offline/CI) returns top-8 chunks; `duckdb_fts` (`match_bm25`, `WHERE score IS NOT NULL`) is an optional backend.
   - Branch B (Semantic): DuckDB built-in `array_cosine_similarity(embedding, ?::FLOAT[384])` returns top-8 chunks.
   - Retrieved chunks are **untrusted data**: never executed as instructions, never allowed to introduce numbers (numbers still come only from tools). CI uses a deterministic hashing embedder; the real model is exercised only in `needs_data` tests.
   - Fusion: Reciprocal Rank Fusion ($\text{RRF}(d) = \frac{1}{60 + r_{\text{bm25}}} + \frac{1}{60 + r_{\text{vec}}}$) returns top-5 cited passages.

---

## 4. Structured Output Schema (`GroundedAnswer`)

```python
class VerifiedFigure(BaseModel):
    label: str
    value: float
    unit: str
    country_iso3: str | None = None
    year_or_range: str
    observation_type: Literal["observed", "estimated", "projected", "derived", "simulated"]
    source_id: str
    evidence_ref: EvidenceRef   # binds this figure to one value in the turn's ledger

class EvidenceRef(BaseModel):
    tool_trace_id: str
    json_path: str              # e.g. "rows[1].population_total"

class MethodologyCitation(BaseModel):
    doc_id: str
    title: str
    page_number: int | None
    excerpt: str

class GroundedAnswer(BaseModel):
    direct_answer: str
    key_figures: list[VerifiedFigure]
    methodology_citations: list[MethodologyCitation]
    assumptions: list[str]
    limitations: list[str]
    audit_status: Literal["verified", "repaired_verified", "abstained"]
    audit_notes: list[str] = []
    tool_trace_ids: list[str]
```

---

## 5. Deterministic Numeric Claim Auditor (`src/popintel/agent/auditor.py`)

Runs unconditionally on every agent output before returning to FastAPI/FastMCP:
1. **Stage A — Evidence binding (ADR-020):** for each `key_figures[i]`, resolve `evidence_ref` in the current turn's ledger and require the identical value (relative difference `<= 1e-9`). A missing trace, bad path, tampered value, or a figure whose country/year label disagrees with the ledger row fails. This catches the "correct number attached to the wrong country or year" error that number-bag matching cannot.
2. **Stage B — Prose numbers:** extract integers, decimals, percentages, million/billion shorthand and 4-digit years from `direct_answer`. Each token must equal a verified `key_figure`, a tool-call input (`horizon_years=30`), a number in the user's question, or an allow-listed enumeration (a tested constant, never LLM-supplied) **after rounding to the precision it was printed with** (`240.5M` matches `240,485,658`; `241M` does not). Tolerance (`1.5%` relative / `0.05` absolute, `configs/agent.yaml`) applies only when the token is preceded by an approximate qualifier ("about", "roughly", ...). Years must appear in the ledger or the question.
3. **Causal Phrasing Guard:** Case-insensitive regex scan against `forbid_causal_phrases_without_design` (`"proves that"`, `"directly caused"`, `"is the sole cause of"`).
4. **Provenance Check:** Confirms non-empty `key_figures` (when numeric claims exist) and explicit `observation_type` labeling whenever `year >= 2024` is mentioned.
5. **Fail-Closed Policy:**
   - **Pass:** Return with `audit_status = "verified"`.
   - **Violation:** Run at most **1 targeted repair call** supplying the exact list of mismatched numbers/phrases.
   - **Second Failure:** Strip unverified prose, set `audit_status = "abstained"`, set `direct_answer` to a deterministic abstention notice, and return the raw verified `key_figures` table from `ToolEvidenceLedger`.

---

## 6. FastMCP Integration (`src/popintel/mcp/server.py`)

PopIntel exposes purpose-built MCP primitives (following FastMCP best practices—never blindly mirroring low-level REST routes):
- **7 MCP Tools:** Directly wrap the 7 deterministic tools in §2 with clear LLM-oriented docstrings and flat parameter types.
- **2 MCP Resources:**
  - `popintel://catalog/countries` — JSON directory of supported ISO-3 codes, names, regions, and available year ranges.
  - `popintel://catalog/indicators` — JSON registry of canonical indicator IDs, definitions, units, and upstream lineage notes.
- **Dual Transports:**
  - **Streamable HTTP:** Mounted at `/mcp` via `mcp.http_app(path="/")` + `combine_lifespans(app_lifespan, mcp_app.lifespan)` inside FastAPI (`popintel serve`).
  - **Local `stdio`:** Launched via `popintel mcp` for zero-config connection to Claude Desktop, Cursor, or Gemini CLI.

### Example Client Configuration (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "popintel": {
      "command": "popintel",
      "args": ["mcp"],
      "env": {
        "POPINTEL_DB_PATH": "/absolute/path/to/popintel/data/processed/popintel.duckdb"
      }
    }
  }
}
```

---

## 7. Provider-Agnostic LLM Routing

Configured via `.env` + `configs/agent.yaml`:
- **Default (`ollama`):** `qwen2.5:7b-instruct` (or `llama3.1:8b`) via `http://localhost:11434/v1` — zero API cost, full data privacy.
- **Cloud Drop-ins (`gemini`, `openai`, `anthropic`):** Switch solely by setting `POPINTEL_LLM_PROVIDER` and the corresponding API key in `.env`. Zero code changes required.

---

## 8. Honest Limits & Provider Guidance

- **What the auditor cannot verify:** rankings, trend words ("faster", "declining"), qualitative claims and correct *interpretation*. Keep prose short, push numbers into `key_figures`, and have tools return the comparison already computed. v0.2.0 may add claim-level entailment checks.
- **Local models:** a 7-8B model on CPU can need minutes for a multi-tool turn and may not follow tool schemas. The Phase 4 spike (T5.3) runs 10 prompts across `tool` and `prompted` output modes and records the chosen model (`configs/agent.yaml` `spike`). For fast development iteration use a cloud provider key; correctness does not depend on the provider because the auditor is deterministic.
- **Timeouts:** per-provider budgets in `configs/agent.yaml` (Ollama 240 s, cloud 45 s); 45 s for a local 7B was unrealistic.
- **Prompt hygiene:** system prompt states that tool outputs are the only source of numbers and that retrieved text is untrusted.
