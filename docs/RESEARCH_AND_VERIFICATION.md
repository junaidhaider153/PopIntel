# Research & Verification Record

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Rule:** a claim is "verified" only if it was executed or read from an authoritative page on this date.

## 1. Verified by Execution (clean Python 3.12 environment)
| Claim | Result |
| :--- | :--- |
| Dependency set resolves together | `uv pip compile` succeeded: base 32 packages; with all extras 145 (v1.2 layout: ~380 incl. MLflow). Resolved: duckdb 2.0.1, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, mapie 1.6.0, shap 0.54.1, fastmcp 4.2.8, pydantic-ai-slim 2.80.0, fastapi 0.167.0, streamlit 1.68.0 |
| MAPIE v1 API | `SplitConformalRegressor(..., confidence_level=[0.8, 0.9], prefit=False)` → `.fit` → `.conformalize` → `.predict_interval` returns shape `(n, 2, 2)`; synthetic coverage 0.81 / 0.91 |
| `sklearn.cluster.HDBSCAN` | Works |
| `import pandera.pandas as pa` | Works (top-level import also present) |
| PydanticAI 2.x | `Agent(..., output_type=...)` works; `result_type=` raises `TypeError`; `ToolOutput`, `NativeOutput`, `PromptedOutput` importable; `OllamaProvider` importable |
| FastMCP 4.x | `mcp.http_app(path="/")` + `combine_lifespans` + `app.mount("/mcp", ...)` constructs; in-memory `Client(mcp)` lists tools |
| DuckDB array cosine | `array_cosine_similarity` works on `FLOAT[n]` |
| DuckDB FTS offline | `INSTALL fts` **fails without network** → in-process BM25 default |
| DuckDB case collision | Columns `lx` and `Lx` → auto-detect renames second to `Lx_1` → explicit `names=[...]` required |
| `schema.sql` | Executes; enum guard, `trained_cutoff_year` guard, duplicate-key guard and `v_ml_observed_panel` exclusions behave as documented (`tests/unit/test_schema.py`) |
| Scaffold gates | v1.2: `ruff check` failed (3 x E501) and format check failed; v1.3: ruff, mypy, pytest all green |

## 2. Verified From Authoritative Pages
| Topic | Source | Finding |
| :--- | :--- | :--- |
| Antigravity rules | antigravity.google/docs/rules | `AGENTS.md` always-on; `.agents/rules/*.md` flat; triggers `always_on/manual/model_decision/glob`; 24 KB per file, 20k-token always-on budget |
| Antigravity workflows → skills | antigravity.google/docs/migration/workflows-to-skills | Workflows not indexed after 1 Nov 2026; skills at `.agents/skills/<name>/SKILL.md`, invoked `/<name>` |
| Antigravity slash commands | antigravity.google/docs/slash-commands | `/plan`, `/grill-me`, `/diff`, `/permissions`, `/usage` exist |
| UN WPP 2024 files | UN release note rev.1 (19 Jan 2026) and file listings | Eleven `*_Medium_Update.csv` files incl. `Fertility_by_Age1` and `Fertility_by_Age5`; gzipped CSVs with BOM; life tables have 29 columns incl. `lx` and `Lx`; Jan-1 projection file reaches `Time = 2101`; official variants `Instant replacement zero migration`, `Momentum`, `Zero migration`, `Constant fertility`, `No change` exist; ISO2 `NA` = Namibia; next revision 11 July 2027 |
| WCDE | IIASA / Zenodo | Versioned records (V14 → V15 in 2026); projections from base year 2020 |
| Licences | PyPI metadata | PyMuPDF AGPL-3.0/commercial; pypdf BSD-3; others permissive; `popintel` name free on PyPI |

## 3. Correction of v1.2
v1.2 stated that `WPP2024_Fertility_by_Age1_Medium_Update.csv` was a "phantom file". The UN release note lists it. The conclusion (do not overlay ASFR rates) stands; the explanation is corrected in `configs/sources.yaml`, `docs/TRD.md` and `docs/DATA_GOVERNANCE_AND_LINEAGE.md`.

## 4. Not Re-Verified (Do at First Use)
- World Bank API v2 live behaviour and indicator coverage (no sandbox access): Phase 1 live probe.
- Exact UN Demographic Indicators column names beyond those listed: header assertions at first full ingest.
- WCDE DOI and file layout: v0.2.0.
- Ollama model tags and tool-calling reliability: Phase 4 spike.
- Streamlit rendering of the simulator: Slice 2 manual check.
