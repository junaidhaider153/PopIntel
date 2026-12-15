# MVP Fast Track — Start Building Today

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Purpose:** the shortest honest path from zero to a demoable product. Requirement IDs, gates and scientific rules are unchanged; only order and packaging are optimised. Ticket-level steps: `docs/DEVELOPMENT_PLAN.md`.

---

## 1. The One Idea: Vertical Slices, Each With Its Own Screen

| Order | Slice | Contents | Effort | Demo you can show |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **Data core** (Phase 1) | UN ingestion, sample bundle, accounting, CLI (World Bank waits for Phase 3) | 12–16 h | `popintel ingest --sample`, `popintel compare PAK JPN` |
| 2 | **Simulator** (Phase 2) | Leslie engine, momentum decomposition, backtest | 14–18 h | Backtest report |
| 3 | **Thin API + 3 screens** (Slice 2) | Service layer, 4 endpoints, Deep-Dive/Compare/Simulator | 10–14 h | **Demo 1:** live what-if sliders on Pakistan's age pyramid |
| 4 | **ML benchmark** (Phase 3) | World Bank adapter, embargoed benchmark, sealed holdout, conformal, SHAP, twins + screens | 23–30 h | **Demo 2:** honest table vs. baselines |
| 5 | **Agent + auditor** (Phase 4) | Auditor first, then model, `/v1/ask`, RAG | 16–22 h | **Demo 3:** Q&A that abstains instead of hallucinating |
| 6 | **MCP + hardening + release** (Phases 5–6) | MCP, tests, cards, Docker, tag | 18–26 h | Claude Desktop calling PopIntel |

Never start slice N+1 until slice N's gate is green: `make gate` (= check + lint + type + test-fast).

> **Shorter deadline?** Stop after slice 3 (Demo 1) or slice 4 (Tier B) and present the documentation plus the honest benchmark. See `docs/ROADMAP.md` §3.

---

## 2. Decide Two Things Yourself (5 minutes)
1. **Target tier (A–D) and finish date** (`docs/DEVELOPMENT_PLAN.md` §1). Write both at the top of your notes; revisit at each tier boundary.
2. **LLM for Phase 4:** local Ollama (free, slow on CPU) or a cloud key (fast; safe either way because of the claim auditor). Only affects Phase 4.

---

## 3. Day-0 Checklist (about 60–90 minutes)

```bash
unzip popintel-antigravity-v1_3_1.zip && cd popintel
python3.12 -m venv .venv && source .venv/bin/activate     # Windows: use WSL2, or .venv\Scripts\activate
pip install -e ".[dev]"                                    # base + dev only; add extras per slice (api/ui at Slice 2, ml at Phase 3, agent at Phase 4)
python scripts/check_consistency.py                        # must print CONSISTENCY CHECK PASSED
pytest tests/unit tests/integration tests/evals -q         # scaffold tests green (schema guards run against real DuckDB)
git init && git add -A && git commit -m "chore: popintel docs v1.3 baseline"
```
Then open the folder in **Google Antigravity**, confirm `AGENTS.md` and the four rules are listed under Customizations, and run **`/bootstrap`**, then **`/phase-1-data-core`** (details: `docs/ANTIGRAVITY_GUIDE.md`).

**Download the UN data now** (about 0.6 GB; `popintel ingest --full` needs it from T1.4):
```bash
python scripts/download_un_wpp.py --check    # HEAD every URL first; the URL pattern was NOT fetched during review
python scripts/download_un_wpp.py            # resumable; also extracts the Togo update CSVs
```
If a URL 404s, fix the `download` block in `configs/sources.yaml` (not the code) and re-run `--check`.

**The 15-country sample does not exist yet.** `data/sample/` is empty in this repo; the sample is *built from* the first successful full ingest (`popintel build-sample`, ticket T1.6) and then committed. Until then `popintel ingest --sample` cannot run; use `--full` (or the synthetic fixtures in tests).

---

## 4. Known Pitfalls (fixed in these docs; listed so agents do not reintroduce them)
- UN files are `.csv.gz`; mortality uses **Complete** life tables (single-year), never Abridged.
- DuckDB identifiers are case-insensitive: life-table `lx` and `Lx` collide; **always pass explicit `names=[...]`**.
- `ISO2_code == "NA"` is Namibia; key on `ISO3_code`, and never let a reader NA-coerce ISO2.
- UN publishes population in **thousands**; convert to persons at ingestion. Use **Jan-1** stocks (`TPopulation1Jan`).
- Backtest origins must satisfy `origin + 10 <= 2023` (the v1.2 origin 2015 ended in 2025).
- Conformal calibration needs its own embargoed window; never calibrate on the fitting data or on future origins.
- The Togo update zip **does** contain a Fertility file (revised birth counts); PopIntel reads ASFR *rates*, which are unchanged, so it is not overlaid.
- DuckDB life-table ageing uses **stock ratios `L(x+1)/L(x)`** with a `T100/T99` closure, never `l(x+1)/l(x)` (stationary populations drift otherwise; `tests/unit/test_life_table_conventions.py`).
- Do not tune or select on `fold_3_holdout`; it is evaluated once.
- The ML benchmark needs `--full` data; 15 countries cannot support a 5-fold country holdout.
- PydanticAI 2.x uses `output_type`; MAPIE is the v1 API; HDBSCAN comes from `sklearn.cluster`; FastMCP mounts via `http_app(path="/")` at `/mcp`.
- `pandas` is 3.x: no chained assignment, default string dtype; prefer DuckDB SQL for heavy transforms.
- DuckDB `INSTALL fts` needs network; the in-process BM25 is the default retriever.
