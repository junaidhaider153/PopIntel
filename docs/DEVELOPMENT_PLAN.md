# Development Plan — PopIntel (Solo Developer, Antigravity-Driven)

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Audience:** one developer pairing with Antigravity. Phase gates and scientific rules are unchanged from `docs/ROADMAP.md`; this file adds ticket-level steps, honest hour ranges, and stop points.

> **How to use:** work tickets top to bottom. Each phase has an Antigravity skill (`/phase-1-data-core`, ...) that already contains the prompt, the files to read, and the exit gate. Commit after every green gate. Never start the next phase on a red gate.

---

## 1. Delivery Tiers (Where You Can Stop and Still Have a Product)

| Tier | Contents | Cumulative hours | Weeks at 20 h/wk | at 30 h/wk | at 40 h/wk | What you can show |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A — Demo 1** | Day 0, Phase 1 (UN only), Phase 2, Slice 2 | 37–49 | 1.9–2.5 | 1.2–1.6 | 0.9–1.2 | Live what-if sliders on a real age pyramid, comparisons, API + Swagger |
| **B — Science MVP** | + Phase 3 (incl. World Bank adapter) | 60–79 | 3.0–4.0 | 2.0–2.6 | 1.5–2.0 | Honest leakage-safe benchmark vs. baselines, conformal bands, grouped SHAP, twins |
| **C — AI MVP** | + Phase 4, Phase 5 | 86–115 | 4.3–5.8 | 2.9–3.8 | 2.2–2.9 | Grounded Q&A that abstains instead of hallucinating, MCP in Claude Desktop |
| **D — Release v0.1.0** | + Phase 6 | 94–127 | 4.7–6.4 | 3.1–4.2 | 2.4–3.2 | Model/Data cards, Docker, clean-room CI, tag |

Hour ranges assume AI-assisted coding and include ~20% for data surprises (UN files are large and column details are only verified at first ingest). If the deadline is shorter than Tier C, stop at Tier B and ship the docs plus the benchmark; never cut the items in `docs/ROADMAP.md` §3 "Never cut".

---

## 2. Priority Legend

**P0** = on the critical path of the tier. **P1** = should be done in its phase; skip only under deadline pressure. **P2** = stretch / v0.2.0. Ticket IDs are stable; `docs/SRS.md` §3 maps each requirement to a ticket.

---

## 3. Tickets

### Day 0 — Environment (1 h)
| Ticket | Pri | Work | Done when |
| :--- | :---: | :--- | :--- |
| **T0.1** | P0 | Create venv (`uv venv` or `python3.12 -m venv`), `pip install -e ".[dev]"`, `git init`, commit baseline. Open the folder in Antigravity; confirm `AGENTS.md` and the 4 rules appear under Customizations. Run `/bootstrap`. Covers `NFR-05`, `NFR-09`. | `make gate` green; skills `/phase-*` visible |
| **T0.2** | P0 | `python scripts/download_un_wpp.py --check` (HEAD every URL; fix `configs/sources.yaml` `download` if one 404s), then run it without flags in the background (about 0.6 GB, resumable). Needed from T1.4 on. | Files in `data/raw/un_wpp_2024/` |
| **T0.3** | P1 | Pick your target tier (A–D), a finish date, and local Ollama vs. a cloud key for Phase 4 (`docs/MVP_FAST_TRACK.md` §2). | Three lines at the top of your notes |

### Phase 1 — Data Core, UN Only (12–16 h) · skill `/phase-1-data-core`
The three Demo 1 screens use only UN data, so the World Bank adapter was moved to Phase 3 (T4.0). `T1.5` is intentionally unused.
| Ticket | Pri | Work (requirement IDs) | Acceptance |
| :--- | :---: | :--- | :--- |
| **T1.1** | P0 | `config.py`: typed loader for `configs/*.yaml` + `.env`. | Loads all 3 configs; invalid config raises |
| **T1.2** | P0 | `db/store.py`: bootstrap `sql/schema.sql`, read-only mode for serving, `fetch_ml_panel` guard, `schema_meta` (`DATA-05`). | `ProjectedDataForbiddenError` on `cutoff_year > 2023` |
| **T1.3** | P0 | `data/contracts.py` Pandera (`import pandera.pandas as pa`) (`DATA-04`). | Negative pop, bad ISO3, duplicate keys, zero-imputed NaN rejected |
| **T1.4** | P0 | `un_wpp.py`: DuckDB-native `read_csv` with explicit `names=[...]`, filter `LocTypeName='Country/Area'`, kD->persons, Jan-1 stocks, Togo overlay on count tables only, header assertions, SHA-256 manifest (`DATA-01`, `DATA-05`, `DATA-08`, `NFR-08`). Record peak RAM + wall time. | Life-table identities `Tx(x)-Tx(x+1)==Lx(x)` and `ex(0)==Tx(0)/lx(0)` hold (1e-6); Pakistan 2023 pyramid sums to indicator total |
| **T1.6** | P0 | `sample_builder.py` + `popintel build-sample` (run once after the first full UN ingest, then **commit** `data/sample/`; it is empty until then, so `ingest --sample` only works after this ticket) + `--sample` loader + synthetic fixtures (`DATA-03`). v1 is UN-only; rebuilt after T4.0. | `data/sample/` <= 15 MB; `ingest --sample` < 60 s offline |
| **T1.7** | P0 | `analytics/accounting.py`, `comparisons.py`: identity (check years <= 2022), growth, dependency ratios, % vs absolute (`FEAT-01`, `FEAT-02`). | Hand-checked 1000 -> 1015 example |
| **T1.8** | P0 | Typer CLI `ingest`, `quality-report`, `compare`, `build-sample`; `reports/data_quality.json` (`DATA-06`). | `popintel compare PAK JPN --start 2000 --end 2023` prints both % and absolute |

**Gate:** `make gate` + `popintel ingest --sample` + data-quality report.

### Phase 2 — Cohort Simulator (14–18 h) · skill `/phase-2-simulator`
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T2.1** | P0 | `leslie.py` core step per `docs/TRD.md` §4 (Jan-1 convention, births from mid-year exposure, open age 100+) (`FORE-01`). | Stationary invariance, zero-fertility decay, migration conservation, toy 3-age hand check |
| **T2.2** | P0 | TFR linear path, mortality hazard-scale shift (bisection), country SRB, migration schedule split (`FORE-01`). | Bounds from `configs/modeling.yaml` enforced; assumptions echoed |
| **T2.3** | P0 | `momentum.py`: country-specific replacement TFR (`NRR=1`), 3-run exact decomposition, dividend window (`FORE-02`, `FORE-03`). | Three terms sum to `P_B - P0` within 1e-6 |
| **T2.4** | P0 | `backtest.py`: origins 2000/2005/2010/2013, modes `oracle_rates` and `frozen_rates` (`FORE-04`). | `reports/simulator_backtest.json`; oracle tripwire evaluated and recorded |
| **T2.5** | P0 | Latency benchmark, p95 < 20 ms (CI guard 50 ms) (`NFR-01`); CLI `simulate`, `backtest-sim`. | Test + number recorded in the report |
| **T2.6** | P2 | UN variant cross-check: `Instant replacement zero migration`, `Momentum` (`FORE-06`). | Deviation table in the backtest report |

### Slice 2 — Thin API + 3 Screens (10–14 h) · skill `/slice-2-api-ui` → **Demo 1**
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T3.1** | P0 | `services/` + `models.py` (profile, compare, simulate) returning provenance envelopes (`API-01`). | CLI and API call the same functions |
| **T3.2** | P0 | `api/app.py`: `GET /health`, `/v1/countries/{iso3}`, `POST /v1/compare`, `POST /v1/simulate/cohort`, typed errors (`API-01`). | Swagger works; 404/422 envelopes tested |
| **T3.3** | P0 | `ui/api_client.py` + pages Deep-Dive, Compare, Simulator per `docs/UI_SPEC.md` (`UI-01`, `UI-02`). | Sliders redraw the pyramid; estimated vs projected visually distinct |
| **T3.4** | P1 | `popintel demo` (API + UI together), `test_ui_decoupling.py`. | One command starts both |

### Phase 3 — Leakage-Safe ML (23–30 h) · skill `/phase-3-ml-benchmark` → **Tier B**
Requires `popintel ingest --full` plus `pip install -e ".[ml,dev]"`.
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T4.0** | P0 | `world_bank.py`: async httpx v2, aggregate exclusion via `/country` metadata, backoff, lineage rows, WB Pandera contract; live probe of aggregate filter and indicator coverage; extend `reports/data_quality.json`; **rebuild and re-commit `data/sample/`** with WB included (`DATA-02`). | Mock payload with WLD/SSF/HIC yields 0 aggregates; live probe passes; sample rebuilt |
| **T4.1** | P0 | `features/builder.py`: origin-safe lags/rolling, 2023 guard, VIF audit (`FEAT-03`, `FEAT-04`). | Mutating `t+1` leaves row `t` identical |
| **T4.2** | P0 | `ml/splits.py`: three-way embargoed folds from config + country GroupKFold (`MODEL-01`). | Assertions for outer embargo, inner embargo, no future calibration |
| **T4.3** | P0 | `ml/baselines.py`: persistence + frozen-rate momentum from Phase 2 (`MODEL-02`). | Identical folds as models |
| **T4.4** | P0 | `ml/train.py`: Ridge/RF/LightGBM/XGBoost, metrics, `rel_mae_vs_persistence`, bootstrap CI, worst-error table, `reports/experiments.csv`, registry + SHA-256 (`MODEL-02`, `MODEL-06`). | Reproducible run id; artifact verified before load |
| **T4.5** | P0 | MAPIE v1 conformal on the calibration window; derived growth classes (`MODEL-03`, `MODEL-04`). | Synthetic coverage test in [0.84, 0.96] |
| **T4.6** | P0 | `ml/explain.py`: grouped TreeSHAP on best tree model (`XAI-01`). | Additivity within 1e-4 |
| **T4.7** | P1 | `ml/clustering.py`: HDBSCAN/GMM/KMeans + twin finder (`MODEL-05`). | Twins exclude own country; outcomes <= 2023 |
| **T4.8** | P1 | Endpoints + screens: ML Benchmarks & SHAP, Twins, Global Overview (`UI-01`). | Screens render from API only |
| **T4.9** | P0 | `reports/ml_benchmark.md` (honest, includes worst errors, vintage caveat). | No claim beyond measured numbers |

### Phase 4 — Agent + Auditor (16–22 h) · skill `/phase-4-agent-auditor`
Order matters: **auditor first** (offline, deterministic), model last.
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T5.1** | P0 | Agent tools = service functions + ledger recording; payloads with stable JSON paths (`AGENT-05`, `AGENT-02`). | Each tool result addressable by `tool_trace_id` + path |
| **T5.2** | P0 | `agent/auditor.py` two-stage check + 30+ adversarial evals (`AGENT-03`, `NFR-03`). | 100% catch rate; valid rounded answers pass |
| **T5.3** | P0 | 10-prompt provider spike; record model + output mode (`AGENT-04`). | >= 90% schema-valid, else switch model/provider |
| **T5.4** | P0 | `orchestrator.py` + `/v1/ask` + Q&A screen (`AGENT-02`). | Abstains instead of hallucinating, live |
| **T5.5** | P1 | RAG: pypdf indexer, in-process BM25, cosine, RRF, stub embedder in CI (`AGENT-01`). | Methodology questions return cited chunks |

### Phase 5 — MCP + Hardening (10–14 h) · skill `/phase-5-mcp-hardening`
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T6.1** | P0 | `mcp/server.py`: 7 tools + 2 resources, stdio + mounted at `/mcp` (`API-02`). | Claude Desktop calls a tool |
| **T6.2** | P0 | API + MCP integration tests (httpx ASGI, FastMCP in-memory client). | Same payloads as REST |
| **T6.3** | P1 | Remaining screens polish and provenance badges (`UI-01`, `UI-02`). | All 7 screens pass `docs/UI_SPEC.md` checklist |
| **T6.4** | P0 | Latency (`NFR-02`), bounds/CORS/parameterization (`NFR-06`), coverage >= 80% (`NFR-07`). | `make cov` |

### Phase 6 — Release (8–12 h) · skill `/phase-6-release`
| Ticket | Pri | Work | Acceptance |
| :--- | :---: | :--- | :--- |
| **T7.1** | P0 | `docs/MODEL_CARD.md`, `docs/DATA_CARD.md` from `docs/templates/` using measured outputs only. | Zero placeholder numbers |
| **T7.2** | P1 | `Dockerfile`, `docker-compose.yml` (API + UI, embedded DuckDB). | `docker compose up` serves UI |
| **T7.3** | P0 | CI green with unit + integration + eval; clean-room fresh-clone run `< 3 min` (`NFR-04`); tag `v0.1.0`. | Definition of Done in `docs/ROADMAP.md` §5 |

### v0.2.0 Backlog (P2)
| Ticket | Work |
| :--- | :--- |
| **T8.1** | Multi-agency disagreement: `wcde.py` (pin Zenodo version + md5), optional local `ihme.py`, `/v1/forecast/disagreement/{iso3}` (`DATA-07`, `FORE-05`). |
| **T8.2** | Standalone classifiers; momentum-baseline-as-feature ablation; archived WPP vintages for true real-time evaluation. |
| **T8.3** | Next.js UI against the frozen OpenAPI contract; auth on `/mcp` before any public hosting. |

---

## 4. Daily Rhythm (Works Well With Antigravity)

1. Pick **one ticket**. Run `/plan` (or the phase skill) and read the plan before approving; reject plans that touch more than the ticket's files.
2. Let the agent implement with tests first for pure functions (accounting, Leslie, splitter, auditor).
3. Run `make gate`. If red, paste the failure back; do not widen scope.
4. Review the diff (`/diff`), commit with the ticket ID, move on.
5. End of day: update the ticket table status in your notes and run `/docs-sync` if you changed a config, schema or contract.

## 5. Risks Specific to a Solo Build

| Risk | Mitigation |
| :--- | :--- |
| Data surprises eat Phase 1 | T1.4 is time-boxed; World Bank risk is isolated in Phase 3 (T4.0); header assertions fail fast; sample bundle is built the first time the full ingest succeeds |
| Perfecting the simulator | Backtest tripwire is a gate, not a target; stop when oracle mode tracks UN and frozen-rate error is reported honestly |
| Local LLM too slow/unreliable | T5.3 spike decides early; cloud provider is a one-line `.env` change and safe because of the auditor |
| Scope creep | `/scope-guard`; anything not in a ticket goes to the v0.2.0 backlog |
| Agent quota exhaustion | Small tickets, skills load on demand, keep `AGENTS.md` lean, check `/usage` |
