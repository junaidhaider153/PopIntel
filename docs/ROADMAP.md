# Development Roadmap — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Companion:** `docs/DEVELOPMENT_PLAN.md` (ticket-level steps, hour ranges, tiers)

> **Build order:** follow `docs/MVP_FAST_TRACK.md` (thin API + 3-screen UI pulled forward, ADR-013). Every phase ends with a mandatory **Exit Gate**; never start Phase N+1 until Phase N is green.

**Objective:** a working, demoable, scientifically rigorous MVP built by one developer. Realistic effort is **~94–127 focused hours** for v0.1.0 (≈ 5 weeks at 20 h/week, ≈ 3 weeks at 40 h/week); a credible Demo 1 exists after **37–49 h**. Ranges include ~20% for data surprises.

---

## 1. Phase-by-Phase Execution Plan

| Phase | Effort | Priority | Core deliverables | Mandatory exit gate |
| :--- | :---: | :---: | :--- | :--- |
| **Phase 1: Data Core & Accounting (UN only)** | 12–16 h | **P0** | `config.py`, DuckDB store, UN WPP adapter (DuckDB-native, explicit column names, life-table identity checks), committed 15-country sample + synthetic fixtures, Pandera contracts, accounting/comparisons, Typer CLI | `make gate` green; `popintel ingest --sample` (after T1.6 builds `data/sample/`) builds the DB + `reports/data_quality.json` |
| **Phase 2: Leslie Simulator & Momentum** | 14–18 h | **P0** | `leslie.py`, replacement TFR from `NRR=1`, exact 3-run momentum decomposition, dividend window, backtest (origins 2000/2005/2010/2013, oracle + frozen modes) | Hand-checked invariants pass; p95 < 20 ms; `reports/simulator_backtest.json` recorded |
| **Slice 2: Thin API + 3 Screens** | 10–14 h | **P0** | Service layer, 4 endpoints, Deep-Dive / Compare / Simulator pages | **Demo 1**: Swagger works; sliders redraw the pyramid |
| **Phase 3: Embargoed ML, Conformal, SHAP, Twins** | 23–30 h | **P0** | World Bank adapter (T4.0), origin-safe features, three-way embargoed splits, baselines, 4 models, RelMAE + bootstrap CI, MAPIE v1 on a calibration window, sealed fold-3 holdout (tuning on folds 1–2 only), grouped SHAP, clustering + twins | `ingest --full` done; zero leakage assertions fail; honest `reports/ml_benchmark.md` |
| **Phase 4: Agent, Auditor & RAG** | 16–22 h | **P0** | Evidence-bound auditor (built first), provider spike, orchestrator, `/v1/ask`, pypdf + in-process BM25 + vector RRF | `make test-eval` passes 30+ adversarial cases, 0 unverified numeric leaks |
| **Phase 5: MCP & Hardening** | 10–14 h | **P0** | FastMCP 7 tools + 2 resources (stdio + `/mcp`), integration tests, screen polish, latency/security/coverage | `make test` green; live MCP tool call; all 7 screens work |
| **Phase 6: Release v0.1.0** | 8–12 h | **P1** | Model/Data cards from measured outputs, Docker, clean-room verification, tag | Definition of Done (§5) met |

Screens are built **in the slice that creates their endpoint** (Deep-Dive/Compare/Simulator in Slice 2; ML + Twins + Overview in Phase 3; Q&A in Phase 4), so there is no big-bang UI phase.

---

## 2. Critical Path & Parallelism

```text
Phase 1 ──► Phase 2 ──► Slice 2 (Demo 1) ──► Phase 3 ──► Phase 4 ──► Phase 5 ──► Phase 6
 (data)     (sim)        (API + UI)           (ML)        (agent)     (MCP)       (release)
Parallel: UN downloads start on Day 0; the claim auditor (T5.2) is pure Python and can be built any time after Slice 2;
          RAG (T5.5) is last in Phase 4 and can slip to v0.1.1 without blocking the agent.
```

---

## 3. Scope Cut List (If the Deadline Compresses)

Cut **strictly in this order** (never compromise data governance, embargo splits, baselines, or claim auditing):
1. **Already deferred to v0.2.0 (ADR-015):** multi-agency disagreement (`FR-09`: WCDE/IHME adapters), standalone classifiers, Next.js UI.
2. **Cut first:** RAG (T5.5): the agent still answers from deterministic tools; document the gap.
3. **Cut second:** clustering + twins (T4.7) and the UN-variant cross-check (T2.6).
4. **Cut third:** Docker Compose (T7.2); keep `pip install -e ".[all]"` + Makefile.
5. **Stop at a tier:** Tier A (Demo 1) or Tier B (Science MVP) is a legitimate stopping point (`docs/DEVELOPMENT_PLAN.md` §1).
6. **Never cut:** `<=2023` cutoff guard, 5-year embargo + calibration protocol, Persistence/Momentum honest benchmark, Leslie simulator, Numeric Claim Auditor, FastAPI + FastMCP dual interface.

---

## 4. Risk Register

| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| UN column/format surprises on first full ingest | Medium | High | Header assertions, explicit `names=[...]` (DuckDB renames `Lx` to `Lx_1` silently), SHA-256 manifests, committed sample |
| ML fails to beat persistence at 5 years | High | Low (if honest) | Pre-registered secondary target; honest reporting is the product's selling point |
| Simulator oracle backtest does not track UN | Medium | High | Oracle mode isolates convention/migration-schedule errors before any forecast claim |
| Local 7–8B model unreliable or slow on CPU | High | Medium | T5.3 spike with `tool`/`prompted` output modes; cloud provider drop-in; auditor makes all providers equally safe |
| World Bank sparsity/rate limits (Phase 3) | High | Medium | Backoff, `max_missing_rate_for_feature: 0.40`, missing indicators |
| Dependency licence contamination (AGPL) | Low | High | `check_consistency.py` bans AGPL PDF dependencies; `NFR-09` |
| Scope creep into Next.js or extra models | Medium | High | `/scope-guard`; v0.2.0 backlog |

---

## 5. Definition of Done (`v0.1.0` Release)
- [x] `make check`, `make lint`, `make type`, `make test`, and `make test-eval` pass locally mirroring `.github/workflows/ci.yml` (ready for GitHub Actions push).
- [x] Fresh-clone quickstart (`popintel ingest --sample` -> `popintel serve` -> `make ui`) succeeds in `< 3 minutes` with zero paid API keys.
- [x] `reports/data_quality.json`, `reports/simulator_backtest.json`, `reports/ml_benchmark.md`, `docs/MODEL_CARD.md`, and `docs/DATA_CARD.md` contain real measured outputs (zero placeholder metrics).
- [x] All ADRs (`ADR-001`–`ADR-023`) reviewed and marked `Accepted` with empirical notes where applicable (`ADR-014` implementation deferred to `v0.2.0` per `ADR-015`).
- [x] `make cov` shows `>= 80%` on core domain packages (`81%–100%` across all core domain modules; `83%` overall); `NFR-09` licence check clean (`scripts/check_licenses.py`, `0` violations).
