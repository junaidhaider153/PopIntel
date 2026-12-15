# Testing & Verification Strategy — PopIntel

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Runner:** `pytest` (`>=8.3`) | **Target Coverage:** `>= 80%` on core domain packages

---

## 1. Testing Pyramid & Pytest Markers

| Layer | Directory | Pytest Marker | Runtime Budget | Dependencies |
| :--- | :--- | :--- | :---: | :--- |
| **Static & Drift Gates** | `scripts/check_consistency.py` + `tests/unit/test_schema.py` | Always in CI | `< 5 s` | PyYAML, DuckDB (schema guards execute against a real in-memory DB) |
| **Unit & Contract Tests** | `tests/unit/` | Default (`test-fast`) | `< 10 s` | In-memory DuckDB / synthetic DataFrames (zero network, zero LLM) |
| **Claim Auditor Evals** | `tests/evals/` | `@pytest.mark.eval` | `< 10 s` | Deterministic mock tool ledgers + adversarial drafts (zero LLM cost) |
| **Integration Tests** | `tests/integration/` | Default / `@pytest.mark.slow` | `< 30 s` | Sample 15-country DuckDB, `httpx.AsyncClient` FastAPI, FastMCP in-memory client |
| **Full Data & Live LLM** | `tests/integration/` | `@pytest.mark.needs_data`, `@pytest.mark.needs_llm` | Manual / Nightly | Downloaded UN WPP CSVs or live Ollama/Gemini credentials |

---

## 2. Mandatory Test Suites & Exact Assertions

### 2.1 Repo Consistency & Architecture Guard Tests (`tests/unit/test_repo_scaffold.py` & `test_ui_decoupling.py`)
- Executes `scripts/check_consistency.py` verifying Python version alignment (`.python-version`, `pyproject.toml`, `README.md`, `TRD.md`), cutoff year (`2023`), embargo gap (`5`), and contiguous ADR numbering.
- AST import inspection across `src/popintel/ui/`: **FAILS** if any UI module imports `duckdb`, `sklearn`, `xgboost`, `lightgbm`, `shap`, or `popintel.db`.

### 2.2 Data Contracts & Governance (`tests/unit/test_data_contracts.py`)
- **Aggregate Rejection Test:** Feeds mock World Bank API payload containing `WLD`, `SSF`, `HIC` (`region.id == "NA"`) alongside `PAK` and `JPN`; asserts `0` aggregates survive normalization.
- **Observation Type Guard:** Feeds UN WPP rows for years `2022, 2023, 2024, 2025`; asserts `<= 2023` tagged `'estimated'` and `>= 2024` tagged `'projected'`.
- **Missingness Integrity:** Asserts missing values remain `NULL`/`NaN` (never converted to `0.0`).
- **Lineage Tracking:** Asserts World Bank `SP.POP.TOTL` writes a `derived_from -> un_wpp_2024` row in `indicator_lineage`.

### 2.3 Demographic Accounting & Leslie Simulator Math (`tests/unit/test_accounting.py`, `test_leslie.py`)
- **Hand-Checked Accounting:** $P(t-1)=1000, B=30, D=10, NM=-5, A=0 \implies P(t)=1015$, annual growth $= 1.5\%$, absolute change $= +15$.
- **Toy Model Golden Test:** a 3-age, 2-sex hand-computed example (survival, ASFR, SRB, migration) reproduced to 1e-9 before any real-data test.
- **Momentum Decomposition Sums:** the three terms add exactly to `P_B - P0` within 1e-6; replacement TFR from `NRR = 1` gives a stationary population in the no-migration constant-mortality limit.
- **Backtest Origin Guard:** every configured `origin + horizon <= 2023`; oracle-mode tripwire evaluated.
- **Mortality Shift:** bisection hits `delta` e0 within 0.01 years; `k` stays in `[0.2, 3]`.
- **Life-Table Stationary Test (catches convention bugs, ADR-023):** start from the stationary stock $L_x$ (open group $T_{100}$), inject births $\ell_0 \cdot S_{\text{birth}}$ each year, age with the engine for 30 steps: every age, the total and the 65+ share must be unchanged to `1e-9` on a synthetic Gompertz-Makeham table (`tests/fixtures/life_table.py`, spec in `tests/unit/test_life_table_conventions.py`) and to `1e-6` on real country life tables (`needs_data`). The $\ell$-ratio variant is asserted to drift, documenting why it is rejected.
- **Toy Uniform-Survival Invariance:** $S(x)=1$ up to age $k$, zero migration, replacement fertility keeps total population constant (`< 1e-6`); necessary but not sufficient, so it never replaces the life-table test.
- **Zero-Fertility Decay:** Setting `tfr_target = 0.0` produces exactly `0` age-0 births in all subsequent years and monotonically decreasing population.
- **Migration Conservation:** Adding `+10,000` annual net migrants at age 25 with `S=1.0` increases total population by exact `+10,000 * H` over horizon $H$.
- **Performance Assertion:** Single-country 50-year simulation finishes in `< 50 ms` on CI CPU (regression guard; the product SLO is `< 20 ms` p95 per `NFR-01`).

### 2.4 Anti-Leakage & ML Protocol (`tests/unit/test_ml_protocol.py`)
- **2023 Cutoff Firewall:** Attempting to call `fetch_ml_panel(cutoff_year=2024)` or passing `observation_type='projected'` raises `ProjectedDataForbiddenError`.
- **5-Year Embargo Assertion:** For every fold produced by `EmbargoedTimeSplitter`, asserts `train_df["origin_year"].max() + 5 <= eval_df["origin_year"].min()`.
- **Origin-Safe Lag Verification:** Modifies year `t+1` values in a synthetic panel and asserts feature matrix rows at origin `t` remain bit-for-bit identical.
- **Imputer Leakage Guard:** Verifies median imputer statistics equal training-fold medians only, unaffected by extreme outliers placed in evaluation folds.
- **Conformal Coverage Sanity:** On synthetic Gaussian-noise regression data, verifies MAPIE 90% conformal intervals achieve empirical coverage within `[0.84, 0.96]`.
- **Calibration Structure:** for every fold `fit_max + 5 <= calibration_min` and `calibration_max + 5 <= eval_origin`; no calibration row has a label after the evaluation origin.
- **Relative-MAE Definition:** a synthetic case where model MAE is half of persistence MAE yields `rel_mae_vs_persistence == 0.5`.
- **Grouped SHAP Additivity:** Asserts $\phi_0 + \sum_{g \in \text{groups}} \Phi_g(x) \approx f(x)$ within `1e-4`.

### 2.5 Adversarial Claim-Auditor & Hallucination Eval Suite (`tests/evals/test_claim_auditor.py`)
Minimum **30 deterministic test cases** covering:
1. Exact verified numbers matching `ToolEvidenceLedger` -> `audit_status == "verified"`.
2. Acceptable rounding (`240.49M` vs `240,485,658`, within `1.5%`) -> `verified`.
3. Subtle hallucinated digit (`248.0M` vs `240.49M`, `3.1%` error) -> caught -> repair triggered -> fails closed (`abstained`) if unrepaired.
4. Fabricated growth rate not present in any tool output -> caught & abstained.
5. Causal overreach phrases (`"female education directly caused fertility to fall"`, `"SHAP proves that urbanization drove growth"`) -> flagged & blocked.
6. Projected year (`2035`) presented without `projected` / `simulated` disclosure -> flagged.
7. Empty tool ledger + numeric answer -> `abstained`.
8. Numbers that appear only as tool *inputs* (`horizon_years=30`) or as enumerations ("top 3 twins") -> `verified` (no false abstention).
9. **Evidence binding:** right number attached to the wrong country, wrong year, a fabricated `evidence_ref` path, and a tampered `key_figure` value -> caught.
10. **Precision-aware rounding:** `240.5M` and `240 million` pass against `240,485,658`; `241M` fails; `about 241M` passes only within tolerance.

### 2.6 API & FastMCP Integration (`tests/integration/test_api_and_mcp.py`)
- Boots FastAPI + mounted `/mcp` against the 15-country sample DuckDB via `httpx.AsyncClient(transport=ASGITransport(app=app))`.
- Tests happy paths and typed error envelopes (`404 unknown_country_code`, `422 projected_data_forbidden`, `422 invalid_year_range`).
- Connects via FastMCP in-memory client (`async with Client(mcp) as client:`), verifies all 7 tools and 2 resources register cleanly and return valid JSON payloads matching REST outputs.

### 2.7 Fixtures & Data Policy
- **Synthetic fixtures** (`tests/fixtures/`): deterministic 3–5 country panels with known age structures; unit tests and CI never need UN data or network.
- **Sample bundle** (`data/sample/`): real 15-country data for integration tests and demos.
- **Full data**: only `needs_data` tests and the Phase 3 benchmark.
- **pandas 3 hygiene:** tests run on pandas 3.x; no reliance on `object` string dtype or chained assignment.
