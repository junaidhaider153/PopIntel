# UI Specification — Streamlit MVP (Thin API-Only Client)

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Rules:** `.agents/rules/ui-and-deploy.md` (API-only via httpx, provenance everywhere). Each screen ships in the slice that creates its endpoint.

## Global Requirements (every screen)
- **Provenance strip:** year range, source badge (`UN WPP 2024`, `World Bank WDI`, `Leslie Cohort Sim`, `PopIntel ML`), `dataset_version`.
- **Estimated vs projected:** solid line/filled marker for `estimated` (<= 2023); dashed line + shaded band for `projected`/`simulated`; legend always visible.
- **States:** loading spinner, empty-data message naming the missing indicator, typed API error shown with its `code` and `message`; `not_ready` shows "run `popintel ingest --sample`".
- **Performance:** wrap API calls with `st.cache_data(ttl=300)`; simulator calls use a form submit or debounced slider.
- **No logic:** no DuckDB, ML or CSV imports in `ui/`; all numbers come from the API.

## Screens
| # | Screen | Ships in | API calls | Components | Checklist |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Country Deep-Dive & Momentum** | Slice 2 | `GET /v1/countries/{iso3}`, `/trends` | Header cards (population, TFR, median age, dependency), trend lines, accounting table, momentum decomposition bars | Pakistan loads < 1 s; cards show year + type |
| 2 | **Country Comparison** | Slice 2 | `POST /v1/compare` | Country multiselect (2–5), start/end year, table with **both** % and absolute change, chart | Never shows % without absolute |
| 3 | **Leslie Pyramid Simulator** | Slice 2 | `POST /v1/simulate/cohort` | Sliders (TFR target, convergence years, migration multiplier/shock, e0 delta, horizon <= 75), animated age-sex pyramid at origin/+15/+30, dividend window card, assumption banner | Sliders redraw; out-of-bounds shows `input_out_of_bounds`; assumptions list visible |
| 4 | **ML Benchmarks & Grouped SHAP** | Phase 3 | `GET /v1/ml/benchmarks`, `POST /v1/ml/predict` | Fold table incl. persistence and momentum baselines, RelMAE with CI, coverage, grouped SHAP bars + raw values, non-causal disclaimer | Baselines always shown |
| 5 | **Demographic Twins** | Phase 3 | `POST /v1/ml/twins` | Trajectory small multiples, twin outcomes 20 years later | Own country never listed |
| 6 | **Global Overview** | Phase 3 | `GET /v1/indicators/{id}/snapshot`, `GET /v1/ml/clusters` | Choropleth/scatter by indicator and year, cluster colouring (exploratory label) | Only sovereign countries |
| 7 | **Evidence-Grounded Q&A** | Phase 4 | `POST /v1/ask` | Chat box, answer card with key figures, citations, audit badge (`verified`/`repaired_verified`/`abstained`), limitations | Abstained answers show the verified table and the reason |
