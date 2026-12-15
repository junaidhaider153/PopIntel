---
trigger: glob
globs: "src/popintel/ui/**/*, Dockerfile*, docker-compose*, deploy/**/*"
description: "Frontend decoupling, visualization disclosure, and packaging rules."
---
# UI & Deployment Rules

- **Strict API-Only UI:** Streamlit screens (`src/popintel/ui/`) MUST call FastAPI via `httpx` (`POPINTEL_API_URL`) and contain ZERO direct DuckDB imports, ML training code, or raw CSV reads. This guarantees a clean path to a V2 Next.js frontend with zero backend rewrites.
- **Mandatory Visual Provenance:** Every Plotly chart, metric card, and table MUST display: (a) year range, (b) source badge (`UN WPP 2024`, `World Bank WDI`, `Leslie Cohort Sim`), and (c) visual distinction (solid vs. dashed line + shaded interval) between `estimated (<=2023)` and `projected (>=2024)` values.
- **Screens ship with their endpoints** (`docs/UI_SPEC.md`); bind API and UI to `127.0.0.1` (no auth in v0.1.0).
- **Honest Framing:** Display explicit assumption banners on the Cohort-Component Simulator and causal disclaimers on SHAP panels.
- **Single-Command Local Boot:** `docker-compose.yml` (Phase 6) runs API + UI with embedded DuckDB volume—zero external database containers required.
