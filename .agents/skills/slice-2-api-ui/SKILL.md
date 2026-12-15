---
name: slice-2-api-ui
description: "Slice 2 of PopIntel (Demo 1): shared service layer, four FastAPI endpoints and three Streamlit screens over the simulator. Use after Phase 2 is green, for tickets T3.1 to T3.4."
---
# /slice-2-api-ui — Thin API + 3 Screens (tickets T3.1–T3.4, 10–14 h) → Demo 1

Read: `docs/MVP_FAST_TRACK.md`, `docs/TDD.md` (§3.0), `docs/API_DOCUMENTATION.md` (§1–§2.3), `docs/UI_SPEC.md` (Deep-Dive, Compare, Simulator), `.agents/rules/ui-and-deploy.md`. Install extras: `pip install -e ".[api,ui,dev]"`.

1. `services/` + `models.py` (T3.1): `get_country_profile`, `compare_countries`, `simulate_cohort` as pure functions returning provenance-carrying Pydantic models. The CLI must call the same functions.
2. `api/app.py` (T3.2): `GET /health`, `GET /v1/countries/{iso3}`, `POST /v1/compare`, `POST /v1/simulate/cohort`; typed error envelope incl. `input_out_of_bounds` and `not_ready`; global handler for validation errors; bind 127.0.0.1.
3. `ui/api_client.py` + pages (T3.3): httpx only; solid vs dashed lines and a badge for estimated vs projected; assumption banner on the simulator; use `st.cache_data` for API calls.
4. `popintel demo` (T3.4) and `tests/integration/test_ui_decoupling.py` (AST check: no `duckdb`, `sklearn`, `popintel.ml` imports in `ui/`).

Do NOT add ML, agent or MCP code. Exit gate: `make gate` green, Swagger at `/docs`, sliders redraw the pyramid. Record a 60-second screen capture for your demo.
