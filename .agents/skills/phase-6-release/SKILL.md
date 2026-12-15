---
name: phase-6-release
description: "Phase 6 of PopIntel: model and data cards from measured outputs, Docker packaging, full CI and clean-room verification, tag v0.1.0. Use for tickets T7.1 to T7.3."
---
# /phase-6-release — Release v0.1.0 (tickets T7.1–T7.3, 8–12 h)

Read: `docs/ROADMAP.md` (§5 Definition of Done), `docs/templates/MODEL_CARD.template.md`, `docs/templates/DATA_CARD.template.md`.

1. `docs/MODEL_CARD.md` and `docs/DATA_CARD.md` (T7.1): copy the templates and fill every field ONLY from `reports/*.json|md|csv` outputs. If a number is not measured, write "not measured", never an estimate. Include failure modes (conflict/refugee shocks), the vintage caveat and coverage-is-empirical wording.
2. `Dockerfile`, `docker-compose.yml` (T7.2): API + UI, embedded DuckDB volume, localhost binding.
3. CI green incl. integration + eval; clean-room run from a fresh clone: `pip install -e ".[all]"` → `make gate` → `popintel ingest --sample` → `popintel serve` + `make ui` in under 3 minutes (T7.3). Mark ADR statuses Accepted with empirical notes. Tag `v0.1.0`.

Do NOT build the multi-agency explorer (deferred to v0.2.0). Exit gate: every box in `docs/ROADMAP.md` §5 ticked.
