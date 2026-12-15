---
name: docs-sync
description: "After changing a config, SQL schema, API contract or requirement, update the affected docs and run the consistency checker so docs, configs and code stay aligned."
---
# /docs-sync — Keep Docs, Configs and Code Aligned

1. List what changed (configs, `sql/schema.sql`, API shapes, requirement behaviour).
2. Update the executable source first (`configs/*.yaml`, `sql/schema.sql`), then prose: `docs/TRD.md`, `docs/TDD.md`, `docs/API_DOCUMENTATION.md`, `docs/SRS.md` (and its traceability matrix), `docs/DEVELOPMENT_PLAN.md`, and `docs/decision_log.md` (new ADR if a decision changed).
3. Add a `CHANGELOG.md` entry; keep every `**Version:**` line equal to the latest `## [X.Y.Z-docs]`.
4. Run `python scripts/check_consistency.py` and fix every reported drift. Do not weaken the checker to make it pass.
