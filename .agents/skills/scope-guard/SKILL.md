---
name: scope-guard
description: "Guardrail: pause scope creep. Checks whether a new dependency, abstraction or feature is in a ticket, the configs or the TRD, and strips it if not."
---
# /scope-guard — Scope Guard

Pause. For the change in progress:
1. Which ticket in `docs/DEVELOPMENT_PLAN.md` does it belong to? If none, it goes to the v0.2.0 backlog; stop and revert.
2. Does every new dependency appear in `pyproject.toml` extras and have a permissive licence (no AGPL/GPL)? Is it CPU-only?
3. Does any abstraction exist without two concrete callers? Inline it.
4. Does it duplicate logic that belongs in `services/`? Move it there.
5. Is anything on the deferred list (multi-agency explorer, classifier zoo, Next.js, auth) creeping in? Remove it.
Report what was removed and confirm `make gate` is still green.
