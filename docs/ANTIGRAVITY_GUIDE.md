# Antigravity Guide — Building PopIntel Efficiently

**Version:** 1.3.1 | **Date:** 2026-12-14 | **Facts below were checked against antigravity.google/docs on 2026-12-11; re-check the pages if your installed version behaves differently.**

## 1. What Antigravity Loads From This Repo
| Mechanism | Location | Behaviour |
| :--- | :--- | :--- |
| Always-on guidance | `AGENTS.md` (no frontmatter) | Loaded into every conversation |
| Rules | `.agents/rules/*.md` (flat folder; subfolders are ignored) | Frontmatter `trigger`: `always_on`, `manual`, `model_decision` (needs `description`), `glob` (needs `globs`) |
| Skills | `.agents/skills/<name>/SKILL.md` | Frontmatter `name` (= folder) + `description`; invoked as `/<name>`; loaded on demand |
| Limits | 24 KB per rule file; 20,000-token budget for always-on content | Keep `AGENTS.md` lean; put long prompts in skills |
| Workflows | `.agents/workflows/` | **Retired** (1 Nov 2026); migrated to skills here |

Do not git-ignore `.agents/` or the rules and skills stop loading. `scripts/check_consistency.py` validates frontmatter, names and size limits so a typo cannot silently disable a rule.

## 2. Recommended Loop (per ticket)
1. `/plan` or the phase skill; read the plan; reject anything outside the ticket.
2. Tests first for pure functions (accounting, Leslie, splitter, auditor).
3. Implement in small steps; run `make gate`; paste failures back verbatim.
4. `/diff` review; commit with the ticket ID; clear or restart the conversation between tickets to keep context small.
5. Use `/grill-me` before committing to a design you cannot easily reverse (service layer, auditor contract).

## 3. Safety and Cost Hygiene
- Use `/permissions` to keep terminal commands on review for anything that installs packages, downloads data or deletes files. The 0.6 GB UN download is the one expensive command: start it yourself (T0.2).
- Check `/usage` periodically; many small tickets cost less than one long conversation.
- Never paste `.env` contents; the rules forbid committing secrets.
- Browser verification (Streamlit): ask the agent to open `http://127.0.0.1:8501` and check the `docs/UI_SPEC.md` checklist for the screen.

## 4. When the Agent Goes Wrong
| Symptom | Fix |
| :--- | :--- |
| Adds a dependency or abstraction | `/scope-guard` |
| Uses 2024+ data, random splits or skips baselines | `/audit-leakage`, then `/honest-metrics` |
| Docs/configs drift | `/docs-sync` |
| Wrong DuckDB column values in life tables | Remind: explicit `names=[...]`; `lx` and `Lx` collide |
| LLM tests slow | Use a cloud key in `.env`; the auditor keeps answers safe |

## 5. Windows Notes
`make` is not installed by default: use WSL2 (recommended) or run each target's command directly (see `Makefile`). Use `curl -C -` for resumable downloads. Keep the repo on the Linux filesystem under WSL for speed.
