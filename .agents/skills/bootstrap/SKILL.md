---
name: bootstrap
description: "Day-0 setup check for PopIntel: verifies the environment, the Antigravity rules/skills, the consistency checker and baseline tests before any feature work. Run once at the start of the project or after cloning."
---
# /bootstrap — Day-0 Verification

You are pairing with a solo developer. Do NOT write feature code in this skill.

1. Read `AGENTS.md`, `.agents/rules/*.md`, and `docs/DEVELOPMENT_PLAN.md` (§1–§3 Day 0).
2. Confirm Python 3.12 (`python --version`), a virtual environment, and `pip install -e ".[dev]"` succeeded. Do not install `[ml]`, `[agent]` or other extras yet.
3. Run `python scripts/check_consistency.py`, `ruff check src tests scripts`, `ruff format --check src tests scripts`, `mypy src`, and `pytest tests/unit tests/integration tests/evals -q`. Report each result.
4. List which rules and skills you can see. Report anything missing (the user may need to enable Customizations).
5. Check `data/raw/` for the UN files named in `configs/sources.yaml`; if absent, tell the user to run `python scripts/download_un_wpp.py --check` and then the real download themselves (about 0.6 GB). Do not download anything yourself.
6. Summarise: environment OK/not OK, the next ticket (`T1.1`) and the command `/phase-1-data-core`.
