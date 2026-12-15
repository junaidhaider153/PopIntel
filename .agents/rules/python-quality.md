---
trigger: glob
globs: "*.py"
description: "Python code quality, typing, DuckDB SQL hygiene, and testing standards for PopIntel."
---
# Python Quality Rules

- **Runtime:** Python 3.12, `from __future__ import annotations`, full type annotations, `mypy --strict` clean on `src/`, `ruff` line length 100.
- **Libraries:** `import pandera.pandas as pa`; develop on pandas 3.x (no chained assignment, default `str` dtype); read big CSVs with DuckDB `read_csv` and explicit `names=[...]`, never whole-file pandas.
- **Pure Domain Functions:** Demographic accounting, Leslie matrix step (`step_cohort_matrix`), growth formulas, embargo splitter, and claim-audit math must be pure, side-effect-free functions testable without disk or network I/O.
- **SQL Parameterization:** Never interpolate user strings into DuckDB SQL queries. Use parameterized queries (`conn.execute(sql, [iso3, start_year, end_year])`) and validate `iso3` / `indicator_id` against registered Pydantic schemas.
- **Typed Error Taxonomy:** Raise domain exceptions mapped cleanly to stable API error codes (`input_out_of_bounds`, `not_ready`, `unknown_country_code`, `unknown_indicator`, `invalid_year_range`, `projected_data_forbidden`, `insufficient_data`, `claim_audit_failed`, `llm_unavailable`).
- **Deterministic Tests:** Unit tests must run offline in `<10s` using synthetic fixtures or the bundled micro-fixture. Mark slow tests `@pytest.mark.slow`, raw-data tests `@pytest.mark.needs_data`, live-LLM tests `@pytest.mark.needs_llm`, and claim-auditor benchmarks `@pytest.mark.eval`.
- **Reproducibility:** Seed all stochastic estimators from `configs/modeling.yaml` (`random_seed: 42`). Never commit datasets or model weights, except `data/sample/` (<= 15 MB) and tiny synthetic fixtures; record SHA-256 hashes in manifests. Permissive-licence dependencies only (no AGPL/GPL packages).
