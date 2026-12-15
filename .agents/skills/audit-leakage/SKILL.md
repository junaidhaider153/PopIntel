---
name: audit-leakage
description: "Guardrail: audit the latest diff for temporal leakage, projected-data use, embargo violations, aggregate inclusion and lineage dishonesty; shows the assertion tests that prove each rule."
---
# /audit-leakage — Anti-Leakage Audit

Audit the latest diff against `AGENTS.md` §1 and `.agents/rules/ml-protocol.md`:
1. 2023 cutoff: every ML query filters `observation_type IN ('observed','estimated') AND year <= 2023`.
2. Three-way embargo: `fit_max + 5 <= calibration_min`, `calibration_max + 5 <= eval_origin`, `eval_origin + 5 <= 2023`; backtest `origin + horizon <= 2023`.
3. Features use only `<= t`; imputers/scalers/transformers are fitted on fit rows only; no zero-imputation.
4. Aggregates excluded (`region.id == "NA"`, `is_sovereign_entity`); lineage disclosed for UN-derived series.
5. UN variant files or any 2024+ values are never used as ML ground truth.
Show the exact assertion tests that prove each rule cannot be bypassed, and name any rule with no test. Fix gaps with minimal diffs.
