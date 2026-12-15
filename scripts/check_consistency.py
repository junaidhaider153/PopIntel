"""Repo consistency checker: configs/*.yaml are the executable source of truth (AGENTS.md).

Verifies Python alignment, the 2023 observation cutoff, embargo/calibration fold arithmetic,
backtest origins, SQL guards, Antigravity rules/skills validity, licence-banned terms, doc
cross-references, requirement-ID traceability and docs-version sync.

Run: python scripts/check_consistency.py
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
errors: list[str] = []

# Docs that may legitimately mention retired/banned tools (they describe the history of a decision).
HISTORICAL = {
    "RESEARCH_AND_VERIFICATION.md",
    "CHANGELOG.md",
    "PROJECT_REVIEW_v1.3.md",
    "decision_log.md",
}
BANNED_TERMS = {
    r"\bMASE\b": "use 'RelMAE' / rel_mae_vs_persistence (MASE was a misnomer)",
    r"(?i)pymupdf|\bfitz\b": "PyMuPDF is AGPL-3.0; use pypdf (ADR-021)",
    r"(?i)mlflow": "MLflow was dropped (ADR-015); use reports/experiments.csv + model_registry",
}
REQUIRED_SKILLS = [
    "bootstrap",
    "phase-1-data-core",
    "phase-2-simulator",
    "slice-2-api-ui",
    "phase-3-ml-benchmark",
    "phase-4-agent-auditor",
    "phase-5-mcp-hardening",
    "phase-6-release",
    "audit-leakage",
    "honest-metrics",
    "scope-guard",
    "docs-sync",
]
# Docs that may name excluded tools when stating the licence policy:
LICENSE_NOTE_OK = {"TRD.md", "README.md", "ANTIGRAVITY_GUIDE.md", "AGENTS.md"}
# Produced in Phase 6 from measured outputs:
GENERATED_LATER = {"docs/MODEL_CARD.md", "docs/DATA_CARD.md"}
ID_RE = re.compile(r"\b(DATA|FEAT|FORE|MODEL|XAI|AGENT|API|UI|NFR)-(\d{2})\b")


def err(msg: str) -> None:
    errors.append(msg)


def read(rel: str) -> str:
    p = ROOT / rel
    if not p.exists():
        err(f"Missing required file: {rel}")
        return ""
    return p.read_text(encoding="utf-8")


def md_files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*.md") if ".git" not in p.parts and ".venv" not in p.parts)


def split_frontmatter(text: str) -> tuple[dict[str, object], str] | None:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return None
    meta = yaml.safe_load(m.group(1)) or {}
    return (meta if isinstance(meta, dict) else {}), m.group(2)


def check_files() -> None:
    required = [
        "README.md",
        "AGENTS.md",
        "CHANGELOG.md",
        "ANTIGRAVITY_MASTER_PROMPT.md",
        "pyproject.toml",
        ".python-version",
        "Makefile",
        "sql/schema.sql",
        "configs/sources.yaml",
        "configs/modeling.yaml",
        "configs/agent.yaml",
        ".agents/rules/ml-protocol.md",
        ".agents/rules/python-quality.md",
        ".agents/rules/ai-agent-grounding.md",
        ".agents/rules/ui-and-deploy.md",
        "docs/PRD.md",
        "docs/TRD.md",
        "docs/TDD.md",
        "docs/SRS.md",
        "docs/ROADMAP.md",
        "docs/DEVELOPMENT_PLAN.md",
        "docs/ARCHITECTURE.md",
        "docs/AI_AGENT_ARCHITECTURE.md",
        "docs/DATABASE_SCHEMA.md",
        "docs/API_DOCUMENTATION.md",
        "docs/UI_SPEC.md",
        "docs/TESTING_STRATEGY.md",
        "docs/DATA_GOVERNANCE_AND_LINEAGE.md",
        "docs/decision_log.md",
        "docs/MVP_FAST_TRACK.md",
        "docs/ANTIGRAVITY_GUIDE.md",
        "docs/PROJECT_REVIEW_v1.3.md",
        "docs/RESEARCH_AND_VERIFICATION.md",
        "docs/templates/MODEL_CARD.template.md",
        "docs/templates/DATA_CARD.template.md",
    ]
    required += [f".agents/skills/{s}/SKILL.md" for s in REQUIRED_SKILLS]
    for f in required:
        if not (ROOT / f).exists():
            err(f"Missing required deliverable: {f}")


def check_python() -> None:
    pyver = read(".python-version").strip()
    pp = tomllib.loads(read("pyproject.toml"))
    req_py = pp["project"]["requires-python"]
    m = re.match(r">=(\d+\.\d+),<(\d+\.\d+)", req_py)
    if not m:
        err(f"Unexpected requires-python format: {req_py}")
        return
    lo = tuple(map(int, m.group(1).split(".")))
    hi = tuple(map(int, m.group(2).split(".")))
    pv = tuple(map(int, pyver.split(".")[:2]))
    if not (lo <= pv < hi):
        err(f".python-version ({pyver}) outside pyproject window ({req_py})")
    for doc in ("AGENTS.md", "docs/TRD.md"):
        if f"3.{pv[1]}" not in read(doc):
            err(f"{doc} does not reference Python 3.{pv[1]}")
    deps = " ".join(pp["project"]["dependencies"])
    for extra in pp["project"].get("optional-dependencies", {}).values():
        deps += " " + " ".join(extra)
    for pat, why in BANNED_TERMS.items():
        if re.search(pat, deps):
            err(f"pyproject.toml contains a banned dependency ({why})")


def check_configs() -> tuple[int, int]:
    src = yaml.safe_load(read("configs/sources.yaml"))
    mod = yaml.safe_load(read("configs/modeling.yaml"))
    agent = yaml.safe_load(read("configs/agent.yaml"))
    tp = mod["temporal_protocol"]
    cutoff, horizon, embargo = (
        tp["hard_observed_cutoff_year"],
        tp["forecast_horizon_years"],
        tp["embargo_gap_years"],
    )
    if src["un_wpp_2024"]["historical_cutoff_year"] != cutoff:
        err("Cutoff mismatch between sources.yaml and modeling.yaml")
    if embargo < horizon:
        err(f"Embargo gap ({embargo}) must be >= forecast horizon ({horizon})")
    n_cal = mod["uncertainty"].get("calibration_origins_per_fold", 5)
    for f in tp["rolling_origin_folds"]:
        fid, ev = f["fold_id"], f["eval_origin"]
        cal_lo, cal_hi = f["calibration_origins"]
        if f["train_origin_end"] + embargo > ev:
            err(f"{fid}: train_origin_end + embargo > eval_origin")
        if cal_hi > f["train_origin_end"]:
            err(f"{fid}: calibration origins extend past train_origin_end")
        if cal_hi - cal_lo + 1 != n_cal:
            err(f"{fid}: calibration window must have {n_cal} origins")
        if f["fit_origin_end"] + embargo > cal_lo:
            err(f"{fid}: inner embargo violated (fit_origin_end + {embargo} > calibration start)")
        if ev + horizon > cutoff:
            err(f"{fid}: eval_origin + horizon exceeds the {cutoff} observed cutoff")
    pol = mod["model_selection_policy"]
    folds = [f["fold_id"] for f in tp["rolling_origin_folds"]]
    if pol["sealed_holdout_fold"] != folds[-1] or pol["sealed_holdout_fold"] in pol["tuning_folds"]:
        err(
            "model_selection_policy: the sealed holdout must be the last fold and not a tuning fold"
        )
    if not set(pol["tuning_folds"]) <= set(folds) or pol["holdout_evaluations_allowed"] != 1:
        err(
            "model_selection_policy: tuning folds must exist; holdout_evaluations_allowed must be 1"
        )
    if "holdout" in str(mod["explainability"]["shap_model_selection"]):
        err("explainability.shap_model_selection must not use the sealed holdout")
    if not mod["evaluation"].get("known_shocks"):
        err("evaluation.known_shocks must list at least COVID-19")
    cs = mod["cohort_simulator"]
    for origin in cs["backtest_validation_origins"]:
        if origin + cs["backtest_horizon_years"] > cutoff:
            err(f"Backtest origin {origin} + horizon ends after {cutoff} (projected data)")
    shares = sum(cs["migration_age_schedule"]["band_shares"].values())
    if abs(shares - 1.0) > 1e-9:
        err(f"migration_age_schedule band_shares sum to {shares}, expected 1.0")
    if 2023 + cs["max_horizon_years"] > 2100:
        err("max_horizon_years runs past the UN projection end (2100)")
    if cs["tfr_path"] != "linear_to_target":
        err("cohort_simulator.tfr_path must be 'linear_to_target' (documented in TRD)")
    perf = mod["performance"]
    p_design = perf["sim_latency_design_ms"]
    p_slo = perf["sim_latency_p95_slo_ms"]
    p_guard = perf["sim_latency_ci_guard_ms"]
    if not (p_design < p_slo < p_guard):
        err("performance: design < SLO < CI guard ordering violated")
    if "mase" in str(mod["evaluation"]["reported_metrics"]).lower():
        err("modeling.yaml reports 'mase'; use rel_mae_vs_persistence")
    if agent["claim_auditor"]["max_unverified_numeric_claims"] != 0:
        err("agent.yaml must enforce max_unverified_numeric_claims == 0")
    if agent["retrieval"]["pdf_parser"] != "pypdf":
        err("agent.yaml retrieval.pdf_parser must be pypdf (PyMuPDF is AGPL)")
    for key, spec in src["un_wpp_2024"]["files"].items():
        fn = spec["filename"]
        if not fn.endswith(".csv.gz"):
            err(f"sources.yaml: UN WPP file '{fn}' must be the gzipped .csv.gz release")
        if "Abridged" in fn:
            err(f"sources.yaml: '{fn}' is 5-year-age; Leslie needs Life_Table_Complete")
        if key.startswith(("fertility_", "mortality_")) and "update_filename" in spec:
            err(f"sources.yaml: '{key}' is a rate table; rates are unchanged, do not overlay")
    lic = str(src.get("ihme_gbd_2021", {}).get("license", ""))
    if "CC BY" in lic.upper() or "Non-Commercial" not in lic:
        err("sources.yaml: ihme_gbd_2021 must reflect the IHME Non-Commercial User Agreement")
    if "wcde_v3" not in src:
        err("sources.yaml: missing wcde_v3 comparator")
    cols = {m["un_column"] for m in src.get("un_indicator_map", [])}
    for need in ("TPopulation1Jan", "TFR", "NRR", "SRB", "NetMigrations"):
        if need not in cols:
            err(f"sources.yaml un_indicator_map missing required column {need}")
    dl = src["un_wpp_2024"].get("download", {})
    if not str(dl.get("base_url", "")).startswith("https://") or not dl.get("update_zip_url"):
        err("sources.yaml un_wpp_2024.download needs https base_url and update_zip_url")
    sample = src["sample_bundle"]
    if len(sample["countries_iso3"]) != 15:
        err("sample_bundle must list exactly 15 countries")
    sample_file = ROOT / sample["path"]
    if sample_file.exists() and sample_file.stat().st_size > sample["max_size_mb"] * 1_048_576:
        err(f"{sample['path']} exceeds the {sample['max_size_mb']} MB cap")
    return cutoff, embargo


def check_sql(cutoff: int) -> None:
    sql = read("sql/schema.sql")
    for guard in (
        f"trained_cutoff_year <= {cutoff}",
        "observation_type IN ('observed', 'estimated', 'projected', 'derived')",
        "country_age_sex_cohorts",
        "indicator_lineage",
        "schema_meta",
        "CREATE OR REPLACE VIEW v_ml_observed_panel",
    ):
        if guard not in sql:
            err(f"sql/schema.sql missing required guard/table: {guard}")
    if f"year <= {cutoff}" not in sql:
        err(f"v_ml_observed_panel must filter year <= {cutoff}")


def check_adrs() -> int:
    adrs = [int(x) for x in re.findall(r"^## ADR-(\d{3}):", read("docs/decision_log.md"), re.M)]
    if not adrs or adrs != list(range(1, len(adrs) + 1)):
        err(f"ADR numbering not contiguous starting at 001: found {adrs}")
    return len(adrs)


def check_text_hygiene() -> None:
    ctrl = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    for p in [*md_files(), *ROOT.rglob("*.yaml"), *ROOT.rglob("*.sql")]:
        if ".git" in p.parts:
            continue
        rel = p.relative_to(ROOT)
        raw = p.read_bytes().decode("utf-8")
        if ctrl.search(raw) or (p.suffix == ".md" and "\t" in raw):
            err(f"Control character/tab corruption (broken LaTeX escapes?) in {rel}")
        if re.search(r"\[cite:\s*\d", raw):
            err(f"Found forbidden citation tag in {rel}")
        if p.suffix != ".md":
            continue
        if p.name not in HISTORICAL:
            if "result_type=" in raw:
                err(f"Stale PydanticAI 'result_type=' in {rel}; use output_type=")
            for stale in ("FastMCP 2.x", "§2.5"):
                if stale in raw:
                    err(f"Stale reference '{stale}' in {rel}")
            for pat, why in BANNED_TERMS.items():
                if p.name in LICENSE_NOTE_OK and "MASE" not in pat:
                    continue
                if re.search(pat, raw):
                    err(f"Banned term in {rel}: {why}")


def check_versions() -> str:
    m = re.search(r"^## \[(\d+\.\d+\.\d+)-docs\]", read("CHANGELOG.md"), re.M)
    if not m:
        err("CHANGELOG.md has no '## [X.Y.Z-docs]' entry")
        return ""
    version = m.group(1)
    for p in sorted((ROOT / "docs").glob("*.md")):
        for v in re.findall(r"\*\*Version:\*\*\s*(\d+\.\d+\.\d+)", p.read_text(encoding="utf-8")):
            if v != version:
                err(f"{p.relative_to(ROOT)} says Version {v}; CHANGELOG latest is {version}")
    return version


def check_agent_files() -> None:
    agents = ROOT / "AGENTS.md"
    if agents.exists():
        if agents.stat().st_size > 24_000:
            err("AGENTS.md exceeds Antigravity's 24 KB per-rule-file limit")
        if agents.read_text(encoding="utf-8").startswith("---"):
            err("AGENTS.md must not have frontmatter (Antigravity treats it as always_on text)")
    valid = {"always_on", "model_decision", "glob", "manual"}
    for p in sorted((ROOT / ".agents" / "rules").glob("*.md")):
        rel = p.relative_to(ROOT)
        fm = split_frontmatter(p.read_text(encoding="utf-8"))
        if fm is None:
            err(f"{rel}: missing YAML frontmatter (Antigravity silently discards the rule)")
            continue
        meta, _ = fm
        trig = meta.get("trigger")
        if trig not in valid:
            err(f"{rel}: invalid trigger {trig!r}; must be one of {sorted(valid)}")
        if trig == "glob" and not meta.get("globs"):
            err(f"{rel}: trigger 'glob' requires globs")
        if trig == "model_decision" and not meta.get("description"):
            err(f"{rel}: trigger 'model_decision' requires description")
        if p.stat().st_size > 24_000:
            err(f"{rel}: exceeds the 24 KB rule-file limit")
    for d in sorted((ROOT / ".agents" / "skills").glob("*/")):
        sk = d / "SKILL.md"
        if not sk.exists():
            err(f"{d.relative_to(ROOT)}: missing SKILL.md")
            continue
        fm = split_frontmatter(sk.read_text(encoding="utf-8"))
        rel = sk.relative_to(ROOT)
        if fm is None:
            err(f"{rel}: missing frontmatter")
            continue
        meta, body = fm
        if meta.get("name") != d.name:
            err(f"{rel}: frontmatter name must equal folder name '{d.name}'")
        desc = str(meta.get("description", ""))
        if not desc or len(desc) > 1024:
            err(f"{rel}: description missing or > 1024 chars")
        if len(str(meta.get("name", ""))) > 64 or body.count("\n") > 500:
            err(f"{rel}: name > 64 chars or body > 500 lines")


def check_references() -> None:
    path_re = re.compile(r"`((?:docs|configs|scripts|sql)/[A-Za-z0-9_./-]+\.(?:md|yaml|py|sql))`")
    skill_re = re.compile(r"\.agents/skills/([a-z0-9-]+)")
    for p in md_files():
        if p.name in HISTORICAL:
            continue
        txt = p.read_text(encoding="utf-8")
        for ref in sorted(set(path_re.findall(txt))):
            if "*" in ref or "{" in ref or ref in GENERATED_LATER:
                continue
            if not (ROOT / ref).exists():
                err(f"{p.relative_to(ROOT)} references missing file {ref}")
        for sk in sorted(set(skill_re.findall(txt))):
            if not (ROOT / ".agents" / "skills" / sk).exists():
                err(f"{p.relative_to(ROOT)} references missing skill {sk}")
    prd = read("docs/PRD.md")
    frs = sorted({int(x) for x in re.findall(r"FR-(\d+)", prd)})
    if frs and f"FR-01`–`FR-{frs[-1]:02d}" not in read("README.md"):
        err(f"README.md FR range does not match PRD.md max FR-{frs[-1]:02d}")


def check_requirements() -> None:
    srs = read("docs/SRS.md")
    row_re = r"^\| `((?:DATA|FEAT|FORE|MODEL|XAI|AGENT|API|UI|NFR)-\d{2})`"
    defined = set(re.findall(row_re, srs, re.M))
    if not defined:
        err("No requirement IDs found in docs/SRS.md")
        return
    trace = srs.split("## 3.", 1)[1] if "## 3." in srs else ""
    plan = read("docs/DEVELOPMENT_PLAN.md")
    for rid in sorted(defined):
        if rid not in trace:
            err(f"{rid} missing from the SRS traceability matrix (section 3)")
        if rid not in plan:
            err(f"{rid} not covered by any ticket in docs/DEVELOPMENT_PLAN.md")
    scan = [*md_files(), *(ROOT / "configs").glob("*.yaml")]
    for p in scan:
        if p.name in {"SRS.md", "CHANGELOG.md", "PROJECT_REVIEW_v1.3.md"}:
            continue
        for m in ID_RE.finditer(p.read_text(encoding="utf-8")):
            rid = f"{m.group(1)}-{m.group(2)}"
            if rid not in defined:
                err(f"{p.relative_to(ROOT)} references undefined requirement {rid}")


def main() -> int:
    check_files()
    check_python()
    cutoff, embargo = check_configs()
    check_sql(cutoff)
    n_adrs = check_adrs()
    check_text_hygiene()
    version = check_versions()
    check_agent_files()
    check_references()
    check_requirements()
    if errors:
        print("CONSISTENCY CHECK FAILED:", file=sys.stderr)
        for e in sorted(set(errors)):
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(
        f"CONSISTENCY CHECK PASSED: docs v{version}, cutoff={cutoff}, embargo={embargo}y, "
        f"{n_adrs} contiguous ADRs, {len(REQUIRED_SKILLS)} skills."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
