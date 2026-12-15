"""Unit tests for deterministic ML benchmark report rendering (T4.9 / honest-metrics)."""

from __future__ import annotations

from pathlib import Path

from popintel.config import load_agent_config
from popintel.ml.conformal import SealedHoldoutConformalReport
from popintel.ml.report import DEFAULT_BENCHMARK_MD_PATH, render_ml_benchmark_markdown


def test_ml_benchmark_report_is_deterministic_matches_disk_and_honest() -> None:
    md_path = DEFAULT_BENCHMARK_MD_PATH
    assert md_path.is_file(), f"Missing generated benchmark report at {md_path}"

    rendered_a = render_ml_benchmark_markdown()
    rendered_b = render_ml_benchmark_markdown()
    assert rendered_a == rendered_b

    on_disk = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert on_disk == rendered_a.replace("\r\n", "\n")

    # Verify audit trail, both baselines, all 4 models, conformal & vintage disclosures
    for token in (
        "holdout_reuse=False",
        "reports/experiments.csv",
        "persistence_baseline",
        "demographic_momentum_baseline",
        "ridge_regression",
        "random_forest_regressor",
        "lightgbm_regressor",
        "xgboost_regressor",
        "empirical_not_guaranteed",
        "pseudo-out-of-sample",
        "UKR",
    ):
        assert token in rendered_a, (
            f"Expected required benchmark token {token!r} in ml_benchmark.md"
        )

    # Cross-check headline holdout MAE directly against measured JSON (zero hand-typed drift)
    holdout = SealedHoldoutConformalReport.model_validate_json(
        Path("reports/sealed_holdout_results.json").read_text(encoding="utf-8")
    )
    hl_row = next(
        r for r in holdout.holdout_results if r.model_family == holdout.headline_ml_model_family
    )
    assert f"{hl_row.metrics.mae_pp:.4f}" in rendered_a

    # Zero banned causal phrases from configs/agent.yaml
    banned = load_agent_config().claim_auditor.forbid_causal_phrases_without_design
    lower_md = rendered_a.lower()
    for phrase in banned:
        assert phrase.lower() not in lower_md
