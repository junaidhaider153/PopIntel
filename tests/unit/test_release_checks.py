"""Unit tests for CI workflow syntax and PEP 639 NFR-09 licence auditor (T7.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from scripts.check_licenses import (
    audit_installed_distributions,
    evaluate_distribution_license,
)

ROOT = Path(__file__).resolve().parents[2]


def test_github_ci_workflow_valid_yaml_and_complete_gates() -> None:
    """Verify .github/workflows/ci.yml parses cleanly and runs all required quality/test gates."""
    ci_raw = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    ci: dict[str, Any] = yaml.safe_load(ci_raw)
    assert isinstance(ci, dict)

    steps = ci["jobs"]["quality-and-tests"]["steps"]
    run_blocks = "\n".join(str(step.get("run", "")) for step in steps)

    assert "scripts/check_consistency.py" in run_blocks
    assert "scripts/check_licenses.py" in run_blocks
    assert "ruff check src tests scripts" in run_blocks
    assert "ruff format --check src tests scripts" in run_blocks
    assert "mypy src" in run_blocks
    assert "pytest tests/unit" in run_blocks
    assert "pytest tests/integration" in run_blocks
    assert "--cov=popintel" in run_blocks
    assert "--cov-append" in run_blocks
    assert "pytest tests/evals -m eval" in run_blocks


def test_pep639_and_legacy_license_evaluator_rules() -> None:
    """Distinguish permissive OR dual-licenses from restrictive copyleft/non-commercial terms."""
    # Permissive PEP 639 expressions -> allowed (None)
    assert (
        evaluate_distribution_license(
            "demo-mit",
            license_expression="MIT",
            legacy_license=None,
            classifiers=[],
        )
        is None
    )
    assert (
        evaluate_distribution_license(
            "demo-dual-or",
            license_expression="(Apache-2.0 OR GPL-2.0-only)",
            legacy_license=None,
            classifiers=[],
        )
        is None
    )
    assert (
        evaluate_distribution_license(
            "demo-dual-mit-lgpl",
            license_expression="MIT OR LGPL-2.1-or-later",
            legacy_license=None,
            classifiers=[],
        )
        is None
    )

    # Restrictive PEP 639 expressions -> flagged
    assert (
        evaluate_distribution_license(
            "demo-and-agpl",
            license_expression="MIT AND AGPL-3.0-only",
            legacy_license=None,
            classifiers=[],
        )
        is not None
    )
    assert (
        evaluate_distribution_license(
            "demo-gpl",
            license_expression="GPL-3.0-or-later",
            legacy_license=None,
            classifiers=[],
        )
        is not None
    )
    assert (
        evaluate_distribution_license(
            "demo-nc",
            license_expression="CC-BY-NC-4.0",
            legacy_license=None,
            classifiers=[],
        )
        is not None
    )

    # Legacy License header & Trove classifiers
    assert (
        evaluate_distribution_license(
            "demo-legacy-gpl",
            license_expression=None,
            legacy_license="GNU General Public License v3 (GPLv3)",
            classifiers=[],
        )
        is not None
    )
    assert (
        evaluate_distribution_license(
            "demo-legacy-dual",
            license_expression=None,
            legacy_license="Dual licensed under MIT or GPLv2",
            classifiers=[],
        )
        is None
    )
    assert (
        evaluate_distribution_license(
            "demo-cls-dual",
            license_expression=None,
            legacy_license=None,
            classifiers=[
                "License :: OSI Approved :: MIT License",
                "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
            ],
        )
        is None
    )
    assert (
        evaluate_distribution_license(
            "demo-cls-gpl-only",
            license_expression=None,
            legacy_license=None,
            classifiers=["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"],
        )
        is not None
    )

    # Banned packages rejected regardless of metadata
    assert (
        evaluate_distribution_license(
            "PyMuPDF",
            license_expression="MIT",
            legacy_license=None,
            classifiers=[],
        )
        is not None
    )

    # Live installed environment must have 0 NFR-09 violations
    total, violations = audit_installed_distributions()
    assert total > 0
    assert violations == []
