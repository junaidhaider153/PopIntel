"""Day-0 eval: the zero-tolerance grounding policy is encoded in config, not just prose."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.eval


def _cfg() -> dict[str, dict[str, object]]:
    return yaml.safe_load((ROOT / "configs" / "agent.yaml").read_text(encoding="utf-8"))


def test_zero_unverified_claims_and_fail_closed() -> None:
    auditor = _cfg()["claim_auditor"]
    assert auditor["max_unverified_numeric_claims"] == 0
    assert auditor["max_repair_retries"] == 1
    assert auditor["evidence_bound_key_figures"] is True
    assert auditor["precision_aware_matching"] is True


def test_causal_phrases_are_blocked() -> None:
    phrases = _cfg()["claim_auditor"]["forbid_causal_phrases_without_design"]
    assert {"proves that", "directly caused", "is the sole cause of"} <= set(phrases)
