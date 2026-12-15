"""Unit tests exercising Stage A, Stage B, causal guard, and fail-closed abstention (T6.4)."""

from __future__ import annotations

import math
from decimal import Decimal

from popintel.agent.auditor import (
    _extract_prose_tokens,
    _is_fraction_unit,
    _matches_approximate,
    _matches_exact_dual_rounding,
    audit_grounded_answer,
    build_abstained_answer,
)
from popintel.agent.schemas import (
    EvidenceRef,
    GroundedAnswer,
    ToolEvidenceLedger,
    VerifiedFigure,
)


def _sample_ledger() -> tuple[ToolEvidenceLedger, str, str, str]:
    ledger = ToolEvidenceLedger()
    t1 = ledger.record_success(
        "get_country_profile",
        arguments={"iso3": "PAK", "year": 2023},
        payload={
            "data": {
                "iso3": "PAK",
                "country_name": "Pakistan",
                "year": 2023,
                "observation_type": "estimated",
                "total_population": 247_504_495.0,
                "tfr": 3.41,
                "annual_growth_rate_pct": -1.7682,
                "class_probabilities": {"declining": 0.725},
            },
            "provenance": {
                "source_ids": ["un_wpp_2024"],
                "year_range": [2023, 2023],
                "observation_types": ["estimated"],
            },
        },
    )
    t2 = ledger.record_success(
        "simulate_cohort",
        arguments={"iso3": "PAK", "origin_year": 2023, "horizon_years": 30},
        payload={
            "data": {
                "iso3": "PAK",
                "origin_year": 2023,
                "target_year": 2053,
                "pop_target": 385_200_000.0,
                "observation_type": "simulated",
            },
            "provenance": {
                "source_ids": ["leslie_cohort_sim"],
                "year_range": [2023, 2053],
                "observation_types": ["simulated"],
            },
        },
    )
    t3 = ledger.record_error(
        "get_country_profile",
        arguments={"iso3": "ZZZ", "year": 2023},
        error_code="unknown_country_code",
        error_message="Unknown country ZZZ",
    )
    return ledger, t1, t2, t3


def test_prose_token_parsing_dual_rounding_and_approximate_helpers() -> None:
    quals = ("~", "approximately", "about")
    tokens = _extract_prose_tokens(
        "1. Between 2000-2023\u20132024, Pakistan had ~247.5M (or 1.2B / 4.5K) and +72.5% "
        "with range 240.5M-250.0M.",
        quals,
    )
    raws = [t.raw_text for t in tokens]
    assert "2000" in raws
    assert "2023" in raws
    assert "-2023" not in raws
    assert any(
        t.multiplier == Decimal("1000000") and t.is_approximate and t.scaled_float == 247_500_000.0
        for t in tokens
    )
    assert any(t.multiplier == Decimal("1000000000") for t in tokens)
    assert any(t.multiplier == Decimal("1000") for t in tokens)

    # Unit-compatibility helper
    assert _is_fraction_unit("probability") is True
    assert _is_fraction_unit("share_0_1") is True
    assert _is_fraction_unit("persons") is False
    assert _is_fraction_unit("percent") is False

    # Dual rounding (ROUND_HALF_UP and ROUND_HALF_EVEN) + sign & non-finite guards
    tok_half = _extract_prose_tokens("Value is 2.5", quals)[0]
    assert _matches_exact_dual_rounding(tok_half, 2.45) is True
    assert _matches_exact_dual_rounding(tok_half, 2.54) is True
    assert _matches_exact_dual_rounding(tok_half, math.nan) is False
    assert _matches_exact_dual_rounding(tok_half, math.inf) is False

    neg_tok = _extract_prose_tokens("Value is -2.5", quals)[0]
    assert _matches_exact_dual_rounding(neg_tok, 2.5) is False
    assert _matches_approximate(neg_tok, 2.5, tol_rel=0.05, tol_abs=0.1) is False
    assert _matches_approximate(neg_tok, math.nan, tol_rel=0.05, tol_abs=0.1) is False

    approx_tok = _extract_prose_tokens("roughly ~248M", quals)[0]
    assert approx_tok.is_approximate is True
    assert _matches_approximate(approx_tok, 247_504_495.0, tol_rel=0.01, tol_abs=1.0) is True
    assert _matches_approximate(approx_tok, -247_504_495.0, tol_rel=0.01, tol_abs=1.0) is False

    dec_approx = _extract_prose_tokens("declined by approximately 1.8%", quals)[0]
    assert dec_approx.is_approximate is True and dec_approx.has_decrease_cue is True
    assert _matches_approximate(dec_approx, -1.7682, tol_rel=0.05, tol_abs=0.05) is True


def test_stage_a_catches_all_evidence_binding_and_epistemic_violations() -> None:
    ledger, t1, t2, t3 = _sample_ledger()
    bad_figures = [
        # 1. Unknown trace id
        VerifiedFigure(
            label="Unknown trace",
            value=10.0,
            unit="persons",
            country_iso3="PAK",
            year_or_range="2023",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id="trace_999", json_path="data.tfr"),
        ),
        # 2. Trace not listed in answer.tool_trace_ids + value mismatch
        VerifiedFigure(
            label="Value mismatch",
            value=9.99,
            unit="births/woman",
            country_iso3="PAK",
            year_or_range="2023",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.tfr"),
        ),
        # 3. Error trace cited as evidence
        VerifiedFigure(
            label="Error trace",
            value=1.0,
            unit="persons",
            country_iso3="ZZZ",
            year_or_range="2023",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t3, json_path="data.total_population"),
        ),
        # 4. Bad JSON path
        VerifiedFigure(
            label="Bad path",
            value=3.41,
            unit="births/woman",
            country_iso3="PAK",
            year_or_range="2023",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.nonexistent"),
        ),
        # 5. Country mismatch (claims JPN on PAK row)
        VerifiedFigure(
            label="Country swap",
            value=3.41,
            unit="births/woman",
            country_iso3="JPN",
            year_or_range="2023",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.tfr"),
        ),
        # 6. Unparseable year_or_range
        VerifiedFigure(
            label="No year",
            value=3.41,
            unit="births/woman",
            country_iso3="PAK",
            year_or_range="recent",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.tfr"),
        ),
        # 7. Year disagrees with ledger
        VerifiedFigure(
            label="Wrong year",
            value=3.41,
            unit="births/woman",
            country_iso3="PAK",
            year_or_range="2015",
            observation_type="estimated",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.tfr"),
        ),
        # 8. Projected year (> 2023) mislabeled as estimated
        VerifiedFigure(
            label="Projected mislabeled",
            value=385_200_000.0,
            unit="persons",
            country_iso3="PAK",
            year_or_range="2053",
            observation_type="estimated",
            source_id="leslie_cohort_sim",
            evidence_ref=EvidenceRef(tool_trace_id=t2, json_path="data.pop_target"),
        ),
        # 9. Historical estimated row mislabeled as projected
        VerifiedFigure(
            label="Historical mislabeled projected",
            value=3.41,
            unit="births/woman",
            country_iso3="PAK",
            year_or_range="2023",
            observation_type="projected",
            source_id="un_wpp_2024",
            evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.tfr"),
        ),
    ]
    answer = GroundedAnswer(
        direct_answer="Pakistan's TFR directly caused growth of 3.41.",
        key_figures=bad_figures,
        assumptions=["Higher TFR proves that population grows."],
        limitations=["Causal note: fertility is the sole cause of change."],
        tool_trace_ids=[t2, "trace_ghost"],
    )

    result = audit_grounded_answer(answer, ledger, user_question="What is PAK TFR in 2023?")
    assert result.passed is False
    codes = {v.code for v in result.violations}
    assert {
        "stage_a_trace_id_mismatch",
        "stage_a_missing_trace",
        "stage_a_value_mismatch",
        "stage_a_error_trace",
        "stage_a_path_error",
        "stage_a_country_mismatch",
        "stage_a_year_mismatch",
        "stage_a_projected_mislabeled",
        "stage_a_observation_type_mismatch",
        "causal_phrase_forbidden",
    }.issubset(codes)

    abstained = build_abstained_answer(ledger, result, original_answer=answer)
    assert abstained.audit_status == "abstained"
    combined_meta = " ".join([*abstained.assumptions, *abstained.limitations]).lower()
    assert "proves that" not in combined_meta
    assert "sole cause of" not in combined_meta


def test_stage_b_decrease_cue_clause_boundary_fraction_percent_and_valid_pass() -> None:
    ledger, t1, _t2, _t3 = _sample_ledger()
    valid_fig = VerifiedFigure(
        label="Pakistan 2023 annual growth rate",
        value=-1.7682,
        unit="%/yr",
        country_iso3="PAK",
        year_or_range="2023",
        observation_type="estimated",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.annual_growth_rate_pct"),
    )
    prob_fig = VerifiedFigure(
        label="Declining probability",
        value=0.725,
        unit="probability",
        country_iso3="PAK",
        year_or_range="2023",
        observation_type="estimated",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(tool_trace_id=t1, json_path="data.class_probabilities.declining"),
    )

    # Same-clause decrease cue + probability % scaling both pass cleanly
    ok_answer = GroundedAnswer(
        direct_answer=(
            "In 2023, Pakistan's growth rate declined by 1.77% (declining class probability 72.5%)."
        ),
        key_figures=[valid_fig, prob_fig],
        tool_trace_ids=[t1],
    )
    ok_res = audit_grounded_answer(ok_answer, ledger, user_question="PAK growth in 2023?")
    assert ok_res.passed is True

    # Cross-sentence decrease cue must NOT excuse a positive claim in the next sentence
    bad_answer = GroundedAnswer(
        direct_answer="Fertility declined earlier. The growth rate in 2023 was 1.77%.",
        key_figures=[valid_fig],
        tool_trace_ids=[t1],
    )
    bad_res = audit_grounded_answer(bad_answer, ledger, user_question="PAK growth in 2023?")
    assert bad_res.passed is False
    assert any(v.code == "stage_b_unverified_number" for v in bad_res.violations)
