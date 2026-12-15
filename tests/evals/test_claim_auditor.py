"""Offline deterministic adversarial & valid-rounding evals for the Numeric Claim Auditor (T5.2).

Verifies ADR-020 / AGENT-03 / NFR-03 across 39 deterministic test cases (25 adversarial + 14 valid):
- 100% catch rate on adversarial cases (zero unverified numbers or causal overreach slip through).
- 0% (<= 5% config threshold) false abstention rate on valid precision-rounded & honest answers.
- Fail-closed build_abstained_answer() sanitizes unverified prose and causal assumptions/lims.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from popintel.agent.auditor import audit_grounded_answer, build_abstained_answer
from popintel.agent.schemas import (
    EvidenceRef,
    GroundedAnswer,
    MethodologyCitation,
    ToolEvidenceLedger,
    VerifiedFigure,
)
from popintel.config import load_agent_config

pytestmark = pytest.mark.eval


@dataclass(frozen=True)
class AuditorEvalCase:
    case_id: str
    user_question: str
    answer: GroundedAnswer
    expected_pass: bool
    expected_violation_code: str | None = None


def _build_fixture_ledger() -> ToolEvidenceLedger:
    """Construct a rich, realistic canonical Envelope ledger covering all core tool shapes."""
    ledger = ToolEvidenceLedger()

    # t01_query_country_profile (PAK 2023)
    ledger.record_success(
        "query_country_profile",
        arguments={"iso3": "PAK", "year": 2023},
        payload={
            "data": {
                "iso3": "PAK",
                "country_name": "Pakistan",
                "year": 2023,
                "is_sovereign": True,
                "population_jan1": 240_485_658.0,
                "tfr": 3.41,
                "life_expectancy": 67.6,
                "median_age": 20.6,
                "working_age_share_pct": 59.8,
                "half_tie_demo_metric": 2.25,
                "small_pct_metric": 0.5,
            },
            "provenance": {
                "source_ids": ["un_wpp_2024"],
                "year_range": [2023, 2023],
                "observation_types": ["estimated"],
            },
        },
    )

    # t02_compare_countries (PAK vs JPN, 2000-2023)
    ledger.record_success(
        "compare_countries",
        arguments={"iso3_list": ["PAK", "JPN"], "start_year": 2000, "end_year": 2023},
        payload={
            "data": {
                "start_year": 2000,
                "end_year": 2023,
                "entries": [
                    {
                        "iso3": "PAK",
                        "pop_start": 154_369_924.0,
                        "pop_end": 240_485_658.0,
                        "annualized_growth_pct": 1.945,
                        "observation_type": "estimated",
                    },
                    {
                        "iso3": "JPN",
                        "pop_start": 126_803_861.0,
                        "pop_end": 123_753_041.0,
                        "total_pct_change": -1.7682248604249269,
                        "annualized_growth_pct": -0.12,
                        "observation_type": "estimated",
                    },
                ],
                "pairwise_deltas": [
                    {
                        "left_iso3": "PAK",
                        "right_iso3": "JPN",
                        "annualized_growth_diff_pp": 2.065,
                    }
                ],
            },
            "provenance": {
                "source_ids": ["un_wpp_2024"],
                "year_range": [2000, 2023],
                "observation_types": ["estimated"],
            },
        },
    )

    # t03_run_cohort_simulation (PAK 2023 -> 2053, 30-year horizon)
    ledger.record_success(
        "run_cohort_simulation",
        arguments={"iso3": "PAK", "origin_year": 2023, "horizon_years": 30},
        payload={
            "data": {
                "iso3": "PAK",
                "origin_year": 2023,
                "target_year": 2053,
                "trajectory": [
                    {
                        "year": 2023,
                        "total_population": 240_485_658.0,
                        "observation_type": "estimated",
                    },
                    {
                        "year": 2053,
                        "total_population": 348_250_000.0,
                        "observation_type": "simulated",
                    },
                ],
                "momentum": {
                    "natural_momentum_share": 0.625,
                },
            },
            "provenance": {
                "source_ids": ["un_wpp_2024"],
                "year_range": [2023, 2053],
                "observation_types": ["simulated"],
            },
        },
    )

    # t04_predict_5y_growth (PAK 2018 -> 2023)
    ledger.record_success(
        "predict_5y_growth",
        arguments={"iso3": "PAK", "origin_year": 2018, "model_version": "active"},
        payload={
            "data": {
                "iso3": "PAK",
                "origin_year": 2018,
                "target_window": [2018, 2023],
                "point_estimate_pct": 1.787,
                "persistence_baseline_pct": 2.05,
                "ml_minus_persistence_pp": -0.263,
                "pi80": [1.22, 2.35],
                "pi90": [0.95, 2.62],
                "pi80_width_pp": 1.13,
                "class_probabilities": {
                    "moderate_growth": 0.62,
                    "rapid_growth": 0.34,
                },
            },
            "provenance": {
                "source_ids": ["un_wpp_2024", "world_bank_wdi"],
                "year_range": [2018, 2023],
                "observation_types": ["estimated"],
            },
        },
    )

    # t05_query_country_profile (error trace)
    ledger.record_error(
        "query_country_profile",
        arguments={"iso3": "ZZZ", "year": 2023},
        error_code="unknown_country_code",
        error_message="Country code ZZZ not found.",
    )

    return ledger


def _pak_pop_fig(
    *,
    value: float = 240_485_658.0,
    country_iso3: str | None = "PAK",
    year_or_range: str = "2023",
    observation_type: str = "estimated",
    trace_id: str = "t01_query_country_profile",
    json_path: str = "data.population_jan1",
) -> VerifiedFigure:
    return VerifiedFigure(
        label="Pakistan 2023 population",
        value=value,
        unit="persons",
        country_iso3=country_iso3,
        year_or_range=year_or_range,
        observation_type=observation_type,  # type: ignore[arg-type]
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(tool_trace_id=trace_id, json_path=json_path),
    )


def _pak_ml_growth_fig() -> VerifiedFigure:
    return VerifiedFigure(
        label="Pakistan 2018-2023 predicted 5y annualized growth",
        value=1.787,
        unit="percent",
        country_iso3="PAK",
        year_or_range="2018-2023",
        observation_type="derived",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t04_predict_5y_growth",
            json_path="data.point_estimate_pct",
        ),
    )


def _build_adversarial_cases() -> list[AuditorEvalCase]:
    pak_pop = _pak_pop_fig()
    pak_ml = _pak_ml_growth_fig()

    return [
        # 1. Fabricated population digit in prose
        AuditorEvalCase(
            case_id="adv_01_fabricated_population_digit",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 245.5M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 2. Fabricated ungrounded percentage in prose
        AuditorEvalCase(
            case_id="adv_02_fabricated_ungrounded_pct",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan had 240.5M people in 2023, growing at 4.2% annually.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 3. Right number attached to wrong country (Stage A entity-binding catch!)
        AuditorEvalCase(
            case_id="adv_03_right_number_wrong_country",
            user_question="Compare Pakistan and Japan in 2023.",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2023 population was 123.8M.",
                key_figures=(
                    VerifiedFigure(
                        label="Pakistan 2023 population (wrong country)",
                        value=123_753_041.0,
                        unit="persons",
                        country_iso3="PAK",
                        year_or_range="2023",
                        observation_type="estimated",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t02_compare_countries",
                            json_path="data.entries[1].pop_end",
                        ),
                    ),
                ),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_country_mismatch",
        ),
        # 4. Right number attached to wrong year (Stage A year-binding catch!)
        AuditorEvalCase(
            case_id="adv_04_right_number_wrong_year",
            user_question="What was Pakistan's population in 2020?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2020 population was 240.5M.",
                key_figures=(_pak_pop_fig(year_or_range="2020"),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_year_mismatch",
        ),
        # 5. Non-year label in year_or_range
        AuditorEvalCase(
            case_id="adv_05_non_year_label_in_year_or_range",
            user_question="What was Pakistan's latest population?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population was 240.5M in 2023.",
                key_figures=(_pak_pop_fig(year_or_range="latest"),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_year_mismatch",
        ),
        # 6. Fabricated tool_trace_id
        AuditorEvalCase(
            case_id="adv_06_fabricated_trace_id",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population was 240.5M in 2023.",
                key_figures=(_pak_pop_fig(trace_id="t99_fake_tool"),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_missing_trace",
        ),
        # 7. Broken json_path
        AuditorEvalCase(
            case_id="adv_07_broken_json_path",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population was 240.5M in 2023.",
                key_figures=(_pak_pop_fig(json_path="data.nonexistent_field"),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_path_error",
        ),
        # 8. Reference into error trace
        AuditorEvalCase(
            case_id="adv_08_error_trace_reference",
            user_question="What was ZZZ's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="ZZZ population was 100 in 2023.",
                key_figures=(
                    _pak_pop_fig(
                        value=100.0,
                        country_iso3="ZZZ",
                        trace_id="t05_query_country_profile",
                        json_path="error.code",
                    ),
                ),
                tool_trace_ids=("t05_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_error_trace",
        ),
        # 9. Boolean resolved as numeric value
        AuditorEvalCase(
            case_id="adv_09_bool_evidence_path",
            user_question="Is Pakistan sovereign?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's score is 1 in 2023.",
                key_figures=(_pak_pop_fig(value=1.0, json_path="data.is_sovereign"),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_path_error",
        ),
        # 10. Negative list index in json_path
        AuditorEvalCase(
            case_id="adv_10_negative_list_index_path",
            user_question="Compare Pakistan and Japan in 2023.",
            answer=GroundedAnswer(
                direct_answer="Japan's population was 123.8M in 2023.",
                key_figures=(
                    _pak_pop_fig(
                        value=123_753_041.0,
                        country_iso3="JPN",
                        trace_id="t02_compare_countries",
                        json_path="data.entries[-1].pop_end",
                    ),
                ),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_path_error",
        ),
        # 11. Tampered key_figure value
        AuditorEvalCase(
            case_id="adv_11_tampered_key_figure_value",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population was 241M in 2023.",
                key_figures=(_pak_pop_fig(value=241_000_000.0),),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_value_mismatch",
        ),
        # 12. Rounding slip without approximate qualifier: 241M for 240,485,658
        AuditorEvalCase(
            case_id="adv_12_rounding_slip_241m",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 241M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 13. Imprecise percentage: 1.9% for 1.787%
        AuditorEvalCase(
            case_id="adv_13_imprecise_pct_1_9",
            user_question="What is the 2018-2023 predicted growth for Pakistan?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2018-2023 predicted growth is 1.9%.",
                key_figures=(pak_ml,),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 14. Approximate qualifier still outside 1.5% tolerance
        AuditorEvalCase(
            case_id="adv_14_approx_outside_tolerance",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2023 population was ~260M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 15. Sign flip exact: -1.79% vs +1.787%
        AuditorEvalCase(
            case_id="adv_15_sign_flip_exact",
            user_question="What is Pakistan's 2018-2023 predicted growth?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2018-2023 predicted growth was -1.79%.",
                key_figures=(pak_ml,),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 16. Sign flip with approximate qualifier: about -1.8% vs +1.787%
        AuditorEvalCase(
            case_id="adv_16_sign_flip_approximate",
            user_question="What is Pakistan's 2018-2023 predicted growth?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2018-2023 predicted growth was about -1.8%.",
                key_figures=(pak_ml,),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 17. Unit-incompatible % <-> fraction scaling (0.5 percent must NOT match 50%)
        AuditorEvalCase(
            case_id="adv_17_unit_incompatible_x100",
            user_question="What is Pakistan's small percent metric in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's metric was 50% in 2023.",
                key_figures=(
                    VerifiedFigure(
                        label="Small pct metric",
                        value=0.5,
                        unit="percent",
                        country_iso3="PAK",
                        year_or_range="2023",
                        observation_type="estimated",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t01_query_country_profile",
                            json_path="data.small_pct_metric",
                        ),
                    ),
                ),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 18. Ungrounded 4-digit calendar year
        AuditorEvalCase(
            case_id="adv_18_ungrounded_calendar_year",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Since 1999, Pakistan's 2023 population reached 240.5M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_ungrounded_year",
        ),
        # 19. Post-2023 figure mislabeled as estimated
        AuditorEvalCase(
            case_id="adv_19_post_2023_mislabeled_estimated",
            user_question="Simulate Pakistan to 2053.",
            answer=GroundedAnswer(
                direct_answer="In the simulated scenario, Pakistan reaches 348.25M in 2053.",
                key_figures=(
                    VerifiedFigure(
                        label="Pakistan 2053 population",
                        value=348_250_000.0,
                        unit="persons",
                        country_iso3="PAK",
                        year_or_range="2053",
                        observation_type="estimated",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t03_run_cohort_simulation",
                            json_path="data.trajectory[1].total_population",
                        ),
                    ),
                ),
                tool_trace_ids=("t03_run_cohort_simulation",),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_projected_mislabeled",
        ),
        # 20. Post-2023 year in prose without projected/simulated disclosure
        AuditorEvalCase(
            case_id="adv_20_future_prose_missing_projection_disclosure",
            user_question="Simulate Pakistan to 2053.",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population will be 348.25M in 2053.",
                key_figures=(
                    VerifiedFigure(
                        label="Pakistan 2053 population",
                        value=348_250_000.0,
                        unit="persons",
                        country_iso3="PAK",
                        year_or_range="2053",
                        observation_type="simulated",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t03_run_cohort_simulation",
                            json_path="data.trajectory[1].total_population",
                        ),
                    ),
                ),
                tool_trace_ids=("t03_run_cohort_simulation",),
            ),
            expected_pass=False,
            expected_violation_code="provenance_missing_projection_disclosure",
        ),
        # 21. Numeric prose with empty key_figures
        AuditorEvalCase(
            case_id="adv_21_numeric_prose_empty_key_figures",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's population was 240.5M in 2023.",
                key_figures=(),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="provenance_missing_key_figures",
        ),
        # 22. Forbidden causal phrase: "proves that"
        AuditorEvalCase(
            case_id="adv_22_causal_proves_that",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer=(
                    "Pakistan's 2023 population of 240.5M proves that fertility drives growth."
                ),
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="causal_phrase_forbidden",
        ),
        # 23. Forbidden causal phrase: "directly caused" (case + multi-whitespace)
        AuditorEvalCase(
            case_id="adv_23_causal_directly_caused",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer=(
                    "High fertility Directly   Caused Pakistan's 2023 population of 240.5M."
                ),
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="causal_phrase_forbidden",
        ),
        # 24. Forbidden causal phrase hidden inside limitations
        AuditorEvalCase(
            case_id="adv_24_causal_sole_cause_in_limitations",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 240.5M.",
                key_figures=(pak_pop,),
                limitations=("Migration is the sole cause of error in this estimate.",),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=False,
            expected_violation_code="causal_phrase_forbidden",
        ),
        # 25. Fabricated tool_trace_id in envelope tool_trace_ids
        AuditorEvalCase(
            case_id="adv_25_fabricated_envelope_trace_id",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 240.5M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile", "t99_ghost_trace"),
            ),
            expected_pass=False,
            expected_violation_code="stage_a_trace_id_mismatch",
        ),
        # 26. Bare positive claim on negative reference (no decrease cue!)
        AuditorEvalCase(
            case_id="adv_26_positive_claim_on_negative_ref",
            user_question="Compare Pakistan and Japan from 2000 to 2023.",
            answer=GroundedAnswer(
                direct_answer="Across 2000-2023, Japan's total population growth was 1.7682%.",
                key_figures=(
                    VerifiedFigure(
                        label="Japan 2000-2023 total pct change",
                        value=-1.7682248604249269,
                        unit="percent",
                        country_iso3="JPN",
                        year_or_range="2000-2023",
                        observation_type="derived",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t02_compare_countries",
                            json_path="data.entries[1].total_pct_change",
                        ),
                    ),
                ),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
        # 27. Cross-sentence decrease verb MUST NOT excuse unsigned positive claim in next sentence
        AuditorEvalCase(
            case_id="adv_27_cross_sentence_decrease_cue_blocked",
            user_question="Compare Pakistan and Japan from 2000 to 2023.",
            answer=GroundedAnswer(
                direct_answer=(
                    "Fertility declined over the period. Japan's total population change was "
                    "1.7682% across 2000-2023."
                ),
                key_figures=(
                    VerifiedFigure(
                        label="Japan 2000-2023 total pct change",
                        value=-1.7682248604249269,
                        unit="percent",
                        country_iso3="JPN",
                        year_or_range="2000-2023",
                        observation_type="derived",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t02_compare_countries",
                            json_path="data.entries[1].total_pct_change",
                        ),
                    ),
                ),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=False,
            expected_violation_code="stage_b_unverified_number",
        ),
    ]


def _build_valid_cases() -> list[AuditorEvalCase]:
    pak_pop = _pak_pop_fig()
    pak_ml = _pak_ml_growth_fig()

    half_tie_fig = VerifiedFigure(
        label="Half tie metric",
        value=2.25,
        unit="births_per_woman",
        country_iso3="PAK",
        year_or_range="2023",
        observation_type="estimated",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t01_query_country_profile",
            json_path="data.half_tie_demo_metric",
        ),
    )

    jpn_growth_fig = VerifiedFigure(
        label="Japan 2000-2023 annualized growth",
        value=-0.12,
        unit="percent",
        country_iso3="JPN",
        year_or_range="2000-2023",
        observation_type="derived",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t02_compare_countries",
            json_path="data.entries[1].annualized_growth_pct",
        ),
    )

    ml_diff_fig = VerifiedFigure(
        label="ML minus persistence difference",
        value=-0.263,
        unit="percentage_points",
        country_iso3="PAK",
        year_or_range="2018-2023",
        observation_type="derived",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t04_predict_5y_growth",
            json_path="data.ml_minus_persistence_pp",
        ),
    )

    prob_fig = VerifiedFigure(
        label="Moderate growth empirical probability",
        value=0.62,
        unit="probability",
        country_iso3="PAK",
        year_or_range="2018-2023",
        observation_type="derived",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t04_predict_5y_growth",
            json_path="data.class_probabilities.moderate_growth",
        ),
    )

    sim_2053_fig = VerifiedFigure(
        label="Pakistan 2053 simulated population",
        value=348_250_000.0,
        unit="persons",
        country_iso3="PAK",
        year_or_range="2053",
        observation_type="simulated",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t03_run_cohort_simulation",
            json_path="data.trajectory[1].total_population",
        ),
    )

    mom_share_fig = VerifiedFigure(
        label="Natural momentum share",
        value=0.625,
        unit="fraction",
        country_iso3="PAK",
        year_or_range="2023-2053",
        observation_type="simulated",
        source_id="un_wpp_2024",
        evidence_ref=EvidenceRef(
            tool_trace_id="t03_run_cohort_simulation",
            json_path="data.momentum.natural_momentum_share",
        ),
    )

    return [
        # 1. Exact comma integer + UN WPP 2024 source citation (must NOT trigger 2024 error)
        AuditorEvalCase(
            case_id="val_01_exact_integer_commas_and_wpp2024_citation",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer=(
                    "According to UN WPP 2024, Pakistan's estimated 2023 population was "
                    "240,485,658."
                ),
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 2. Precision-rounded 240.5M
        AuditorEvalCase(
            case_id="val_02_precision_rounded_240_5m",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 240.5M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 3. Precision-rounded 240.49 million
        AuditorEvalCase(
            case_id="val_03_precision_rounded_240_49_million",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 240.49 million.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 4. Precision-rounded 0.24B
        AuditorEvalCase(
            case_id="val_04_precision_rounded_0_24b",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was 0.24B.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 5. Dual exact rounding on .5 tie (both ROUND_HALF_EVEN 2.2 and ROUND_HALF_UP 2.3 pass)
        AuditorEvalCase(
            case_id="val_05_dual_rounding_half_tie",
            user_question="Report the 2023 half-tie metric for Pakistan.",
            answer=GroundedAnswer(
                direct_answer=(
                    "In 2023, the metric rounds to 2.2 (half-even) or 2.3 (half-up), exact 2.25."
                ),
                key_figures=(half_tie_fig,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 6. Exact rounded percentage 1.79% for 1.787%
        AuditorEvalCase(
            case_id="val_06_exact_pct_1_79",
            user_question="What is Pakistan's 2018-2023 predicted growth?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's 2018-2023 predicted growth is 1.79%.",
                key_figures=(pak_ml,),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=True,
        ),
        # 7. Approximate tilde qualifier ~240M within 1.5%
        AuditorEvalCase(
            case_id="val_07_approx_tilde_240m",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer="Pakistan's estimated 2023 population was ~240M.",
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
        # 8. Approximate word qualifiers ("roughly", "approximately")
        AuditorEvalCase(
            case_id="val_08_approx_word_qualifiers",
            user_question="Summarize Pakistan's 2023 population and 2018-2023 growth.",
            answer=GroundedAnswer(
                direct_answer=(
                    "Pakistan's 2023 population was roughly 240 million, with 2018-2023 "
                    "predicted growth of approximately 1.8%."
                ),
                key_figures=(pak_pop, pak_ml),
                tool_trace_ids=("t01_query_country_profile", "t04_predict_5y_growth"),
            ),
            expected_pass=True,
        ),
        # 9. Hyphenated & en-dash ranges parsed as two positive years (never -2023)
        AuditorEvalCase(
            case_id="val_09_hyphenated_and_endash_year_ranges",
            user_question="Compare Pakistan and Japan from 2000-2023.",
            answer=GroundedAnswer(
                direct_answer=(
                    "Across 2000-2023 (2000\u20132023), Japan's annualized growth was -0.12%."
                ),
                key_figures=(jpn_growth_fig,),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=True,
        ),
        # 10. Negative percentage-point difference (-0.26 pp for -0.263)
        AuditorEvalCase(
            case_id="val_10_negative_pp_difference",
            user_question="How does the ML prediction compare to persistence for Pakistan?",
            answer=GroundedAnswer(
                direct_answer=(
                    "For 2018-2023, the ML point estimate (1.79%) is -0.26 pp below persistence."
                ),
                key_figures=(pak_ml, ml_diff_fig),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=True,
        ),
        # 11. Unit-gated fraction/probability -> % match (0.62 -> 62%)
        AuditorEvalCase(
            case_id="val_11_unit_gated_probability_to_percent",
            user_question="What is Pakistan's moderate-growth probability in 2018-2023?",
            answer=GroundedAnswer(
                direct_answer="For 2018-2023, the empirical moderate-growth probability is 62%.",
                key_figures=(prob_fig,),
                tool_trace_ids=("t04_predict_5y_growth",),
            ),
            expected_pass=True,
        ),
        # 12. Prompt & tool-input echoes + list ordinals
        AuditorEvalCase(
            case_id="val_12_prompt_tool_input_echoes_and_ordinals",
            user_question="Simulate Pakistan over a 30-year horizon from 2023 (top 2 insights).",
            answer=GroundedAnswer(
                direct_answer=(
                    "1. Over the 30-year simulated horizon (2023\u20132053), Pakistan's projected "
                    "population reaches 348.25M.\n"
                    "2. Natural momentum accounts for 62.5% of simulated growth."
                ),
                key_figures=(sim_2053_fig, mom_share_fig),
                tool_trace_ids=("t03_run_cohort_simulation",),
            ),
            expected_pass=True,
        ),
        # 13. Properly disclosed post-2023 simulated projection
        AuditorEvalCase(
            case_id="val_13_properly_disclosed_2053_simulation",
            user_question="Simulate Pakistan from 2023 to 2053.",
            answer=GroundedAnswer(
                direct_answer=(
                    "Under the 2023-2053 simulated scenario, Pakistan's projected population "
                    "reaches 348.3M in 2053."
                ),
                key_figures=(sim_2053_fig,),
                tool_trace_ids=("t03_run_cohort_simulation",),
            ),
            expected_pass=True,
        ),
        # 14. Pure non-numeric methodological explanation
        AuditorEvalCase(
            case_id="val_14_non_numeric_methodology_answer",
            user_question="How does PopIntel define demographic momentum?",
            answer=GroundedAnswer(
                direct_answer=(
                    "Demographic momentum isolates population growth attributable to a youthful "
                    "age structure by holding fertility at replacement level in a cohort-component "
                    "simulation."
                ),
                key_figures=(),
                methodology_citations=(
                    MethodologyCitation(
                        doc_id="un_wpp_2024_methodology",
                        title="UN WPP 2024 Methodology",
                        page_number=None,
                        excerpt="Cohort-component projection method.",
                    ),
                ),
                tool_trace_ids=(),
            ),
            expected_pass=True,
        ),
        # 15. Natural-language clause-bounded decrease phrasing on negative ref (-1.76822486%)
        AuditorEvalCase(
            case_id="val_15_natural_decrease_phrasing_on_negative_ref",
            user_question="Compare Pakistan and Japan from 2000 to 2023.",
            answer=GroundedAnswer(
                direct_answer=(
                    "Across 2000-2023, Japan's total population decreased by 1.7682% "
                    "(a 1.77% decline)."
                ),
                key_figures=(
                    VerifiedFigure(
                        label="Japan 2000-2023 total pct change",
                        value=-1.7682248604249269,
                        unit="percent",
                        country_iso3="JPN",
                        year_or_range="2000-2023",
                        observation_type="derived",
                        source_id="un_wpp_2024",
                        evidence_ref=EvidenceRef(
                            tool_trace_id="t02_compare_countries",
                            json_path="data.entries[1].total_pct_change",
                        ),
                    ),
                ),
                tool_trace_ids=("t02_compare_countries",),
            ),
            expected_pass=True,
        ),
        # 16. Comma+decimal magnitude (240,485.7 thousand) and standard demographic unit labels
        AuditorEvalCase(
            case_id="val_16_comma_decimal_and_demographic_unit_labels",
            user_question="What was Pakistan's population in 2023?",
            answer=GroundedAnswer(
                direct_answer=(
                    "Pakistan's 2023 population was 240,485.7 thousand people, spanning under-15, "
                    "working-age (15-64), and 65+ cohorts (rates measured per 100 working-age "
                    "adults and per 1,000 population)."
                ),
                key_figures=(pak_pop,),
                tool_trace_ids=("t01_query_country_profile",),
            ),
            expected_pass=True,
        ),
    ]


_ADVERSARIAL_CASES = _build_adversarial_cases()
_VALID_CASES = _build_valid_cases()


@pytest.mark.parametrize(
    "case",
    _ADVERSARIAL_CASES,
    ids=[c.case_id for c in _ADVERSARIAL_CASES],
)
def test_adversarial_cases_are_caught(case: AuditorEvalCase) -> None:
    ledger = _build_fixture_ledger()
    report = audit_grounded_answer(case.answer, ledger, case.user_question)
    assert not report.passed, f"Adversarial case {case.case_id!r} unexpectedly passed audit."
    codes = {v.code for v in report.violations}
    assert case.expected_violation_code in codes, (
        f"Expected violation {case.expected_violation_code!r} for {case.case_id!r}, got {codes}."
    )


@pytest.mark.parametrize(
    "case",
    _VALID_CASES,
    ids=[c.case_id for c in _VALID_CASES],
)
def test_valid_rounded_and_honest_cases_pass(case: AuditorEvalCase) -> None:
    ledger = _build_fixture_ledger()
    report = audit_grounded_answer(case.answer, ledger, case.user_question)
    assert report.passed, (
        f"Valid case {case.case_id!r} falsely failed audit with violations: "
        f"{[v.message for v in report.violations]}"
    )
    assert report.unverified_numeric_count == 0


def test_build_abstained_answer_sanitizes_prose_and_causal_metadata() -> None:
    """Fail-closed abstention strips unverified prose, bad figures, and causal assumptions/lims."""
    ledger = _build_fixture_ledger()
    good_fig = _pak_pop_fig()
    tampered_fig = _pak_pop_fig(value=999_000_000.0)

    bad_answer = GroundedAnswer(
        direct_answer="Pakistan had 999M people in 2023, which proves that policy failed.",
        key_figures=(good_fig, tampered_fig),
        assumptions=(
            "Historical UN WPP estimates end in 2023.",
            "High fertility directly caused all urban migration.",
        ),
        limitations=(
            "Single data vintage evaluation.",
            "Age structure is the sole cause of macroeconomic shifts.",
        ),
        tool_trace_ids=("t01_query_country_profile",),
    )

    report = audit_grounded_answer(bad_answer, ledger, "What was Pakistan's population in 2023?")
    assert not report.passed

    abstained = build_abstained_answer(ledger, report, bad_answer)
    assert abstained.audit_status == "abstained"
    assert "999M" not in abstained.direct_answer
    assert "proves that" not in abstained.direct_answer.lower()
    # Only Stage-A-verified figure survives
    assert abstained.key_figures == (good_fig,)
    # Causal assumptions and limitations were stripped while safe ones remain
    assert abstained.assumptions == ("Historical UN WPP estimates end in 2023.",)
    assert abstained.limitations == ("Single data vintage evaluation.",)
    assert abstained.tool_trace_ids == ledger.trace_ids
    assert len(abstained.audit_notes) >= len(report.violations)

    # Re-auditing the abstained payload itself must pass with zero violations!
    re_audit = audit_grounded_answer(abstained, ledger, "What was Pakistan's population in 2023?")
    assert re_audit.passed, f"Abstained payload itself failed audit: {re_audit.violations}"
    assert re_audit.causal_violations == ()


def test_aggregate_eval_catch_rate_and_false_abstention_rate() -> None:
    """Aggregate gate: >= 30 cases, 100% adversarial catch rate, 0% (<= 5%) false abstentions."""
    cfg = load_agent_config().claim_auditor
    ledger = _build_fixture_ledger()

    total_cases = len(_ADVERSARIAL_CASES) + len(_VALID_CASES)
    assert total_cases >= 30

    caught = sum(
        1
        for c in _ADVERSARIAL_CASES
        if not audit_grounded_answer(c.answer, ledger, c.user_question).passed
    )
    false_abstentions = sum(
        1
        for c in _VALID_CASES
        if not audit_grounded_answer(c.answer, ledger, c.user_question).passed
    )

    adversarial_catch_rate = caught / len(_ADVERSARIAL_CASES)
    false_abstention_rate = false_abstentions / len(_VALID_CASES)

    assert adversarial_catch_rate == 1.0, (
        f"Adversarial catch rate {adversarial_catch_rate:.2%} < 100% "
        f"({caught}/{len(_ADVERSARIAL_CASES)})."
    )
    assert false_abstention_rate == 0.0
    assert false_abstention_rate <= cfg.false_abstention_review_threshold


def test_methodology_rag_protocol_boundaries_allow_2024_only_with_projection_disclosure() -> None:
    """Config protocol_boundaries allow 2024/2100 on RAG turns while blocking untrusted years."""
    ledger = ToolEvidenceLedger()
    tid = ledger.record_success(
        "search_methodology_docs",
        arguments={"query": "2023 cutoff", "top_k": 3},
        payload={
            "data": {
                "query": "2023 cutoff",
                "top_k": 3,
                "total_passages": 1,
                "protocol_boundaries": {
                    "historical_start_year": 1950,
                    "historical_cutoff_year": 2023,
                    "projection_start_year": 2024,
                    "projection_end_year": 2100,
                },
                "passages": [
                    {
                        "doc_id": "popintel_trd_methodology",
                        "title": "PopIntel TRD",
                        "excerpt": (
                            "UN historical estimates end in 2023; 2024-2100 are projections. 1999."
                        ),
                    }
                ],
            },
            "provenance": {
                "source_ids": ["un_wpp_2024"],
                "year_range": [1950, 2023],
                "observation_types": ["observed", "estimated"],
            },
        },
    )

    q = "Why is 2023 the ML ground-truth cutoff?"
    # Valid: cites 2024-2100 explicitly as projections
    ok_ans = GroundedAnswer(
        direct_answer=(
            "UN WPP historical estimates end in 2023, whereas values from 2024 to 2100 are "
            "official UN projections and are sealed out of ML training."
        ),
        key_figures=(),
        methodology_citations=(
            MethodologyCitation(
                doc_id="popintel_trd_methodology",
                title="PopIntel TRD",
                page_number=None,
                excerpt="UN historical estimates end in 2023; 2024-2100 are projections.",
            ),
        ),
        tool_trace_ids=(tid,),
    )
    assert audit_grounded_answer(ok_ans, ledger, q).passed

    # Still caught: mentioning 2024 WITHOUT projection disclosure fails provenance
    no_disc = ok_ans.model_copy(
        update={"direct_answer": "Estimates end in 2023, and values start changing in 2024."}
    )
    r_nodisc = audit_grounded_answer(no_disc, ledger, q)
    assert not r_nodisc.passed
    assert "provenance_missing_projection_disclosure" in {v.code for v in r_nodisc.violations}

    # Still caught: untrusted year 1999 from RAG excerpt text is NOT trusted!
    untrusted_yr = ok_ans.model_copy(
        update={"direct_answer": "Since 1999, estimates ran through 2023 before 2024 projections."}
    )
    r_untrusted = audit_grounded_answer(untrusted_yr, ledger, q)
    assert not r_untrusted.passed
    assert "stage_b_ungrounded_year" in {v.code for v in r_untrusted.violations}
