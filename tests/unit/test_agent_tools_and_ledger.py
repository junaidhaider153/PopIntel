"""Unit tests for Agent schemas, ToolEvidenceLedger, and deterministic tool wrappers (T5.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from tests.integration.test_api_phase3 import _build_synthetic_phase3_env

from popintel.agent.schemas import (
    EvidenceRef,
    GroundedAnswer,
    MethodologyCitation,
    ToolEvidenceLedger,
    VerifiedFigure,
)
from popintel.agent.tools import PopIntelAgentToolset
from popintel.db.store import PopIntelStore


def test_ledger_canonical_payload_immutability_and_strict_path_resolution() -> None:
    ledger = ToolEvidenceLedger()

    # Non-canonical payload (missing 'provenance') is rejected
    with pytest.raises(ValueError, match="canonical"):
        ledger.record_success("bad_tool", arguments={}, payload={"data": {"x": 1}})

    caller_payload: dict[str, Any] = {
        "data": {
            "is_sovereign_entity": True,
            "entries": [
                {
                    "iso3": "PAK",
                    "pop_end": 245_673_401.0,
                    "end_observation_type": "estimated",
                },
                {
                    "iso3": "JPN",
                    "pop_end": 124_370_947.0,
                    "end_observation_type": "estimated",
                },
            ],
        },
        "provenance": {
            "source_ids": ["un_wpp_2024"],
            "year_range": [2000, 2023],
            "observation_types": ["estimated"],
        },
    }
    tid = ledger.record_success(
        "compare_countries",
        arguments={"iso3_codes": ["PAK", "JPN"], "start_year": 2000, "end_year": 2023},
        payload=caller_payload,
    )
    assert tid == "t01_compare_countries"

    # Mutating caller's dict OR returned get_record() snapshot must NOT mutate ledger state
    caller_payload["data"]["entries"][0]["pop_end"] = -999.0
    snap = ledger.get_record(tid)
    snap.payload["data"]["entries"][1]["pop_end"] = -888.0

    # Resolve exact values AND verify innermost row ISO-3 context (Stage A anti-swap check)
    res_pak = ledger.resolve_json_path(tid, "data.entries[0].pop_end")
    assert res_pak.value == pytest.approx(245_673_401.0)
    assert res_pak.context.iso3_codes == ("PAK",)
    assert res_pak.context.years == (2000, 2023)
    assert res_pak.context.source_ids == ("un_wpp_2024",)

    res_jpn = ledger.resolve_json_path(tid, "data.entries[1].pop_end")
    assert res_jpn.value == pytest.approx(124_370_947.0)
    assert res_jpn.context.iso3_codes == ("JPN",)

    # Provenance fields resolve too
    res_yr = ledger.resolve_json_path(tid, "provenance.year_range[1]")
    assert res_yr.value == 2023.0

    # Negative list index strictly forbidden
    with pytest.raises(ValueError, match="Negative list index"):
        ledger.resolve_json_path(tid, "data.entries[-1].pop_end")

    # Out-of-bounds index raises IndexError
    with pytest.raises(IndexError):
        ledger.resolve_json_path(tid, "data.entries[5].pop_end")

    # Bool must NEVER masquerade as int/float
    with pytest.raises(TypeError, match="bool"):
        ledger.resolve_json_path(tid, "data.is_sovereign_entity")

    # Error trace recorded cleanly without corrupting prior valid traces, and refuses resolution
    err_tid = ledger.record_error(
        "get_country_profile",
        arguments={"iso3": "ZZZ"},
        error_code="unknown_country_code",
        error_message="Unknown ZZZ",
    )
    assert err_tid == "t02_get_country_profile"
    with pytest.raises(ValueError, match="error trace"):
        ledger.resolve_json_path(err_tid, "error.code")
    # Prior valid trace still intact
    assert ledger.resolve_json_path(tid, "data.entries[0].pop_end").value == pytest.approx(
        245_673_401.0
    )


def test_agent_toolset_all_tools_precomputed_diffs_and_typed_errors(tmp_path: Path) -> None:
    db_path, reports_dir = _build_synthetic_phase3_env(tmp_path)

    def _stub_rag(query: str, top_k: int) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": "un_wpp_2024_meth",
                "title": "UN WPP 2024 Methodology",
                "page_number": 12,
                "excerpt": f"Matched query: {query}",
                "score": 0.91,
            }
        ][:top_k]

    with PopIntelStore(db_path, read_only=True) as store:
        toolset = PopIntelAgentToolset(
            store,
            reports_dir=reports_dir,
            rag_search_fn=_stub_rag,
        )

        # 1. get_country_profile
        prof = toolset.get_country_profile("PAK", year=2023)
        assert prof["status"] == "ok"
        ev_pop = toolset.ledger.resolve_json_path(prof["tool_trace_id"], "data.total_population")
        assert ev_pop.value > 0.0
        assert ev_pop.context.iso3_codes == ("PAK",)
        assert 2023 in ev_pop.context.years

        # 2. compare_countries (pre-computed pairwise_deltas)
        cmp_res = toolset.compare_countries(["PAK", "JPN"], start_year=2000, end_year=2023)
        assert cmp_res["status"] == "ok"
        ev_delta = toolset.ledger.resolve_json_path(
            cmp_res["tool_trace_id"],
            "data.pairwise_deltas[0].annualized_growth_diff_pp",
        )
        assert ev_delta.context.iso3_codes == ("PAK", "JPN")

        # 3. decompose_demographic_momentum (pre-computed shares & contributions)
        mom = toolset.decompose_demographic_momentum("PAK", origin_year=2023, horizon_years=10)
        assert mom["status"] == "ok"
        ev_mom = toolset.ledger.resolve_json_path(
            mom["tool_trace_id"],
            "data.momentum_decomposition.momentum_contribution",
        )
        assert ev_mom.context.iso3_codes == ("PAK",)

        # 4. run_cohort_simulation
        sim = toolset.run_cohort_simulation(
            "PAK",
            origin_year=2023,
            horizon_years=10,
            tfr_target=2.1,
        )
        assert sim["status"] == "ok"
        ev_sim = toolset.ledger.resolve_json_path(sim["tool_trace_id"], "data.pop_target")
        assert ev_sim.value > 0.0

        # 5. predict_5y_growth (pre-computed ml_minus_persistence_pp & pi80/pi90 widths)
        pred = toolset.predict_5y_growth("PAK", origin_year=2018)
        assert pred["status"] == "ok"
        ev_pt = toolset.ledger.resolve_json_path(pred["tool_trace_id"], "data.point_estimate_pct")
        ev_diff = toolset.ledger.resolve_json_path(
            pred["tool_trace_id"],
            "data.ml_minus_persistence_pp",
        )
        ev_w90 = toolset.ledger.resolve_json_path(pred["tool_trace_id"], "data.pi90_width_pp")
        assert ev_w90.value >= 0.0
        assert ev_diff.value == pytest.approx(
            ev_pt.value - float(pred["data"]["persistence_baseline_pct"]),
            abs=1e-5,
        )

        # 6. find_demographic_twins (twin iso3 & observed <=2023 outcome context)
        twins = toolset.find_demographic_twins("PAK", reference_year=2023, top_k=2)
        assert twins["status"] == "ok"
        top_twin = twins["data"]["twins"][0]
        outcome = top_twin["observed_20y_outcome"]
        assert top_twin["twin_iso3"] != "PAK"
        assert outcome["outcome_end_year"] <= 2023
        ev_twin = toolset.ledger.resolve_json_path(
            twins["tool_trace_id"],
            "data.twins[0].observed_20y_outcome.tfr_delta",
        )
        assert ev_twin.context.years == (
            outcome["outcome_start_year"],
            outcome["outcome_end_year"],
        )
        assert ev_twin.context.iso3_codes == (top_twin["twin_iso3"],)

        # 7. search_methodology_docs
        rag = toolset.search_methodology_docs("demographic momentum", top_k=3)
        assert rag["status"] == "ok"
        assert rag["data"]["total_passages"] == 1

        # 8. get_country_trends & 9. get_ml_benchmarks
        trends = toolset.get_country_trends(
            "PAK", indicators=["tfr"], start_year=2015, end_year=2023
        )
        assert trends["status"] == "ok"
        ev_tr = toolset.ledger.resolve_json_path(
            trends["tool_trace_id"],
            "data.series[0].points[0].value",
        )
        assert ev_tr.value > 0.0

        bench = toolset.get_ml_benchmarks()
        assert bench["status"] == "ok"
        ev_bm = toolset.ledger.resolve_json_path(
            bench["tool_trace_id"],
            "data.sealed_holdout.holdout_results[0].metrics.mae_pp",
        )
        assert ev_bm.value >= 0.0

        # Typed error paths recorded cleanly without corrupting prior traces
        err_unknown = toolset.get_country_profile("ZZZ")
        assert err_unknown["status"] == "error"
        assert err_unknown["error"]["code"] == "unknown_country_code"

        err_proj = toolset.predict_5y_growth("PAK", origin_year=2024)
        assert err_proj["status"] == "error"
        assert err_proj["error"]["code"] == "projected_data_forbidden"

        err_bounds = toolset.run_cohort_simulation("PAK", tfr_target=12.0)
        assert err_bounds["status"] == "error"
        assert err_bounds["error"]["code"] == "input_out_of_bounds"

        assert len(toolset.ledger.trace_ids) == 12
        assert 2018 in toolset.ledger.collect_all_years()
        assert 2023 in toolset.ledger.collect_all_years()
        assert 10.0 in toolset.ledger.collect_all_input_numbers()


def test_grounded_answer_strict_schema() -> None:
    ans = GroundedAnswer(
        direct_answer="Pakistan had an estimated population of 245.7M in 2023.",
        key_figures=(
            VerifiedFigure(
                label="Pakistan 2023 population",
                value=245_673_401.0,
                unit="persons",
                country_iso3="PAK",
                year_or_range="2023",
                observation_type="estimated",
                source_id="un_wpp_2024",
                evidence_ref=EvidenceRef(
                    tool_trace_id="t01_get_country_profile",
                    json_path="data.total_population",
                ),
            ),
        ),
        methodology_citations=(
            MethodologyCitation(
                doc_id="un_wpp_2024_meth",
                title="UN WPP 2024 Methodology",
                page_number=12,
                excerpt="Jan-1 population stock convention.",
            ),
        ),
        assumptions=("UN WPP 2024 historical estimates end in 2023.",),
        limitations=("Single data vintage.",),
        audit_status="verified",
        tool_trace_ids=("t01_get_country_profile",),
    )
    assert ans.audit_status == "verified"

    with pytest.raises(ValidationError):
        GroundedAnswer(direct_answer="ok", unexpected_extra_field=123)  # type: ignore[call-arg]
