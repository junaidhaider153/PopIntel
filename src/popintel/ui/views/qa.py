"""Screen 7: Evidence-Grounded AI Q&A (API-only via POST /v1/ask, T5.4 / UI-01)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import ApiClientError, PopIntelApiClient
from popintel.ui.components import render_api_error, render_provenance_strip

_EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Compare Pakistan (PAK) and Japan (JPN) population growth from 2000 to 2023.",
    "What is Pakistan's (PAK) demographic momentum decomposition over a 30-year horizon from 2023?",
    "What is the active ML 5-year annualized growth prediction for Pakistan (PAK) from 2018?",
    "Find Pakistan's (PAK) top 3 historical demographic twins as of 2023.",
    "What was the 2023 population of country code ZZZ?",
)

_ASK_HTTP_TIMEOUT_SECONDS = 120.0


def _render_audit_badge(status: str, *, repair_attempted: bool) -> None:
    if status == "verified":
        st.success(
            "Audit Status: **VERIFIED** — Every figure is bound to deterministic tool outputs "
            "and passed the two-stage Numeric Claim Auditor."
        )
    elif status == "repaired_verified":
        st.warning(
            "Audit Status: **REPAIRED & VERIFIED** — Initial draft triggered a claim-audit "
            "violation and passed deterministic verification after targeted repair."
        )
    else:
        suffix = " (after repair attempt)" if repair_attempted else ""
        st.error(
            f"Audit Status: **ABSTAINED**{suffix} — Fail-closed policy active. Unverified "
            "free-text claims were stripped; inspect the verified figures table and audit notes "
            "below."
        )


def _format_figure_rows(key_figures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fig in key_figures:
        ev = fig.get("evidence_ref") or {}
        trace_id = str(ev.get("tool_trace_id", ""))
        json_path = str(ev.get("json_path", ""))
        rows.append(
            {
                "Label": str(fig.get("label", "")),
                "Value": fig.get("value"),
                "Unit": str(fig.get("unit", "")),
                "Country": str(fig.get("country_iso3") or "Global"),
                "Year / Range": str(fig.get("year_or_range", "")),
                "Type": str(fig.get("observation_type", "")),
                "Source": str(fig.get("source_id", "")),
                "Evidence Ref": f"{trace_id}:{json_path}" if trace_id else "",
            }
        )
    return rows


def render_qa(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 7: Evidence-Grounded AI Q&A over POST /v1/ask."""
    _ = countries  # Kept for uniform screen signature; Q&A resolves entities via API tools.

    st.title("Evidence-Grounded AI Q&A")
    st.caption(
        "Ask demographic questions backed by PopIntel's deterministic DuckDB, Leslie simulator, "
        "and ML benchmark tools. Every response is checked unconditionally by the two-stage "
        "Numeric Claim Auditor."
    )

    if "qa_question_input" not in st.session_state:
        st.session_state["qa_question_input"] = _EXAMPLE_QUESTIONS[0]
    if "qa_last_response" not in st.session_state:
        st.session_state["qa_last_response"] = None
    if "qa_last_question" not in st.session_state:
        st.session_state["qa_last_question"] = ""

    with st.expander("Sample Questions", expanded=False):
        for idx, sample in enumerate(_EXAMPLE_QUESTIONS):
            if st.button(sample, key=f"qa_sample_{idx}", use_container_width=True):
                st.session_state["qa_question_input"] = sample
                st.rerun()

    with st.form("qa_ask_form", clear_on_submit=False):
        question = st.text_area(
            "Demographic Question",
            key="qa_question_input",
            height=90,
            placeholder=(
                "e.g. Compare Pakistan (PAK) and Japan (JPN) population growth from 2000 to 2023."
            ),
        )
        col_opt, col_btn = st.columns([3, 1])
        with col_opt:
            include_trace = st.checkbox("Include tool execution trace", value=True)
        with col_btn:
            submitted = st.form_submit_button(
                "Ask PopIntel", type="primary", use_container_width=True
            )

    if submitted:
        cleaned = question.strip()
        if len(cleaned) < 3:
            st.warning("Please enter a question with at least 3 characters.")
        else:
            client = PopIntelApiClient(base_url=base_url)
            with st.spinner("Running deterministic tools and Numeric Claim Auditor..."):
                try:
                    envelope = client.ask_question(
                        cleaned,
                        include_tool_trace=include_trace,
                        timeout=_ASK_HTTP_TIMEOUT_SECONDS,
                    )
                    st.session_state["qa_last_response"] = envelope
                    st.session_state["qa_last_question"] = cleaned
                except ApiClientError as exc:
                    render_api_error(exc)
                    return

    saved_envelope: Any = st.session_state.get("qa_last_response")
    if not isinstance(saved_envelope, dict):
        st.info("Submit a question above to run an evidence-grounded, claim-audited answer.")
        return

    data: dict[str, Any] = dict(saved_envelope.get("data") or {})
    provenance: dict[str, Any] = dict(saved_envelope.get("provenance") or {})

    st.divider()
    if st.session_state.get("qa_last_question"):
        st.markdown(f"**Question:** {st.session_state['qa_last_question']}")

    audit_status = str(data.get("audit_status", "abstained"))
    repair_attempted = bool(data.get("repair_attempted", False))
    _render_audit_badge(audit_status, repair_attempted=repair_attempted)

    meta_cols = st.columns(3)
    meta_cols[0].metric("Audit Status", audit_status)
    meta_cols[1].metric(
        "Provider / Model", f"{data.get('provider_used', '?')} / {data.get('model_used', '?')}"
    )
    meta_cols[2].metric("Output Mode", str(data.get("output_mode_used", "tool")))

    st.subheader("Answer")
    st.markdown(str(data.get("direct_answer", "")))

    key_figures: list[dict[str, Any]] = list(data.get("key_figures") or [])
    st.subheader(f"Verified Key Figures ({len(key_figures)})")
    if key_figures:
        st.dataframe(_format_figure_rows(key_figures), use_container_width=True, hide_index=True)
    else:
        st.caption("No verified numeric figures attached to this response.")

    audit_notes: list[str] = list(data.get("audit_notes") or [])
    if audit_notes:
        with st.expander(
            f"Audit Notes ({len(audit_notes)})", expanded=(audit_status != "verified")
        ):
            for note in audit_notes:
                st.markdown(f"- {note}")

    citations: list[dict[str, Any]] = list(data.get("methodology_citations") or [])
    if citations:
        with st.expander(f"Methodology Citations ({len(citations)})", expanded=False):
            for cit in citations:
                page = cit.get("page_number")
                page_txt = f" (p. {page})" if page is not None else ""
                title = cit.get("title", cit.get("doc_id", "Source"))
                excerpt = cit.get("excerpt", "")
                st.markdown(f"- **{title}**{page_txt}: {excerpt}")

    assumptions: list[str] = list(data.get("assumptions") or [])
    limitations: list[str] = list(data.get("limitations") or [])
    if assumptions or limitations:
        col_a, col_l = st.columns(2)
        with col_a:
            st.markdown("**Assumptions**")
            if assumptions:
                for item in assumptions:
                    st.markdown(f"- {item}")
            else:
                st.caption("None reported.")
        with col_l:
            st.markdown("**Limitations & Epistemic Caveats**")
            if limitations:
                for item in limitations:
                    st.markdown(f"- {item}")
            else:
                st.caption(
                    "Statistical associations and deterministic scenario math only; non-causal."
                )

    tool_traces: list[dict[str, Any]] = list(data.get("tool_traces") or [])
    if tool_traces:
        with st.expander(f"Tool Execution Trace ({len(tool_traces)} calls)", expanded=False):
            trace_rows = [
                {
                    "Trace ID": str(t.get("tool_trace_id", "")),
                    "Tool": str(t.get("tool_name", "")),
                    "Status": str(t.get("status", "")),
                    "Error Code": str(t.get("error_code") or ""),
                    "Arguments": str(t.get("arguments") or {}),
                }
                for t in tool_traces
            ]
            st.dataframe(trace_rows, use_container_width=True, hide_index=True)

    render_provenance_strip(provenance)
