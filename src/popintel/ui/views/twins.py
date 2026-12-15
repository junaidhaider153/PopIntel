"""Screen 5: Historical Demographic Twins (Phase 3 / T4.8)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import ApiClientError, cached_demographic_twins
from popintel.ui.components import (
    HISTORICAL_CUTOFF_YEAR,
    build_twin_trajectories_figure,
    country_option_label,
    format_number,
    render_api_error,
    render_provenance_strip,
)


def _default_country_index(countries: list[dict[str, Any]], preferred_iso3: str = "PAK") -> int:
    for idx, item in enumerate(countries):
        if str(item.get("iso3", "")).upper() == preferred_iso3:
            return idx
    return 0


def render_twins(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 5: Historical Demographic Twin Finder (20-year observed analogs)."""
    st.header("Historical Demographic Twins")
    st.caption(
        "Matches a country's 20-year standardized trajectory (TFR, Median Age, Total Dependency "
        "Ratio, Urbanization %) against historical 20-year windows ending <= 2003 so every "
        "subsequent 20-year outcome is 100% observed (<= 2023). Own country is never listed."
    )

    if not countries:
        st.warning("No countries available in catalog.")
        return

    c1, c2, c3 = st.columns([2.2, 1.0, 0.9])
    with c1:
        selected = st.selectbox(
            "Target Country",
            options=countries,
            index=_default_country_index(countries, "PAK"),
            format_func=country_option_label,
            key="twins_country",
        )
    with c2:
        reference_year = int(
            st.number_input(
                "Reference End Year (<= 2023)",
                min_value=1979,
                max_value=HISTORICAL_CUTOFF_YEAR,
                value=HISTORICAL_CUTOFF_YEAR,
                step=1,
                key="twins_ref_year",
            )
        )
    with c3:
        top_k = int(
            st.slider(
                "Top-k Twins",
                min_value=1,
                max_value=5,
                value=3,
                step=1,
                key="twins_top_k",
            )
        )

    iso3 = str(selected["iso3"])
    try:
        with st.spinner(f"Finding historical demographic twins for {iso3}..."):
            twin_env = cached_demographic_twins(
                base_url,
                iso3,
                reference_year=reference_year,
                top_k=top_k,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        return

    data: dict[str, Any] = twin_env["data"]
    provenance: dict[str, Any] = twin_env.get("provenance") or {}

    st.info(str(data.get("disclaimer", "")))

    fig = build_twin_trajectories_figure(data)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What Happened to Each Twin Over the Next 20 Observed Years (<= 2023)")
    outcome_rows: list[dict[str, str]] = []
    for twin in list(data.get("twins") or []):
        o = twin["observed_20y_outcome"]
        gdp_str = (
            f"${float(o['gdp_per_capita_start']):,.0f} -> ${float(o['gdp_per_capita_end']):,.0f}"
            if (
                o.get("gdp_per_capita_start") is not None
                and o.get("gdp_per_capita_end") is not None
            )
            else "N/A (pre-1990 WB)"
        )
        outcome_rows.append(
            {
                "Rank": f"#{twin['rank']}",
                "Twin Country": f"{twin['twin_country_name']} ({twin['twin_iso3']})",
                "Match Window": f"{twin['window_start']}-{twin['window_end']}",
                "Distance": format_number(twin.get("distance_score"), decimals=4),
                "Outcome Window": f"{o['outcome_start_year']} -> {o['outcome_end_year']}",
                "TFR Change": (
                    f"{format_number(o.get('tfr_start'), decimals=2)} -> "
                    f"{format_number(o.get('tfr_end'), decimals=2)}"
                ),
                "Median Age": (
                    f"{format_number(o.get('median_age_start'), decimals=1)} -> "
                    f"{format_number(o.get('median_age_end'), decimals=1)} yr"
                ),
                "Working-Age %": (
                    f"{format_number(o.get('working_age_share_start_pct'), decimals=1)}% -> "
                    f"{format_number(o.get('working_age_share_end_pct'), decimals=1)}%"
                ),
                "Urban %": (
                    f"{format_number(o.get('urban_pct_start'), decimals=1)}% -> "
                    f"{format_number(o.get('urban_pct_end'), decimals=1)}%"
                ),
                "GDP/cap PPP": gdp_str,
                "Pop Change": (
                    f"{float(o['population_change_pct']):+.1f}%"
                    if o.get("population_change_pct") is not None
                    else "N/A"
                ),
            }
        )
    st.dataframe(outcome_rows, use_container_width=True, hide_index=True)

    render_provenance_strip(provenance)
