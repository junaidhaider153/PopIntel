"""Screen 2: Multi-Country Comparison (Slice 2)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import ApiClientError, cached_compare_countries
from popintel.ui.components import (
    DATA_MAX_YEAR,
    DATA_MIN_YEAR,
    HISTORICAL_CUTOFF_YEAR,
    build_comparison_figure,
    country_option_label,
    format_number,
    format_population,
    format_signed_population,
    format_source_badges,
    render_api_error,
    render_provenance_strip,
)


def _default_comparison_countries(countries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_iso = {str(c.get("iso3", "")).upper(): c for c in countries}
    defaults = [by_iso[code] for code in ("PAK", "JPN") if code in by_iso]
    if len(defaults) >= 2:
        return defaults
    return countries[:2]


def render_compare(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 2: Multi-Country Comparison (always pairs % and absolute change)."""
    st.header("Multi-Country Demographic Comparison")
    st.caption(
        "Compare 2 to 5 sovereign countries over any window. Percentage growth and absolute "
        "population change are always shown side-by-side."
    )

    if len(countries) < 2:
        st.warning("At least two countries are required for comparison.")
        return

    ctl1, ctl2, ctl3 = st.columns([2.6, 0.9, 0.9])
    with ctl1:
        selected = st.multiselect(
            "Select Countries (2 to 5)",
            options=countries,
            default=_default_comparison_countries(countries),
            max_selections=5,
            format_func=country_option_label,
            key="compare_countries_select",
        )
    with ctl2:
        start_year = int(
            st.number_input(
                "Start Year",
                min_value=DATA_MIN_YEAR,
                max_value=DATA_MAX_YEAR - 1,
                value=2000,
                step=1,
                key="compare_start_year",
            )
        )
    with ctl3:
        end_year = int(
            st.number_input(
                "End Year",
                min_value=DATA_MIN_YEAR + 1,
                max_value=DATA_MAX_YEAR,
                value=HISTORICAL_CUTOFF_YEAR,
                step=1,
                key="compare_end_year",
            )
        )

    if len(selected) < 2:
        st.info("Select at least 2 countries to run a comparison.")
        return

    if start_year >= end_year:
        st.warning("Start year must be strictly earlier than end year.")
        return

    iso3_tuple = tuple(str(item["iso3"]).upper() for item in selected)

    try:
        with st.spinner("Comparing selected countries..."):
            compare_env = cached_compare_countries(
                base_url,
                iso3_tuple,
                start_year=start_year,
                end_year=end_year,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        return

    data: dict[str, Any] = compare_env["data"]
    provenance: dict[str, Any] = compare_env.get("provenance") or {}
    entries: list[dict[str, Any]] = list(data.get("entries") or [])
    pairwise: list[dict[str, Any]] = list(data.get("pairwise_deltas") or [])
    caveats: list[str] = list(data.get("caveats") or [])

    if not entries:
        st.warning("No comparison entries returned for the selected parameters.")
        return

    if end_year > HISTORICAL_CUTOFF_YEAR:
        st.info(
            f"Comparison window ({start_year}-{end_year}) includes official UN WPP 2024 "
            "Medium projections after 2023."
        )

    # Mandatory dual % + absolute comparison table
    st.subheader(f"Relative & Absolute Change ({start_year}-{end_year})")
    table_rows: list[dict[str, str]] = []
    for entry in entries:
        table_rows.append(
            {
                "Country": f"{entry['country_name']} ({entry['iso3']})",
                f"Pop {start_year}": format_population(entry.get("pop_start")),
                f"Pop {end_year}": format_population(entry.get("pop_end")),
                "Absolute Change (persons)": format_signed_population(
                    entry.get("absolute_change_persons")
                ),
                "Total Change (%)": f"{float(entry['total_pct_change']):+.2f}%",
                "Annualized (%/yr)": f"{float(entry['annualized_growth_pct']):+.3f}%",
                "Growth Class": str(entry.get("growth_class", "")),
                f"TFR ({end_year})": format_number(entry.get("tfr_end"), decimals=2),
                f"Median Age ({end_year})": format_number(
                    entry.get("median_age_end"), decimals=1, suffix=" yr"
                ),
                "Types": (
                    f"{entry.get('start_observation_type', '?')} -> "
                    f"{entry.get('end_observation_type', '?')}"
                ),
            }
        )
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # Dual-panel chart (Annualized %/yr AND Absolute change side-by-side)
    source_badges = format_source_badges(list(provenance.get("source_ids") or ["un_wpp_2024"]))
    source_badge = ", ".join(source_badges) if source_badges else "UN WPP 2024"
    fig = build_comparison_figure(
        entries,
        start_year=start_year,
        end_year=end_year,
        source_badge=source_badge,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Pairwise deltas
    if pairwise:
        st.subheader("Pairwise Differences (Left minus Right)")
        pair_rows = [
            {
                "Pair": f"{p['left_iso3']} - {p['right_iso3']}",
                "Absolute Change Diff (persons)": format_signed_population(
                    p.get("absolute_change_diff_persons")
                ),
                "Annualized Growth Diff (pp/yr)": (
                    f"{float(p['annualized_growth_diff_pp']):+.3f} pp"
                ),
                "Total % Change Diff (pp)": f"{float(p['total_pct_change_diff_pp']):+.2f} pp",
            }
            for p in pairwise
        ]
        st.dataframe(pair_rows, use_container_width=True, hide_index=True)

    # Mandatory crude-rate age-structure caveat banner
    for caveat in caveats:
        st.info(caveat)

    render_provenance_strip(provenance)
