"""Screen 1: Country Deep-Dive & Demographic Momentum (Slice 2)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import (
    ApiClientError,
    cached_baseline_simulation,
    cached_country_profile,
    cached_country_trends,
)
from popintel.ui.components import (
    DATA_MAX_YEAR,
    DATA_MIN_YEAR,
    HISTORICAL_CUTOFF_YEAR,
    INDICATOR_LABELS,
    build_momentum_figure,
    build_pyramid_figure,
    build_trend_figure,
    country_option_label,
    format_number,
    format_population,
    format_source_badges,
    render_api_error,
    render_empty_indicator_state,
    render_provenance_strip,
)

_DEFAULT_TREND_INDICATORS: tuple[str, ...] = ("population_total", "tfr", "median_age")
_SELECTABLE_TREND_INDICATORS: tuple[str, ...] = (
    "population_total",
    "tfr",
    "median_age",
    "life_expectancy_both",
    "net_migration_rate_per_1000",
    "urban_population_pct",
    "gdp_per_capita_ppp_const",
    "wb_tfr",
    "wb_population_total",
)


def _default_country_index(countries: list[dict[str, Any]], preferred_iso3: str = "PAK") -> int:
    for idx, item in enumerate(countries):
        if str(item.get("iso3", "")).upper() == preferred_iso3:
            return idx
    return 0


def render_deep_dive(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 1: Country Deep-Dive & Momentum."""
    st.header("Country Deep-Dive & Demographic Momentum")
    st.caption(
        "Historical UN WPP 2024 estimates end in 2023 (solid lines); 2024+ values are "
        "official UN Medium projections (dashed lines + shaded band)."
    )

    if not countries:
        st.warning("No countries available in the catalog. Verify data ingestion.")
        return

    ctl_col1, ctl_col2, ctl_col3 = st.columns([2.2, 1.0, 1.2])
    with ctl_col1:
        default_idx = _default_country_index(countries, "PAK")
        selected_country = st.selectbox(
            "Country",
            options=countries,
            index=default_idx,
            format_func=country_option_label,
            key="deep_dive_country",
        )
    with ctl_col2:
        selected_year = int(
            st.number_input(
                "Profile Year",
                min_value=DATA_MIN_YEAR,
                max_value=DATA_MAX_YEAR,
                value=HISTORICAL_CUTOFF_YEAR,
                step=1,
                key="deep_dive_year",
                help="Years <= 2023 are UN historical estimates; >= 2024 are UN projections.",
            )
        )
    with ctl_col3:
        include_projected = st.checkbox(
            "Include UN projections (2024-2050)",
            value=True,
            key="deep_dive_include_projected",
        )

    selected_inds = st.multiselect(
        "Trend Indicators (UN WPP 2024 + World Bank WDI <= 2023)",
        options=list(_SELECTABLE_TREND_INDICATORS),
        default=list(_DEFAULT_TREND_INDICATORS),
        max_selections=4,
        format_func=lambda ind: INDICATOR_LABELS.get(ind, (ind, ""))[0],
        key="deep_dive_trend_inds",
    )
    active_trend_inds = tuple(selected_inds) if selected_inds else _DEFAULT_TREND_INDICATORS

    iso3 = str(selected_country["iso3"])
    country_name = str(selected_country["country_name"])

    try:
        with st.spinner(f"Loading demographic profile for {country_name} ({iso3})..."):
            profile_env = cached_country_profile(base_url, iso3, year=selected_year)
            trends_env = cached_country_trends(
                base_url,
                iso3,
                indicators=active_trend_inds,
                start_year=1980,
                end_year=2050 if include_projected else HISTORICAL_CUTOFF_YEAR,
                include_projected=include_projected,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        return

    profile: dict[str, Any] = profile_env["data"]
    provenance: dict[str, Any] = profile_env.get("provenance") or {}
    trends: dict[str, Any] = trends_env["data"]
    trends_provenance: dict[str, Any] = trends_env.get("provenance") or {}
    obs_type = str(profile.get("observation_type", "estimated"))
    obs_tag = f"{profile['year']} | {obs_type}"

    # KPI header cards (every card displays year + observation_type)
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric(
        label=f"Population ({obs_tag})",
        value=format_population(profile.get("total_population")),
        delta=format_number(profile.get("annual_growth_rate_pct"), decimals=2, suffix="% / yr")
        if profile.get("annual_growth_rate_pct") is not None
        else None,
    )
    kpi2.metric(
        label=f"TFR ({obs_tag})",
        value=format_number(profile.get("tfr"), decimals=2),
        help="Total Fertility Rate (births per woman).",
    )
    kpi3.metric(
        label=f"Median Age ({obs_tag})",
        value=format_number(profile.get("median_age"), decimals=1, suffix=" yr"),
    )
    kpi4.metric(
        label=f"Dependency Ratio ({obs_tag})",
        value=format_number(profile.get("dependency_ratio_total"), decimals=1),
        help="Dependents (0-14 & 65+) per 100 working-age (15-64) persons.",
    )
    kpi5.metric(
        label=f"Life Expectancy ({obs_tag})",
        value=format_number(profile.get("life_expectancy_both"), decimals=1, suffix=" yr"),
    )

    if selected_year > HISTORICAL_CUTOFF_YEAR:
        st.info(
            f"Showing official UN WPP 2024 Medium projection for {selected_year} "
            f"(`observation_type = {obs_type}`)."
        )

    # Trend lines (1980-2050 solid vs dashed + shaded)
    st.subheader("Long-Term Demographic Trends")
    trend_source_badges = format_source_badges(
        list(trends_provenance.get("source_ids") or ["un_wpp_2024"])
    )
    source_badge = ", ".join(trend_source_badges) if trend_source_badges else "UN WPP 2024"

    series_list: list[dict[str, Any]] = list(trends.get("series") or [])
    if not series_list:
        render_empty_indicator_state(", ".join(active_trend_inds), context=f"{iso3} trends")
    else:
        trend_cols = st.columns(len(series_list))
        for col, series in zip(trend_cols, series_list, strict=True):
            ind_id = str(series.get("indicator_id", "unknown"))
            ind_title, ind_unit = INDICATOR_LABELS.get(
                ind_id, (ind_id, str(series.get("unit", "")))
            )
            pts = [p for p in (series.get("points") or []) if p.get("value") is not None]
            with col:
                if not pts:
                    render_empty_indicator_state(ind_id, context=f"{iso3}")
                else:
                    fig = build_trend_figure(
                        series,
                        title=f"{country_name}: {ind_title}",
                        y_label=ind_unit,
                        source_badge=source_badge,
                    )
                    st.plotly_chart(fig, use_container_width=True)

    for lineage_warn in list(trends_provenance.get("lineage_warnings") or []):
        st.warning(str(lineage_warn))

    # Age-sex pyramid + Demographic accounting breakdown
    st.subheader(f"Age-Sex Structure & Vital Rates ({selected_year})")
    pyr_col, tbl_col = st.columns([1.45, 1.0])

    with pyr_col:
        buckets: list[dict[str, Any]] = list(profile.get("age_sex_pyramid") or [])
        if not buckets:
            st.info(f"Age-sex cohort pyramid is missing for {iso3} in {selected_year}.")
        else:
            pyr_fig = build_pyramid_figure(
                buckets,
                title=f"{country_name} ({iso3}) Age-Sex Pyramid",
                year=int(profile["year"]),
                observation_type=obs_type,
                source_badge=source_badge,
            )
            st.plotly_chart(pyr_fig, use_container_width=True)

    with tbl_col:
        st.markdown("**Demographic Accounting & Age Composition**")
        accounting_rows: list[dict[str, str]] = [
            {
                "Metric": "Total Population (Jan 1)",
                "Value": format_population(profile.get("total_population")),
                "Type": obs_type,
            },
            {
                "Metric": "Crude Birth Rate (per 1,000)",
                "Value": format_number(profile.get("crude_birth_rate"), decimals=2),
                "Type": obs_type,
            },
            {
                "Metric": "Crude Death Rate (per 1,000)",
                "Value": format_number(profile.get("crude_death_rate"), decimals=2),
                "Type": obs_type,
            },
            {
                "Metric": "Net Migration Rate (per 1,000)",
                "Value": format_number(profile.get("net_migration_rate_per_1000"), decimals=2),
                "Type": obs_type,
            },
            {
                "Metric": "Life Expectancy (Male / Female)",
                "Value": (
                    f"{format_number(profile.get('life_expectancy_male'), decimals=1)} / "
                    f"{format_number(profile.get('life_expectancy_female'), decimals=1)} yr"
                ),
                "Type": obs_type,
            },
            {
                "Metric": "Age 0-14 / 15-64 / 65+ (%)",
                "Value": (
                    f"{format_number(profile.get('age_0_14_pct'), decimals=1)}% / "
                    f"{format_number(profile.get('age_15_64_pct'), decimals=1)}% / "
                    f"{format_number(profile.get('age_65_plus_pct'), decimals=1)}%"
                ),
                "Type": obs_type,
            },
            {
                "Metric": "Youth / Old-Age Dependency Ratio",
                "Value": (
                    f"{format_number(profile.get('dependency_ratio_youth'), decimals=1)} / "
                    f"{format_number(profile.get('dependency_ratio_old_age'), decimals=1)}"
                ),
                "Type": obs_type,
            },
        ]
        st.dataframe(accounting_rows, use_container_width=True, hide_index=True)

    # Baseline 30-year demographic momentum decomposition
    momentum_origin = min(selected_year, HISTORICAL_CUTOFF_YEAR)
    st.subheader(
        f"Baseline 30-Year Momentum Decomposition ({momentum_origin}-{momentum_origin + 30})"
    )
    try:
        with st.spinner("Computing baseline Leslie momentum decomposition..."):
            sim_env = cached_baseline_simulation(
                base_url,
                iso3,
                origin_year=momentum_origin,
                horizon_years=30,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        render_provenance_strip(provenance)
        return

    sim_data: dict[str, Any] = sim_env["data"]
    momentum = sim_data.get("momentum_decomposition")
    if isinstance(momentum, dict):
        mom_fig = build_momentum_figure(
            momentum,
            title=f"{country_name}: Frozen-Rate 30-Year Growth Decomposition",
            year_range=(int(sim_data["origin_year"]), int(sim_data["target_year"])),
            source_badge="Leslie Cohort Sim",
        )
        st.plotly_chart(mom_fig, use_container_width=True)
        st.caption(
            f"Exact additive decomposition using country-specific replacement fertility "
            f"`TFR_repl = {float(momentum['replacement_tfr_used']):.3f}` "
            f"(`{momentum['replacement_tfr_source']}`); "
            f"reconciliation residual = `{float(momentum['reconciliation_error']):.2e}` persons."
        )
    else:
        st.info("Momentum decomposition was not returned for this country.")

    render_provenance_strip(provenance)
