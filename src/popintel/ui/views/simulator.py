"""Screen 3: Interactive Leslie Cohort-Component Pyramid Simulator (Slice 2)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import (
    ApiClientError,
    PopIntelApiClient,
    cached_country_profile,
)
from popintel.ui.components import (
    DATA_MAX_YEAR,
    DATA_MIN_YEAR,
    HISTORICAL_CUTOFF_YEAR,
    SIM_BOUNDS,
    build_animated_pyramid_figure,
    build_momentum_figure,
    build_pyramid_figure,
    build_simulation_trajectory_figure,
    country_option_label,
    format_number,
    format_population,
    format_signed_population,
    render_api_error,
    render_provenance_strip,
)


def _default_country_index(countries: list[dict[str, Any]], preferred_iso3: str = "PAK") -> int:
    for idx, item in enumerate(countries):
        if str(item.get("iso3", "")).upper() == preferred_iso3:
            return idx
    return 0


def render_simulator(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 3: Interactive Leslie Cohort-Component Simulator."""
    st.header("Leslie Cohort-Component Pyramid Simulator")

    # Mandatory honest assumption banner (ui-and-deploy.md)
    st.info(
        "**Scenario Engine — Not a Probabilistic Forecast:** Projections use a deterministic "
        "single-year (0-100+) Leslie cohort-component model. Baseline ASFR age shapes remain "
        "frozen at the origin year, life-expectancy deltas scale mortality via proportional "
        "hazards, and total net migrants are allocated across age-sex bands using a fixed "
        "piecewise schedule. Every assumption is echoed verbatim below."
    )

    if not countries:
        st.warning("No countries available in the catalog. Verify data ingestion.")
        return

    top1, top2 = st.columns([2.0, 1.0])
    with top1:
        selected_country = st.selectbox(
            "Country",
            options=countries,
            index=_default_country_index(countries, "PAK"),
            format_func=country_option_label,
            key="sim_country",
        )
    with top2:
        origin_year = int(
            st.number_input(
                "Origin Year (Historical <= 2023)",
                min_value=DATA_MIN_YEAR,
                max_value=HISTORICAL_CUTOFF_YEAR,
                value=HISTORICAL_CUTOFF_YEAR,
                step=1,
                key="sim_origin_year",
            )
        )

    iso3 = str(selected_country["iso3"])
    country_name = str(selected_country["country_name"])

    # Fetch origin profile for baseline TFR & life expectancy context
    origin_tfr: float = 2.1
    origin_e0: float | None = None
    try:
        profile_env = cached_country_profile(base_url, iso3, year=origin_year)
        profile_data = profile_env.get("data") or {}
        if profile_data.get("tfr") is not None:
            origin_tfr = float(profile_data["tfr"])
        if profile_data.get("life_expectancy_both") is not None:
            origin_e0 = float(profile_data["life_expectancy_both"])
    except ApiClientError as exc:
        render_api_error(exc)
        return

    clamped_default_tfr = min(max(origin_tfr, SIM_BOUNDS.tfr_min), SIM_BOUNDS.tfr_max)
    max_allowed_horizon = min(SIM_BOUNDS.horizon_max, DATA_MAX_YEAR - origin_year)
    default_horizon = min(SIM_BOUNDS.horizon_default, max_allowed_horizon)

    st.caption(
        f"Origin baseline ({country_name}, {origin_year}): "
        f"`TFR = {origin_tfr:.2f}`, `e0 = {format_number(origin_e0, decimals=1, suffix=' yr')}`."
    )

    with st.form("leslie_simulator_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            horizon_years = int(
                st.slider(
                    "Horizon (years)",
                    min_value=SIM_BOUNDS.horizon_min,
                    max_value=max_allowed_horizon,
                    value=default_horizon,
                    step=1,
                )
            )
            override_tfr = st.checkbox(
                "Override target TFR (otherwise hold origin TFR frozen)",
                value=False,
            )
            tfr_target_slider = float(
                st.slider(
                    "Target TFR (births per woman)",
                    min_value=SIM_BOUNDS.tfr_min,
                    max_value=SIM_BOUNDS.tfr_max,
                    value=round(clamped_default_tfr, 2),
                    step=0.05,
                )
            )

        with c2:
            tfr_convergence_years = int(
                st.slider(
                    "TFR Convergence Years",
                    min_value=SIM_BOUNDS.convergence_min,
                    max_value=SIM_BOUNDS.convergence_max,
                    value=SIM_BOUNDS.convergence_default,
                    step=1,
                )
            )
            life_expectancy_delta = float(
                st.slider(
                    "Life Expectancy Shift (years)",
                    min_value=SIM_BOUNDS.e0_delta_min,
                    max_value=SIM_BOUNDS.e0_delta_max,
                    value=SIM_BOUNDS.e0_delta_default,
                    step=0.5,
                )
            )
            mortality_convergence_years = int(
                st.slider(
                    "Mortality Convergence Years",
                    min_value=SIM_BOUNDS.convergence_min,
                    max_value=SIM_BOUNDS.convergence_max,
                    value=SIM_BOUNDS.convergence_default,
                    step=1,
                )
            )

        with c3:
            migration_multiplier = float(
                st.slider(
                    "Baseline Net Migration Multiplier",
                    min_value=SIM_BOUNDS.migration_mult_min,
                    max_value=SIM_BOUNDS.migration_mult_max,
                    value=SIM_BOUNDS.migration_mult_default,
                    step=0.1,
                    help="1.0 = trailing 5-year baseline; 0.0 = zero baseline migration.",
                )
            )
            annual_migration_shock = float(
                st.slider(
                    "Annual Net Migration Shock (persons/yr)",
                    min_value=SIM_BOUNDS.migration_shock_min,
                    max_value=SIM_BOUNDS.migration_shock_max,
                    value=SIM_BOUNDS.migration_shock_default,
                    step=50_000.0,
                )
            )
            include_momentum = st.checkbox(
                "Compute exact 3-run momentum decomposition",
                value=True,
            )

        st.form_submit_button("Run Cohort Simulation", type="primary")

    tfr_target: float | None = tfr_target_slider if override_tfr else None

    client = PopIntelApiClient(base_url=base_url)
    try:
        with st.spinner(f"Simulating {horizon_years}-year trajectory for {country_name}..."):
            sim_env = client.simulate_cohort(
                iso3,
                origin_year=origin_year,
                horizon_years=horizon_years,
                tfr_target=tfr_target,
                tfr_convergence_years=tfr_convergence_years,
                migration_multiplier=migration_multiplier,
                annual_migration_shock=annual_migration_shock,
                life_expectancy_delta_years=life_expectancy_delta,
                mortality_convergence_years=mortality_convergence_years,
                include_momentum_decomposition=include_momentum,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        return

    data: dict[str, Any] = sim_env["data"]
    provenance: dict[str, Any] = sim_env.get("provenance") or {}
    target_year = int(data["target_year"])

    # KPI summary strip
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        f"Origin ({origin_year})",
        format_population(data.get("pop_origin")),
    )
    m2.metric(
        f"Simulated ({target_year})",
        format_population(data.get("pop_target")),
        delta=format_signed_population(data.get("absolute_change_persons")),
    )
    m3.metric(
        "Total Change (%)",
        f"{float(data['total_pct_change']):+.2f}%",
        delta=f"{float(data['annualized_growth_pct']):+.2f}% / yr",
    )
    m4.metric(
        "TFR Path",
        f"{float(data['tfr_start']):.2f} -> {float(data['tfr_end']):.2f}",
    )

    dividend = data.get("dividend_window")
    if isinstance(dividend, dict):
        div_status = str(dividend.get("status", "none")).upper()
        if div_status == "ACTIVE":
            div_val = f"ACTIVE ({dividend['first_year']}-{dividend['last_year']})"
            div_delta = f"{int(dividend['duration_years'])} yrs | peak {dividend['peak_year']}"
        else:
            div_val = "NONE"
            div_delta = f"Min DR {float(dividend['min_dependency_ratio']):.1f} (>= 60)"
        m5.metric("Dividend Window", div_val, delta=div_delta)
    else:
        m5.metric("Dividend Window", "N/A")

    # Trajectory + Dividend details
    st.subheader("Simulated Population Trajectory")
    traj_fig = build_simulation_trajectory_figure(
        list(data.get("trajectory") or []),
        title=f"{country_name} ({iso3}): {origin_year}-{target_year} Cohort Scenario",
        source_badge="Leslie Cohort Sim",
    )
    st.plotly_chart(traj_fig, use_container_width=True)

    # Interactive animated age-sex pyramid + per-snapshot detail tabs (origin / +15y / +30y)
    snapshots: list[dict[str, Any]] = list(data.get("pyramid_snapshots") or [])
    if snapshots:
        st.subheader("Age-Sex Pyramid Evolution (Animated + Snapshot Tabs)")
        anim_fig = build_animated_pyramid_figure(
            snapshots,
            country_name=country_name,
            iso3=iso3,
            source_badge="Leslie Cohort Sim",
        )
        st.plotly_chart(anim_fig, use_container_width=True)

        with st.expander("Inspect Individual Pyramid Snapshots", expanded=False):
            tab_labels = []
            for snap in snapshots:
                offset = int(snap["offset_years"])
                tag = "Origin" if offset == 0 else f"+{offset}y"
                tab_labels.append(f"{snap['year']} ({tag})")
            tabs = st.tabs(tab_labels)
            for tab, snap in zip(tabs, snapshots, strict=True):
                with tab:
                    pyr_fig = build_pyramid_figure(
                        list(snap.get("buckets") or []),
                        title=f"{country_name} ({iso3}) Pyramid Snapshot",
                        year=int(snap["year"]),
                        observation_type=str(snap.get("observation_type", "simulated")),
                        source_badge="Leslie Cohort Sim",
                    )
                    st.plotly_chart(pyr_fig, use_container_width=True)

    # Momentum decomposition + Dividend window detail card
    mom_col, div_col = st.columns([1.6, 1.0])
    with mom_col:
        momentum = data.get("momentum_decomposition")
        if isinstance(momentum, dict):
            st.subheader("Demographic Momentum Decomposition")
            mom_fig = build_momentum_figure(
                momentum,
                title=f"{country_name}: Additive Scenario Growth Decomposition",
                year_range=(origin_year, target_year),
                source_badge="Leslie Cohort Sim",
            )
            st.plotly_chart(mom_fig, use_container_width=True)
            st.caption(
                f"Country-specific replacement fertility `TFR_repl = "
                f"{float(momentum['replacement_tfr_used']):.3f}` "
                f"(`{momentum['replacement_tfr_source']}`); "
                f"reconciliation residual = "
                f"`{float(momentum['reconciliation_error']):.2e}` persons."
            )

    with div_col:
        st.subheader("Demographic Dividend Window")
        if isinstance(dividend, dict):
            status_label = str(dividend.get("status", "none")).upper()
            if status_label == "ACTIVE":
                st.success(
                    f"**Window ACTIVE:** `{dividend['first_year']}-{dividend['last_year']}` "
                    f"({int(dividend['duration_years'])} qualifying years)."
                )
            else:
                st.warning(
                    "**No Qualifying Dividend Window:** Total dependency ratio does not fall "
                    "strictly below 60.0 within the simulated horizon."
                )
            st.dataframe(
                [
                    {"Metric": "Status", "Value": status_label},
                    {
                        "Metric": "Peak Working-Age Share (15-64)",
                        "Value": f"{float(dividend['peak_working_age_share']):.2f}%",
                    },
                    {"Metric": "Peak Working-Age Year", "Value": str(dividend["peak_year"])},
                    {
                        "Metric": "Minimum Total Dependency Ratio",
                        "Value": f"{float(dividend['min_dependency_ratio']):.2f}",
                    },
                    {
                        "Metric": "Qualifying Years",
                        "Value": str(int(dividend["duration_years"])),
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )

    clamped_deficit = float(data.get("total_clamped_deficit") or 0.0)
    if clamped_deficit > 0.0:
        st.warning(
            f"Extreme out-migration triggered non-negativity clamping on one or more cohorts "
            f"(cumulative clamped deficit: `{clamped_deficit:,.0f}` persons)."
        )

    assumptions: list[str] = list(data.get("assumptions") or [])
    with st.expander(f"Scenario Assumptions ({len(assumptions)} disclosed)", expanded=True):
        for item in assumptions:
            st.markdown(f"- {item}")

    render_provenance_strip(provenance)
