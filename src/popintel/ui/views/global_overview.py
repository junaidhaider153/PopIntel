"""Screen 6: Global Overview & Exploratory Regime Clustering (Phase 3 / T4.8)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import (
    ApiClientError,
    cached_indicator_snapshot,
    cached_list_indicators,
    cached_ml_clusters,
)
from popintel.ui.components import (
    DATA_MAX_YEAR,
    DATA_MIN_YEAR,
    HISTORICAL_CUTOFF_YEAR,
    build_cluster_scatter_figure,
    build_global_choropleth_figure,
    format_number,
    format_source_badges,
    render_api_error,
    render_empty_indicator_state,
    render_provenance_strip,
)

_SNAPSHOT_INDICATORS: tuple[tuple[str, str], ...] = (
    ("tfr", "Total Fertility Rate (births/woman)"),
    ("median_age", "Median Age (years)"),
    ("life_expectancy_both", "Life Expectancy at Birth (years)"),
    ("population_total", "Total Population (Jan 1, persons)"),
    ("net_migration_rate_per_1000", "Net Migration Rate (per 1,000)"),
    ("urban_population_pct", "Urban Population (%) — World Bank WDI (<= 2023)"),
    ("gdp_per_capita_ppp_const", "GDP per Capita PPP (const 2021 USD) — World Bank WDI (<= 2023)"),
    ("under5_mortality_per_1000", "Under-5 Mortality (per 1,000) — World Bank WDI (<= 2023)"),
    ("wb_tfr", "WB Total Fertility Rate (UN-derived) — World Bank WDI (<= 2023)"),
    ("wb_population_total", "WB Total Population (UN-derived) — World Bank WDI (<= 2023)"),
)

_CLUSTER_ALGORITHMS: tuple[tuple[str, str], ...] = (
    ("hdbscan", "HDBSCAN (density-based, flags -1 outliers)"),
    ("gmm", "Gaussian Mixture Model (BIC-selected)"),
    ("kmeans_baseline", "K-Means Baseline (Silhouette-selected)"),
)


def render_global_overview(base_url: str, _countries: list[dict[str, Any]]) -> None:
    """Render Screen 6: Sovereign-Only Global Choropleth & Exploratory Clusters."""
    st.header("Global Demographic Overview & Exploratory Regimes")
    st.caption(
        "Sovereign countries only (World Bank aggregates and non-sovereign territories excluded). "
        "Years <= 2023 are historical observed/estimated; years >= 2024 are UN projections."
    )

    c1, c2 = st.columns([2.2, 1.0])
    with c1:
        selected_ind = st.selectbox(
            "Indicator",
            options=_SNAPSHOT_INDICATORS,
            index=0,
            format_func=lambda pair: pair[1],
            key="global_snapshot_ind",
        )
    with c2:
        snap_year = int(
            st.number_input(
                "Snapshot Year",
                min_value=DATA_MIN_YEAR,
                max_value=DATA_MAX_YEAR,
                value=HISTORICAL_CUTOFF_YEAR,
                step=1,
                key="global_snapshot_year",
            )
        )

    ind_id, ind_label = selected_ind

    # Surface live GET /v1/indicators catalog metadata & upstream lineage warnings cleanly.
    canonical_lookup = "population_jan1" if ind_id == "population_total" else ind_id
    shown_lineage_warnings: set[str] = set()
    try:
        ind_catalog_env = cached_list_indicators(base_url)
        catalog_items = list((ind_catalog_env.get("data") or {}).get("indicators") or [])
        ind_meta = next(
            (item for item in catalog_items if item.get("indicator_id") == canonical_lookup),
            None,
        )
        if ind_meta is not None:
            cov_pct = float(ind_meta.get("coverage_pct", 0.0))
            yr_min = ind_meta.get("year_min")
            yr_max = ind_meta.get("year_max")
            src_label = ", ".join(format_source_badges([str(ind_meta.get("source_id", ""))]))
            st.caption(
                f"Indicator Catalog: `{canonical_lookup}` | Source: **{src_label}** | "
                f"Coverage: `{cov_pct:.1f}%` | Available Years: `{yr_min}-{yr_max}`"
            )
            for warn in list(ind_meta.get("lineage_warnings") or []):
                warn_text = str(warn)
                if warn_text not in shown_lineage_warnings:
                    st.warning(warn_text)
                    shown_lineage_warnings.add(warn_text)
    except ApiClientError:
        pass

    if snap_year > HISTORICAL_CUTOFF_YEAR:
        st.info(
            f"**Projected Snapshot ({snap_year}):** Values for years >= 2024 are official UN "
            "WPP 2024 Medium projections (`observation_type = projected`). World Bank WDI "
            "indicators are observed-only (<= 2023)."
        )

    try:
        with st.spinner(f"Loading sovereign snapshot for {ind_id} ({snap_year})..."):
            snap_env = cached_indicator_snapshot(
                base_url,
                ind_id,
                year=snap_year,
                sovereign_only=True,
            )
    except ApiClientError as exc:
        render_api_error(exc)
        return

    snap: dict[str, Any] = snap_env["data"]
    snap_prov: dict[str, Any] = snap_env.get("provenance") or {}
    items: list[dict[str, Any]] = list(snap.get("items") or [])
    obs_types = list(snap_prov.get("observation_types") or ["estimated"])
    obs_label = ", ".join(obs_types)
    badges = format_source_badges(list(snap_prov.get("source_ids") or ["un_wpp_2024"]))
    source_badge = ", ".join(badges) if badges else "UN WPP 2024"

    if not items or int(snap.get("non_null_countries", 0)) == 0:
        render_empty_indicator_state(ind_id, context=f"sovereign snapshot year {snap_year}")
    else:
        choro_fig = build_global_choropleth_figure(
            items,
            indicator_label=ind_label,
            unit=str(snap.get("unit", "")),
            year=snap_year,
            observation_type=obs_label,
            source_badge=source_badge,
        )
        st.plotly_chart(choro_fig, use_container_width=True)

    snap_prov_for_strip = dict(snap_prov)
    if shown_lineage_warnings:
        snap_prov_for_strip["lineage_warnings"] = [
            w
            for w in list(snap_prov.get("lineage_warnings") or [])
            if str(w) not in shown_lineage_warnings
        ]
    render_provenance_strip(snap_prov_for_strip)

    # Exploratory clustering section (strictly <= 2023 observed)
    st.divider()
    st.subheader("Exploratory Demographic Regime Clusters (Observed 2023)")

    try:
        with st.spinner("Loading exploratory demographic clusters..."):
            cl_env = cached_ml_clusters(base_url, year=HISTORICAL_CUTOFF_YEAR)
    except ApiClientError as exc:
        render_api_error(exc)
        return

    cl: dict[str, Any] = cl_env["data"]
    st.info(
        f"**Label: `{cl.get('exploratory_label', 'exploratory_profile_not_causal')}`** — "
        f"{cl.get('disclaimer', '')}"
    )

    algo_choice = st.selectbox(
        "Clustering Algorithm",
        options=_CLUSTER_ALGORITHMS,
        index=0,
        format_func=lambda pair: pair[1],
        key="global_cluster_algo",
    )
    algo_id = algo_choice[0]

    bm_col1, bm_col2, bm_col3 = st.columns(3)
    hdb = cl["hdbscan_benchmark"]
    gmm = cl["gmm_benchmark"]
    km = cl["kmeans_benchmark"]
    bm_col1.metric(
        "HDBSCAN",
        f"{hdb['n_clusters']} clusters | {hdb['n_outliers']} outliers",
        delta=f"Sil {format_number(hdb.get('silhouette_score'), decimals=3)}",
    )
    bm_col2.metric(
        "GMM (best BIC)",
        f"k = {gmm['selected_k']}",
        delta=f"BIC {format_number(gmm.get('bic'), decimals=1)}",
    )
    bm_col3.metric(
        "K-Means Baseline",
        f"k = {km['selected_k']}",
        delta=f"Sil {format_number(km.get('silhouette_score'), decimals=3)}",
    )

    scatter_fig = build_cluster_scatter_figure(
        list(cl.get("assignments") or []),
        algorithm=algo_id,
        reference_year=int(cl["reference_year"]),
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

    profile_key = {
        "hdbscan": "hdbscan_profiles",
        "gmm": "gmm_profiles",
        "kmeans_baseline": "kmeans_profiles",
    }[algo_id]
    prof_rows = []
    for p in list(cl.get(profile_key) or []):
        med = p.get("median_features") or {}
        prof_rows.append(
            {
                "Cluster": str(p["cluster_id"]),
                "Exploratory Profile": str(p["profile_label"]),
                "Countries": str(p["country_count"]),
                "Median TFR": format_number(med.get("tfr"), decimals=2),
                "Median Age": format_number(med.get("median_age"), decimals=1, suffix=" yr"),
                "Median e0": format_number(
                    med.get("life_expectancy_both"), decimals=1, suffix=" yr"
                ),
                "Sample Countries": ", ".join(list(p.get("sample_countries") or [])),
            }
        )
    st.dataframe(prof_rows, use_container_width=True, hide_index=True)

    outliers = list(cl.get("hdbscan_outliers") or [])
    if outliers:
        with st.expander(f"HDBSCAN Outlier Countries (-1): {len(outliers)} sovereign entities"):
            st.write(", ".join(outliers))

    render_provenance_strip(cl_env.get("provenance"))
