"""Main Streamlit entrypoint for PopIntel Slice 2 (API-only thin client).

Launch locally via:
    streamlit run src/popintel/ui/app.py --server.address 127.0.0.1 --server.port 8501
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import (
    ApiClientError,
    cached_health,
    cached_list_countries,
    get_api_base_url,
)
from popintel.ui.components import render_api_error
from popintel.ui.views import (
    render_compare,
    render_deep_dive,
    render_global_overview,
    render_ml_benchmarks,
    render_qa,
    render_simulator,
    render_twins,
)

_SCREENS: tuple[str, ...] = (
    "Country Deep-Dive & Momentum",
    "Country Comparison",
    "Leslie Pyramid Simulator",
    "ML Benchmarks & Grouped SHAP",
    "Demographic Twins",
    "Global Overview & Clusters",
    "Evidence-Grounded Q&A",
)


def main() -> None:
    """Render the PopIntel Streamlit application over the local FastAPI backend."""
    st.set_page_config(
        page_title="PopIntel - Global Population Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    base_url = get_api_base_url()

    with st.sidebar:
        st.title("PopIntel")
        st.caption("Evidence-First Global Population Intelligence")
        st.divider()
        screen = st.radio("Navigation", options=_SCREENS, index=0)
        st.divider()
        st.caption(f"API Target: `{base_url}`")
        if st.button("Refresh API Status", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    # Check API readiness before loading screens
    try:
        health_payload: dict[str, Any] = cached_health(base_url)
    except ApiClientError as exc:
        with st.sidebar:
            st.error(f"API Status: `{exc.code}`")
        st.title("PopIntel — Backend Unavailable")
        render_api_error(exc)
        return

    with st.sidebar:
        st.success(
            f"API Ready | `{health_payload.get('ingest_mode', 'unknown')}` | "
            f"{int(health_payload.get('countries_count', 0))} countries"
        )
        st.caption(
            f"Dataset: `{health_payload.get('dataset_version', 'unknown')}` | "
            f"Schema `{health_payload.get('schema_version', 'unknown')}`"
        )

    try:
        countries_env = cached_list_countries(base_url, sovereign_only=True)
    except ApiClientError as exc:
        render_api_error(exc)
        return

    countries: list[dict[str, Any]] = list((countries_env.get("data") or {}).get("countries") or [])

    if screen == _SCREENS[0]:
        render_deep_dive(base_url, countries)
    elif screen == _SCREENS[1]:
        render_compare(base_url, countries)
    elif screen == _SCREENS[2]:
        render_simulator(base_url, countries)
    elif screen == _SCREENS[3]:
        render_ml_benchmarks(base_url, countries)
    elif screen == _SCREENS[4]:
        render_twins(base_url, countries)
    elif screen == _SCREENS[5]:
        render_global_overview(base_url, countries)
    else:
        render_qa(base_url, countries)


if __name__ == "__main__":
    main()
