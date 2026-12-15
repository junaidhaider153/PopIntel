"""Thin API-only Streamlit UI package for PopIntel (T3.3 / ADR-019).

All data flows strictly through the FastAPI backend via ``PopIntelApiClient``.
Zero DuckDB, ML, CSV, or backend service imports are permitted in this package.
"""

from __future__ import annotations

from popintel.ui.api_client import ApiClientError, PopIntelApiClient, get_api_base_url

__all__ = [
    "ApiClientError",
    "PopIntelApiClient",
    "get_api_base_url",
]
