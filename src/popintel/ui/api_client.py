"""Typed httpx client and Streamlit-cached helpers for the PopIntel FastAPI backend.

Strictly decoupled from DuckDB, domain engines, and services: every call targets
``POPINTEL_API_URL`` (default ``http://127.0.0.1:8000``) over HTTP/JSON.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    """Resolve the configured PopIntel API base URL without trailing slash."""
    raw = os.getenv("POPINTEL_API_URL", DEFAULT_API_URL).strip()
    cleaned = raw.rstrip("/")
    return cleaned or DEFAULT_API_URL


class ApiClientError(Exception):
    """Typed error raised when the PopIntel API returns an error or is unreachable."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(f"[{code}] {message}")


class PopIntelApiClient:
    """Thin synchronous httpx client over the Slice 2 PopIntel REST API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved = (base_url if base_url is not None else get_api_base_url()).strip().rstrip("/")
        self.base_url = resolved or DEFAULT_API_URL
        self.timeout = float(timeout)
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        eff_timeout = float(timeout_override) if timeout_override is not None else self.timeout
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=eff_timeout,
                transport=self._transport,
            ) as client:
                response = client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                )
        except httpx.RequestError as exc:
            raise ApiClientError(
                code="api_unreachable",
                message=f"Could not reach PopIntel API at {self.base_url}: {exc}",
                status_code=None,
                details={"base_url": self.base_url, "path": path},
            ) from exc

        if response.status_code >= 400:
            raise self._parse_error_response(response)

        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise ApiClientError(
                code="invalid_response",
                message=f"API returned non-JSON body for {method} {path}.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(payload, dict):
            raise ApiClientError(
                code="invalid_response",
                message=f"Expected JSON object from {method} {path}.",
                status_code=response.status_code,
            )
        return payload

    @staticmethod
    def _parse_error_response(response: httpx.Response) -> ApiClientError:
        code = f"http_{response.status_code}"
        message = response.reason_phrase or f"HTTP {response.status_code}"
        details: dict[str, Any] = {}
        try:
            payload: Any = response.json()
        except ValueError:
            body_text = response.text.strip()
            if body_text:
                message = body_text[:300]
            return ApiClientError(
                code=code,
                message=message,
                status_code=response.status_code,
                details=details,
            )

        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            err_obj = payload["error"]
            raw_code = err_obj.get("code")
            raw_message = err_obj.get("message")
            raw_details = err_obj.get("details")
            if isinstance(raw_code, str) and raw_code:
                code = raw_code
            if isinstance(raw_message, str) and raw_message:
                message = raw_message
            if isinstance(raw_details, dict):
                details = raw_details
        elif isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            message = payload["detail"]

        return ApiClientError(
            code=code,
            message=message,
            status_code=response.status_code,
            details=details,
        )

    def health(self) -> dict[str, Any]:
        """GET /health."""
        return self._request("GET", "/health")

    def list_countries(
        self,
        *,
        region: str | None = None,
        income_group: str | None = None,
        sovereign_only: bool = True,
    ) -> dict[str, Any]:
        """GET /v1/countries."""
        params: dict[str, Any] = {"sovereign_only": sovereign_only}
        if region is not None:
            params["region"] = region
        if income_group is not None:
            params["income_group"] = income_group
        return self._request("GET", "/v1/countries", params=params)

    def list_indicators(
        self,
        *,
        domain: str | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        """GET /v1/indicators (optional domain/source_id filters matching API contract)."""
        params: dict[str, Any] = {}
        if domain is not None:
            params["domain"] = domain.strip()
        if source_id is not None:
            params["source_id"] = source_id.strip()
        return self._request("GET", "/v1/indicators", params=params or None)

    def get_country_profile(
        self,
        iso3: str,
        *,
        year: int | None = None,
    ) -> dict[str, Any]:
        """GET /v1/countries/{iso3}."""
        params: dict[str, Any] = {}
        if year is not None:
            params["year"] = int(year)
        return self._request("GET", f"/v1/countries/{iso3.strip().upper()}", params=params or None)

    def get_country_trends(
        self,
        iso3: str,
        *,
        indicators: Sequence[str] | None = None,
        start_year: int = 1980,
        end_year: int = 2050,
        include_projected: bool = True,
    ) -> dict[str, Any]:
        """GET /v1/countries/{iso3}/trends."""
        params: dict[str, Any] = {
            "start_year": int(start_year),
            "end_year": int(end_year),
            "include_projected": bool(include_projected),
        }
        if indicators is not None:
            params["indicators"] = ",".join(str(ind).strip() for ind in indicators if str(ind))
        return self._request("GET", f"/v1/countries/{iso3.strip().upper()}/trends", params=params)

    def compare_countries(
        self,
        iso3_codes: Sequence[str],
        *,
        start_year: int = 2000,
        end_year: int = 2023,
        indicators: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """POST /v1/compare."""
        body: dict[str, Any] = {
            "iso3_codes": [code.strip().upper() for code in iso3_codes],
            "start_year": int(start_year),
            "end_year": int(end_year),
            "indicators": list(indicators) if indicators is not None else None,
        }
        return self._request("POST", "/v1/compare", json_body=body)

    def simulate_cohort(
        self,
        iso3: str,
        *,
        origin_year: int = 2023,
        horizon_years: int = 30,
        tfr_target: float | None = None,
        tfr_convergence_years: int = 15,
        migration_multiplier: float = 1.0,
        annual_migration_shock: float = 0.0,
        life_expectancy_delta_years: float = 0.0,
        mortality_convergence_years: int = 15,
        include_momentum_decomposition: bool = True,
    ) -> dict[str, Any]:
        """POST /v1/simulate/cohort."""
        body: dict[str, Any] = {
            "iso3": iso3.strip().upper(),
            "origin_year": int(origin_year),
            "horizon_years": int(horizon_years),
            "tfr_target": float(tfr_target) if tfr_target is not None else None,
            "tfr_convergence_years": int(tfr_convergence_years),
            "migration_multiplier": float(migration_multiplier),
            "annual_migration_shock": float(annual_migration_shock),
            "life_expectancy_delta_years": float(life_expectancy_delta_years),
            "mortality_convergence_years": int(mortality_convergence_years),
            "include_momentum_decomposition": bool(include_momentum_decomposition),
        }
        return self._request("POST", "/v1/simulate/cohort", json_body=body)

    def get_indicator_snapshot(
        self,
        indicator_id: str,
        *,
        year: int = 2023,
        sovereign_only: bool = True,
    ) -> dict[str, Any]:
        """GET /v1/indicators/{indicator_id}/snapshot."""
        return self._request(
            "GET",
            f"/v1/indicators/{indicator_id.strip()}/snapshot",
            params={"year": int(year), "sovereign_only": bool(sovereign_only)},
        )

    def get_ml_benchmarks(self) -> dict[str, Any]:
        """GET /v1/ml/benchmarks."""
        return self._request("GET", "/v1/ml/benchmarks")

    def predict_ml_growth(
        self,
        iso3: str,
        *,
        origin_year: int = 2018,
        model_version: str = "active",
    ) -> dict[str, Any]:
        """POST /v1/ml/predict."""
        body: dict[str, Any] = {
            "iso3": iso3.strip().upper(),
            "origin_year": int(origin_year),
            "model_version": model_version.strip() or "active",
        }
        return self._request("POST", "/v1/ml/predict", json_body=body)

    def find_demographic_twins(
        self,
        iso3: str,
        *,
        reference_year: int = 2023,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """POST /v1/ml/twins."""
        body: dict[str, Any] = {
            "iso3": iso3.strip().upper(),
            "reference_year": int(reference_year),
            "top_k": int(top_k),
        }
        return self._request("POST", "/v1/ml/twins", json_body=body)

    def get_ml_clusters(self, *, year: int = 2023) -> dict[str, Any]:
        """GET /v1/ml/clusters."""
        return self._request("GET", "/v1/ml/clusters", params={"year": int(year)})

    def ask_question(
        self,
        question: str,
        *,
        include_tool_trace: bool = True,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """POST /v1/ask with extended timeout for multi-tool LLM + Claim Auditor turns."""
        body: dict[str, Any] = {
            "question": question.strip(),
            "include_tool_trace": bool(include_tool_trace),
        }
        return self._request(
            "POST",
            "/v1/ask",
            json_body=body,
            timeout_override=float(timeout),
        )


# ---------------------------------------------------------------------------
# Streamlit-cached wrappers (docs/UI_SPEC.md: st.cache_data(ttl=300))
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def cached_health(base_url: str) -> dict[str, Any]:
    """Cached GET /health wrapper (short 60s TTL for prompt readiness updates)."""
    return PopIntelApiClient(base_url=base_url).health()


@st.cache_data(ttl=300, show_spinner=False)
def cached_list_countries(base_url: str, *, sovereign_only: bool = True) -> dict[str, Any]:
    """Cached GET /v1/countries wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).list_countries(sovereign_only=sovereign_only)


@st.cache_data(ttl=300, show_spinner=False)
def cached_list_indicators(
    base_url: str,
    *,
    domain: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Cached GET /v1/indicators wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).list_indicators(
        domain=domain,
        source_id=source_id,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_country_profile(
    base_url: str,
    iso3: str,
    year: int | None = None,
) -> dict[str, Any]:
    """Cached GET /v1/countries/{iso3} wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).get_country_profile(iso3, year=year)


@st.cache_data(ttl=300, show_spinner=False)
def cached_country_trends(
    base_url: str,
    iso3: str,
    indicators: tuple[str, ...],
    start_year: int = 1980,
    end_year: int = 2050,
    include_projected: bool = True,
) -> dict[str, Any]:
    """Cached GET /v1/countries/{iso3}/trends wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).get_country_trends(
        iso3,
        indicators=indicators,
        start_year=start_year,
        end_year=end_year,
        include_projected=include_projected,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_compare_countries(
    base_url: str,
    iso3_codes: tuple[str, ...],
    start_year: int = 2000,
    end_year: int = 2023,
) -> dict[str, Any]:
    """Cached POST /v1/compare wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).compare_countries(
        iso3_codes,
        start_year=start_year,
        end_year=end_year,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_baseline_simulation(
    base_url: str,
    iso3: str,
    origin_year: int = 2023,
    horizon_years: int = 30,
) -> dict[str, Any]:
    """Cached baseline cohort simulation for the Country Deep-Dive momentum panel."""
    return PopIntelApiClient(base_url=base_url).simulate_cohort(
        iso3,
        origin_year=origin_year,
        horizon_years=horizon_years,
        include_momentum_decomposition=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_indicator_snapshot(
    base_url: str,
    indicator_id: str,
    year: int = 2023,
    sovereign_only: bool = True,
) -> dict[str, Any]:
    """Cached GET /v1/indicators/{id}/snapshot wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).get_indicator_snapshot(
        indicator_id,
        year=year,
        sovereign_only=sovereign_only,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_ml_benchmarks(base_url: str) -> dict[str, Any]:
    """Cached GET /v1/ml/benchmarks wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).get_ml_benchmarks()


@st.cache_data(ttl=300, show_spinner=False)
def cached_ml_prediction(
    base_url: str,
    iso3: str,
    origin_year: int = 2018,
    model_version: str = "active",
) -> dict[str, Any]:
    """Cached POST /v1/ml/predict wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).predict_ml_growth(
        iso3,
        origin_year=origin_year,
        model_version=model_version,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_demographic_twins(
    base_url: str,
    iso3: str,
    reference_year: int = 2023,
    top_k: int = 3,
) -> dict[str, Any]:
    """Cached POST /v1/ml/twins wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).find_demographic_twins(
        iso3,
        reference_year=reference_year,
        top_k=top_k,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_ml_clusters(base_url: str, year: int = 2023) -> dict[str, Any]:
    """Cached GET /v1/ml/clusters wrapper (300s TTL)."""
    return PopIntelApiClient(base_url=base_url).get_ml_clusters(year=year)
