"""Thin FastAPI application over the shared PopIntel service layer (T3.2 / API-01).

Zero SQL queries and zero domain logic live here: every endpoint delegates 1:1 to
popintel.services with a thread-safe read-only DuckDB store managed in the FastAPI lifespan.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastmcp.utilities.lifespan import combine_lifespans

from popintel import __version__
from popintel.analytics.comparisons import CountryComparisonResult
from popintel.config import (
    RuntimeSettings,
    load_agent_config,
    load_runtime_settings,
    resolve_repo_root,
)
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError, PopIntelError
from popintel.mcp.server import create_mcp_server
from popintel.models import (
    AskRequest,
    AskResponseData,
    CompareRequest,
    CountryListData,
    CountryProfileData,
    CountryTrendsData,
    Envelope,
    ErrorDetail,
    ErrorEnvelope,
    HealthStatus,
    IndicatorListData,
    IndicatorSnapshotData,
    MlBenchmarksData,
    MlClustersData,
    MlPredictData,
    MlPredictRequest,
    MlTwinsData,
    MlTwinsRequest,
    SimulateCohortData,
    SimulateCohortRequest,
)
from popintel.services import (
    compare_countries,
    get_country_profile,
    get_country_trends,
    get_demographic_clusters,
    get_demographic_twins,
    get_health,
    get_indicator_snapshot,
    get_ml_benchmarks,
    list_countries,
    list_indicators,
    predict_ml_growth,
    simulate_cohort,
)
from popintel.services.qa import answer_question_async

_ERROR_HTTP_STATUS: dict[str, int] = {
    "unknown_country_code": 404,
    "unknown_indicator": 404,
    "invalid_year_range": 422,
    "projected_data_forbidden": 422,
    "insufficient_data": 422,
    "input_out_of_bounds": 422,
    "leakage_violation": 422,
    "claim_audit_failed": 422,
    "model_artifact_invalid": 500,
    "not_ready": 503,
    "llm_unavailable": 503,
}

_LOCAL_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:8501",
    "http://localhost:8501",
]


def _run_with_store[T](request: Request, fn: Callable[[PopIntelStore], T]) -> T:
    """Serialize read-only DuckDB access across concurrent worker threads."""
    store: PopIntelStore | None = getattr(request.app.state, "store", None)
    if store is None:
        err: NotReadyError | None = getattr(request.app.state, "not_ready_error", None)
        if err is not None:
            raise err
        raise NotReadyError(
            "PopIntel database is not initialized; run `popintel ingest --sample` first."
        )
    lock: threading.Lock = request.app.state.store_lock
    with lock:
        return fn(store)


def create_app(
    *,
    db_path: Path | str | None = None,
    db_bootstrap_fn: Callable[[], Path] | None = None,
    reports_dir: Path | str | None = None,
    llm_model_override: Any | None = None,
    runtime_settings: RuntimeSettings | None = None,
) -> FastAPI:
    """Create a configured FastAPI application bound to a read-only PopIntelStore."""
    resolved_reports = None if reports_dir is None else Path(reports_dir)
    app_holder: dict[str, FastAPI] = {}

    @asynccontextmanager
    async def app_lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.store_lock = threading.Lock()
        application.state.store = None
        application.state.not_ready_error = None
        application.state.reports_dir = resolved_reports
        application.state.llm_model_override = llm_model_override
        application.state.runtime_settings = runtime_settings
        try:
            if db_bootstrap_fn is not None:
                resolved_db = Path(db_bootstrap_fn())
            elif db_path is not None:
                resolved_db = Path(db_path)
            else:
                resolved_db = load_runtime_settings().popintel_db_path
            application.state.store = PopIntelStore(resolved_db, read_only=True)
        except NotReadyError as exc:
            application.state.not_ready_error = exc
        try:
            yield
        finally:
            lock: threading.Lock = application.state.store_lock
            with lock:
                store_obj: PopIntelStore | None = application.state.store
                if store_obj is not None:
                    store_obj.close()
                application.state.store = None

    def _mounted_store_provider() -> tuple[PopIntelStore, threading.Lock]:
        app_ref = app_holder["app"]
        store_obj: PopIntelStore | None = getattr(app_ref.state, "store", None)
        if store_obj is None:
            err: NotReadyError | None = getattr(app_ref.state, "not_ready_error", None)
            if err is not None:
                raise err
            raise NotReadyError(
                "PopIntel database is not initialized; run `popintel ingest --sample` first."
            )
        lock_obj: threading.Lock = app_ref.state.store_lock
        return store_obj, lock_obj

    mcp_server = create_mcp_server(
        reports_dir=resolved_reports,
        store_provider=_mounted_store_provider,
    )
    mcp_app = mcp_server.http_app(path="/")
    combined_lifespan = combine_lifespans(app_lifespan, mcp_app.lifespan)

    application = FastAPI(
        title="PopIntel API",
        version=__version__,
        description=(
            "Evidence-first global demographic analytics and vectorized Leslie "
            "cohort-component simulation API (localhost-only in v0.1.0)."
        ),
        lifespan=combined_lifespan,
    )
    app_holder["app"] = application
    application.state.mcp_server = mcp_server

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_LOCAL_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(PopIntelError)
    async def _handle_domain_error(_request: Request, exc: PopIntelError) -> JSONResponse:
        status_code = _ERROR_HTTP_STATUS.get(exc.error_code, 500)
        body = ErrorEnvelope(
            error=ErrorDetail(
                code=exc.error_code,
                message=exc.message,
                details=dict(exc.details),
            )
        )
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        body = ErrorEnvelope(
            error=ErrorDetail(
                code="invalid_request",
                message="Request validation failed.",
                details={"errors": list(exc.errors())},
            )
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.get("/health", response_model=HealthStatus, tags=["system"])
    def health_endpoint(request: Request) -> HealthStatus:
        """Liveness and DuckDB readiness check (503 not_ready if DB missing or empty)."""
        return _run_with_store(request, get_health)

    @application.get("/v1/countries", response_model=Envelope[CountryListData], tags=["catalog"])
    def list_countries_endpoint(
        request: Request,
        region: Annotated[str | None, Query(description="Filter by UN geographic region.")] = None,
        income_group: Annotated[str | None, Query(description="Filter by income group.")] = None,
        sovereign_only: Annotated[
            bool,
            Query(description="Exclude non-sovereign territories and aggregates."),
        ] = True,
    ) -> Envelope[CountryListData]:
        """List countries from the catalog with optional region/income filters."""
        return _run_with_store(
            request,
            lambda store: list_countries(
                store,
                region=region,
                income_group=income_group,
                sovereign_only=sovereign_only,
            ),
        )

    @application.get("/v1/indicators", response_model=Envelope[IndicatorListData], tags=["catalog"])
    def list_indicators_endpoint(
        request: Request,
        domain: Annotated[str | None, Query(description="Filter by indicator domain.")] = None,
        source_id: Annotated[
            str | None, Query(description="Filter by canonical source_id.")
        ] = None,
    ) -> Envelope[IndicatorListData]:
        """List canonical indicators with definitions, units, coverage %, and lineage warnings."""
        return _run_with_store(
            request,
            lambda store: list_indicators(store, domain=domain, source_id=source_id),
        )

    @application.get(
        "/v1/countries/{iso3}",
        response_model=Envelope[CountryProfileData],
        tags=["profiles"],
    )
    def country_profile_endpoint(
        request: Request,
        iso3: str,
        year: Annotated[
            int | None,
            Query(description="Target year (defaults to 2023 historical cutoff)."),
        ] = None,
    ) -> Envelope[CountryProfileData]:
        """Return a country demographic profile and 5-year age-sex pyramid."""
        return _run_with_store(
            request,
            lambda store: get_country_profile(store, iso3, year=year),
        )

    @application.get(
        "/v1/countries/{iso3}/trends",
        response_model=Envelope[CountryTrendsData],
        tags=["profiles"],
    )
    def country_trends_endpoint(
        request: Request,
        iso3: str,
        indicators: Annotated[
            str | None,
            Query(description="Comma-separated indicator IDs (e.g., population_total,tfr)."),
        ] = None,
        start_year: Annotated[int, Query(description="Start year (>= 1950).")] = 1980,
        end_year: Annotated[int, Query(description="End year (<= 2100).")] = 2050,
        include_projected: Annotated[
            bool,
            Query(description="Include 2024+ projected UN WPP years."),
        ] = True,
    ) -> Envelope[CountryTrendsData]:
        """Return annual indicator trends tagged with observation_type (estimated vs projected)."""
        parsed_inds: list[str] | None = None
        if indicators is not None:
            parsed_inds = [part.strip() for part in indicators.split(",") if part.strip()]
        return _run_with_store(
            request,
            lambda store: get_country_trends(
                store,
                iso3,
                indicators=parsed_inds,
                start_year=start_year,
                end_year=end_year,
                include_projected=include_projected,
            ),
        )

    @application.post(
        "/v1/compare",
        response_model=Envelope[CountryComparisonResult],
        tags=["compare"],
    )
    def compare_endpoint(
        request: Request,
        body: CompareRequest,
    ) -> Envelope[CountryComparisonResult]:
        """Compare countries over [start_year, end_year] with both % and absolute change."""
        return _run_with_store(request, lambda store: compare_countries(store, body))

    @application.post(
        "/v1/simulate/cohort",
        response_model=Envelope[SimulateCohortData],
        tags=["simulator"],
    )
    def simulate_cohort_endpoint(
        request: Request,
        body: SimulateCohortRequest,
    ) -> Envelope[SimulateCohortData]:
        """Execute a real-time Leslie cohort-component scenario and momentum decomposition."""
        return _run_with_store(request, lambda store: simulate_cohort(store, body))

    @application.get(
        "/v1/indicators/{indicator_id}/snapshot",
        response_model=Envelope[IndicatorSnapshotData],
        tags=["global"],
    )
    def indicator_snapshot_endpoint(
        request: Request,
        indicator_id: str,
        year: Annotated[int, Query(description="Target snapshot year (1950..2100).")] = 2023,
        sovereign_only: Annotated[
            bool,
            Query(description="Restrict snapshot to sovereign countries only."),
        ] = True,
    ) -> Envelope[IndicatorSnapshotData]:
        """Return a global cross-sectional snapshot for one indicator and year."""
        return _run_with_store(
            request,
            lambda store: get_indicator_snapshot(
                store,
                indicator_id,
                year=year,
                sovereign_only=sovereign_only,
            ),
        )

    @application.get(
        "/v1/ml/benchmarks",
        response_model=Envelope[MlBenchmarksData],
        tags=["ml"],
    )
    def ml_benchmarks_endpoint(request: Request) -> Envelope[MlBenchmarksData]:
        """Return embargoed tuning + sealed holdout ML benchmarks and grouped SHAP summary."""
        r_dir: Path | None = getattr(request.app.state, "reports_dir", None)
        return _run_with_store(request, lambda store: get_ml_benchmarks(store, reports_dir=r_dir))

    @application.post(
        "/v1/ml/predict",
        response_model=Envelope[MlPredictData],
        tags=["ml"],
    )
    def ml_predict_endpoint(
        request: Request,
        body: MlPredictRequest,
    ) -> Envelope[MlPredictData]:
        """Return 5-year growth prediction, conformal intervals, growth class, and grouped SHAP."""
        return _run_with_store(request, lambda store: predict_ml_growth(store, body))

    @application.post(
        "/v1/ml/twins",
        response_model=Envelope[MlTwinsData],
        tags=["ml"],
    )
    def ml_twins_endpoint(
        request: Request,
        body: MlTwinsRequest,
    ) -> Envelope[MlTwinsData]:
        """Return top-k historical 20-year Demographic Twins with observed post-match outcomes."""
        return _run_with_store(request, lambda store: get_demographic_twins(store, body))

    @application.get(
        "/v1/ml/clusters",
        response_model=Envelope[MlClustersData],
        tags=["ml"],
    )
    def ml_clusters_endpoint(
        request: Request,
        year: Annotated[
            int,
            Query(description="Observed reference year (<= 2023) for exploratory clustering."),
        ] = 2023,
    ) -> Envelope[MlClustersData]:
        """Return exploratory HDBSCAN / GMM / K-Means demographic regime cluster assignments."""
        r_dir: Path | None = getattr(request.app.state, "reports_dir", None)
        return _run_with_store(
            request,
            lambda store: get_demographic_clusters(store, year=year, reports_dir=r_dir),
        )

    @application.post(
        "/v1/ask",
        response_model=Envelope[AskResponseData],
        tags=["agent"],
    )
    async def ask_endpoint(
        request: Request,
        body: AskRequest,
    ) -> Envelope[AskResponseData]:
        """Answer a demographic question via PydanticAI + deterministic Claim Auditor."""
        store: PopIntelStore | None = getattr(request.app.state, "store", None)
        if store is None:
            err: NotReadyError | None = getattr(request.app.state, "not_ready_error", None)
            if err is not None:
                raise err
            raise NotReadyError(
                "PopIntel database is not initialized; run `popintel ingest --sample` first."
            )
        # Pass store_lock down to PopIntelAgentToolset so it locks ONLY around DuckDB reads
        # and is NEVER held across async LLM network waits.
        lock: threading.Lock = request.app.state.store_lock
        r_dir: Path | None = getattr(request.app.state, "reports_dir", None)
        override_model: Any | None = getattr(request.app.state, "llm_model_override", None)
        rt_settings: RuntimeSettings | None = getattr(request.app.state, "runtime_settings", None)
        return await answer_question_async(
            store,
            body,
            reports_dir=r_dir,
            store_lock=lock,
            runtime_settings=rt_settings,
            model_override=override_model,
        )

    mcp_mount_path = load_agent_config().mcp_server.mount_path
    application.mount(mcp_mount_path, mcp_app)

    # Multi-page PopIntel web frontend served directly at / and /chat (static assets at /static)
    repo_web_dir = resolve_repo_root() / "web"
    web_dir = repo_web_dir if repo_web_dir.is_dir() else Path("web")
    static_dir = web_dir / "static"
    index_html = web_dir / "index.html"
    chat_html = web_dir / "chat.html"

    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="web-static")

    if index_html.is_file():

        @application.get("/", include_in_schema=False)
        def landing_page() -> FileResponse:
            return FileResponse(index_html, media_type="text/html; charset=utf-8")

    if chat_html.is_file():

        @application.get("/chat", include_in_schema=False)
        def chat_page() -> FileResponse:
            return FileResponse(chat_html, media_type="text/html; charset=utf-8")

    favicon_ico = static_dir / "img" / "favicon.ico"
    favicon_png = static_dir / "img" / "icon.png"
    favicon_file = favicon_ico if favicon_ico.is_file() else favicon_png
    if favicon_file.is_file():
        favicon_media = "image/x-icon" if favicon_file.suffix.lower() == ".ico" else "image/png"

        @application.get("/favicon.ico", include_in_schema=False)
        def favicon_endpoint() -> FileResponse:
            return FileResponse(favicon_file, media_type=favicon_media)

    return application


app = create_app()
