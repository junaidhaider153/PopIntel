"""NFR-02 (Latency SLO), NFR-06 (Security/Bounds/CORS/SQL), and Cache-Isolation tests (T6.4)."""

from __future__ import annotations

import ast
import inspect
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.integration.test_api_phase3 import _build_synthetic_phase3_env
from tests.unit.test_train_and_registry import _seed_five_country_store

from popintel.api.app import create_app
from popintel.cli import demo_cmd, serve_cmd
from popintel.config import load_agent_config, load_modeling_config
from popintel.db.store import PopIntelStore
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.clustering import find_demographic_twins
from popintel.models import MlTwinsRequest
from popintel.services.catalog import _HEALTH_CACHE, get_health
from popintel.services.ml_analytics import (
    _TWINS_PANEL_CACHE,
    _build_twins_panel_df,
    _get_twins_panel_cached,
    get_demographic_twins,
)

# Strictly allowlisted structural placeholder/clause names inside runtime SQL f-strings.
_ALLOWED_RUNTIME_SQL_INTERPOLATIONS: frozenset[str] = frozenset(
    {
        "ph",
        "ind_ph",
        "iso_ph",
        "obs_ph",
        "ns_ph",
        "placeholders",
        "src_placeholders",
        "where_sql",
        "sov_clause",
        "src_clause",
        "obs_clause",
        "non_sov_clause",
        "table",
        "cols_sql",
    }
)

_RUNTIME_SQL_PACKAGES: tuple[str, ...] = (
    "services",
    "analytics",
    "simulation",
    "db",
    "features",
    "ml",
    "rag",
    "api",
    "mcp",
    "agent",
)


def _extract_fstring_exprs(node: ast.JoinedStr) -> list[str]:
    return [ast.unparse(v.value) for v in node.values if isinstance(v, ast.FormattedValue)]


def _has_quoted_interpolation(node: ast.JoinedStr) -> bool:
    """Detect dangerous SQL literal quoting around f-string expressions like ``'{var}'``."""
    parts = node.values
    for idx, part in enumerate(parts):
        if isinstance(part, ast.FormattedValue):
            prev_s = (
                parts[idx - 1].value
                if idx > 0
                and isinstance(parts[idx - 1], ast.Constant)
                and isinstance(parts[idx - 1].value, str)
                else ""
            )
            next_s = (
                parts[idx + 1].value
                if idx + 1 < len(parts)
                and isinstance(parts[idx + 1], ast.Constant)
                and isinstance(parts[idx + 1].value, str)
                else ""
            )
            if prev_s.endswith("'") and next_s.startswith("'"):
                return True
    return False


# ---------------------------------------------------------------------------
# 1. NFR-06 Static AST SQL Parameterization & Default Localhost Bind Audit
# ---------------------------------------------------------------------------


def test_nfr06_runtime_sql_queries_strictly_parameterized() -> None:
    """AST scan: runtime SQL execute() calls must never interpolate user literals."""
    src_root = Path("src/popintel")
    violations: list[str] = []

    for pkg in _RUNTIME_SQL_PACKAGES:
        pkg_dir = src_root / pkg
        if not pkg_dir.exists():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            # Map local variable names assigned a JoinedStr in each function/module
            fstring_vars: dict[str, ast.JoinedStr] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.JoinedStr):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            fstring_vars[target.id] = node.value
                elif (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and isinstance(node.value, ast.JoinedStr)
                ):
                    fstring_vars[node.target.id] = node.value

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "execute"
                    and node.args
                ):
                    arg0 = node.args[0]
                    joined: ast.JoinedStr | None = None
                    if isinstance(arg0, ast.JoinedStr):
                        joined = arg0
                    elif isinstance(arg0, ast.Name) and arg0.id in fstring_vars:
                        joined = fstring_vars[arg0.id]
                    if joined is None:
                        continue

                    if _has_quoted_interpolation(joined):
                        violations.append(
                            f"{py_file}:{node.lineno}: quoted literal interpolation in SQL"
                        )
                    for expr in _extract_fstring_exprs(joined):
                        if expr not in _ALLOWED_RUNTIME_SQL_INTERPOLATIONS:
                            violations.append(
                                f"{py_file}:{node.lineno}: unallowlisted SQL interpolation {expr!r}"
                            )

    assert violations == [], "Unparameterized SQL detected:\n" + "\n".join(violations)


def test_nfr06_default_bind_localhost_and_honest_auth_posture() -> None:
    """NFR-06: CLI serve/demo default strictly to 127.0.0.1 and config declares no-auth local."""
    serve_sig = inspect.signature(serve_cmd)
    demo_sig = inspect.signature(demo_cmd)
    assert serve_sig.parameters["host"].default == "127.0.0.1"
    assert demo_sig.parameters["api_host"].default == "127.0.0.1"
    assert demo_sig.parameters["ui_host"].default == "127.0.0.1"

    agent_cfg = load_agent_config()
    assert agent_cfg.mcp_server.auth == "none_local_only"


# ---------------------------------------------------------------------------
# 2. Twins Slim-Panel Exact Parity & :memory: Cache Isolation
# ---------------------------------------------------------------------------


def test_twins_slim_panel_exact_parity_and_memory_cache_isolation() -> None:
    """_build_twins_panel_df matches build_ml_feature_panel 1:1; :memory: bypasses caches."""
    with PopIntelStore(":memory:") as mem_store:
        _seed_five_country_store(mem_store)
        for back_yr in (1983, 1984):
            mem_store.execute(
                """
                INSERT INTO country_demographics
                SELECT iso3, ?, indicator_id, value, observation_type,
                       variant, source_id, ingested_at_utc
                FROM country_demographics
                WHERE year = 1985
                """,
                [back_yr],
            )
            mem_store.execute(
                """
                INSERT INTO country_age_sex_cohorts
                SELECT iso3, ?, age_year, sex, population, asfr_per_1000, survival_ratio,
                       net_migrants, observation_type, variant, source_id
                FROM country_age_sex_cohorts
                WHERE year = 1985
                """,
                [back_yr],
            )

        health_keys_before = set(_HEALTH_CACHE.keys())
        twins_keys_before = set(_TWINS_PANEL_CACHE.keys())

        health = get_health(mem_store)
        assert health.status == "ok"

        slim_df = _get_twins_panel_cached(mem_store)
        direct_slim_df = _build_twins_panel_df(mem_store)
        full_panel = build_ml_feature_panel(mem_store, require_target=False, max_origin_year=2023)

        assert len(slim_df) == len(direct_slim_df) == len(full_panel.df)
        assert set(_HEALTH_CACHE.keys()) == health_keys_before
        assert set(_TWINS_PANEL_CACHE.keys()) == twins_keys_before

        res_slim = get_demographic_twins(
            mem_store,
            MlTwinsRequest(iso3="PAK", reference_year=2023, top_k=3),
        ).data
        res_full = find_demographic_twins(
            full_panel.df,
            iso3="PAK",
            reference_year=2023,
            top_k=3,
        )
        assert res_slim.model_dump() == res_full.model_dump()


# ---------------------------------------------------------------------------
# 3. NFR-06 Runtime Bounds, SQLi Resistance, CORS Allowlist & Zero Secret Leak
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nfr06_bounds_sqli_cors_and_secret_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_sentinel = "AIzaSyFAKE_TEST_SECRET_DO_NOT_LEAK_987654"
    monkeypatch.setenv("GEMINI_API_KEY", secret_sentinel)

    db_path, reports_dir = _build_synthetic_phase3_env(tmp_path)
    app = create_app(db_path=db_path, reports_dir=reports_dir)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # --- CORS allowlist check ---
            for allowed_origin in ("http://127.0.0.1:8501", "http://localhost:8501"):
                preflight = await client.options(
                    "/health",
                    headers={
                        "Origin": allowed_origin,
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert preflight.status_code == 200
                assert preflight.headers.get("access-control-allow-origin") == allowed_origin

            blocked = await client.options(
                "/health",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert blocked.headers.get("access-control-allow-origin") is None

            # --- Baseline country count before SQLi probes ---
            health_before = (await client.get("/health")).json()
            assert secret_sentinel not in str(health_before)
            baseline_countries = int(health_before["countries_count"])

            # --- SQL injection attempts must fail safely with zero DB side effects ---
            sqli_profile = await client.get("/v1/countries/PAK' OR '1'='1")
            assert sqli_profile.status_code == 404
            assert sqli_profile.json()["error"]["code"] == "unknown_country_code"

            sqli_snap = await client.get("/v1/indicators/tfr; DROP TABLE countries--/snapshot")
            assert sqli_snap.status_code == 404
            assert sqli_snap.json()["error"]["code"] == "unknown_indicator"

            sqli_region = await client.get("/v1/countries", params={"region": "Asia' OR 1=1--"})
            assert sqli_region.status_code == 200
            assert sqli_region.json()["data"]["total"] == 0

            health_after = (await client.get("/health")).json()
            assert int(health_after["countries_count"]) == baseline_countries

            # --- Strict simulator & ML input bounds (configs/modeling.yaml) ---
            out_of_bounds_sim_payloads: list[dict[str, Any]] = [
                {"iso3": "PAK", "origin_year": 2023, "horizon_years": 0},
                {"iso3": "PAK", "origin_year": 2023, "horizon_years": 76},
                {"iso3": "PAK", "origin_year": 2023, "horizon_years": 20, "tfr_target": 0.2},
                {"iso3": "PAK", "origin_year": 2023, "horizon_years": 20, "tfr_target": 9.5},
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "life_expectancy_delta_years": -15.0,
                },
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "life_expectancy_delta_years": 20.0,
                },
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "migration_multiplier": -3.0,
                },
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "migration_multiplier": 6.0,
                },
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "annual_migration_shock": 6_000_000.0,
                },
                {
                    "iso3": "PAK",
                    "origin_year": 2023,
                    "horizon_years": 20,
                    "tfr_convergence_years": 0,
                },
            ]
            for payload in out_of_bounds_sim_payloads:
                resp = await client.post("/v1/simulate/cohort", json=payload)
                assert resp.status_code == 422, (
                    f"Expected 422 for {payload}, got {resp.status_code}"
                )
                assert secret_sentinel not in resp.text

            # Hard 2023 cutoff & bounds on ML / Snapshot endpoints
            assert (
                await client.post("/v1/ml/predict", json={"iso3": "PAK", "origin_year": 2024})
            ).status_code == 422
            assert (
                await client.post(
                    "/v1/ml/twins", json={"iso3": "PAK", "reference_year": 2024, "top_k": 3}
                )
            ).status_code == 422
            assert (
                await client.post(
                    "/v1/ml/twins", json={"iso3": "PAK", "reference_year": 2023, "top_k": 11}
                )
            ).status_code == 422
            assert (await client.get("/v1/ml/clusters?year=2024")).status_code == 422
            assert (await client.get("/v1/ml/clusters?year=1950")).status_code == 422
            assert (await client.get("/v1/indicators/tfr/snapshot?year=2101")).status_code == 422


# ---------------------------------------------------------------------------
# 4. NFR-02 Deterministic REST Endpoint Latency SLO (< 200 ms p95)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nfr02_all_deterministic_endpoints_under_200ms_p95(tmp_path: Path) -> None:
    """Verify warm p95 latency stays below configs/modeling.yaml api_p95_slo_ms (200 ms)."""
    slo_ms = float(load_modeling_config().performance.api_p95_slo_ms)
    db_path, reports_dir = _build_synthetic_phase3_env(tmp_path)
    app = create_app(db_path=db_path, reports_dir=reports_dir)

    endpoints: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("GET /health", "GET", "/health", None),
        ("GET /v1/countries", "GET", "/v1/countries?sovereign_only=true", None),
        ("GET /v1/indicators", "GET", "/v1/indicators", None),
        ("GET /v1/countries/PAK", "GET", "/v1/countries/PAK?year=2023", None),
        (
            "GET /v1/countries/PAK/trends",
            "GET",
            "/v1/countries/PAK/trends?indicators=population_total,tfr&start_year=1990&end_year=2023",
            None,
        ),
        (
            "POST /v1/compare",
            "POST",
            "/v1/compare",
            {"iso3_codes": ["PAK", "JPN"], "start_year": 2000, "end_year": 2023},
        ),
        (
            "POST /v1/simulate/cohort",
            "POST",
            "/v1/simulate/cohort",
            {"iso3": "PAK", "origin_year": 2023, "horizon_years": 30, "tfr_target": 2.1},
        ),
        ("GET /v1/indicators/tfr/snapshot", "GET", "/v1/indicators/tfr/snapshot?year=2023", None),
        ("GET /v1/ml/benchmarks", "GET", "/v1/ml/benchmarks", None),
        (
            "POST /v1/ml/predict",
            "POST",
            "/v1/ml/predict",
            {"iso3": "PAK", "origin_year": 2018, "model_version": "active"},
        ),
        (
            "POST /v1/ml/twins",
            "POST",
            "/v1/ml/twins",
            {"iso3": "PAK", "reference_year": 2023, "top_k": 3},
        ),
        ("GET /v1/ml/clusters", "GET", "/v1/ml/clusters?year=2023", None),
    ]

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for label, method, url, body in endpoints:
                # 1 warm-up call
                warm = await client.request(method, url, json=body)
                assert warm.status_code == 200, f"{label} failed: {warm.text}"

                samples_ms: list[float] = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    r = await client.request(method, url, json=body)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    assert r.status_code == 200, f"{label} failed: {r.text}"
                    samples_ms.append(elapsed_ms)

                p95 = statistics.quantiles(samples_ms, n=20)[18]
                assert p95 < slo_ms, f"{label} warm p95={p95:.1f}ms >= {slo_ms}ms SLO"
