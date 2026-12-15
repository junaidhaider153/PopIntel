"""Thin Typer CLI adapter for PopIntel Phase 1 commands (T1.8).

Contains zero SQL or domain math: delegates directly to popintel.data and popintel.analytics.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich import box
from rich.console import Console
from rich.table import Table

from popintel.analytics.quality import generate_data_quality_report
from popintel.config import load_runtime_settings, load_sources_config
from popintel.data.adapters.sample_builder import (
    BYTES_PER_MIB,
    build_sample_bundle,
    load_sample_bundle,
)
from popintel.data.adapters.un_wpp import UnWppAdapter
from popintel.data.adapters.world_bank import WorldBankAdapter
from popintel.db.store import PopIntelStore
from popintel.exceptions import PopIntelError
from popintel.models import CompareRequest, SimulateCohortRequest
from popintel.services.compare import compare_countries
from popintel.services.simulate import simulate_cohort
from popintel.simulation.backtest import run_simulator_backtest

app = typer.Typer(
    name="popintel",
    help="PopIntel: Evidence-first global demographic analytics and cohort simulation CLI.",
    no_args_is_help=True,
    add_completion=False,
)

_stdout_console = Console(width=130, legacy_windows=False)
_stderr_console = Console(stderr=True, width=130, legacy_windows=False)


def _default_db_path(db: Path | None) -> Path:
    if db is not None:
        return db
    return load_runtime_settings().popintel_db_path


def _fail_domain_error(exc: PopIntelError) -> None:
    _stderr_console.print(f"[{exc.error_code}] {exc.message}", markup=False)
    raise typer.Exit(code=1) from exc


def _fmt_persons(val: float) -> str:
    return f"{val:,.0f}"


def _fmt_signed_persons(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:,.0f}"


def _fmt_signed_pct(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f}%"


@app.command("ingest")
def ingest_cmd(
    sample: Annotated[
        bool,
        typer.Option("--sample", help="Load the offline 15-country curated sample bundle."),
    ] = False,
    full: Annotated[
        bool,
        typer.Option("--full", help="Ingest the full UN WPP 2024 dataset from data/raw/."),
    ] = False,
    wb: Annotated[
        bool,
        typer.Option(
            "--wb",
            help="Ingest World Bank WDI API v2 covariates into an existing DuckDB store.",
        ),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Target DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    raw_dir: Annotated[
        Path | None,
        typer.Option("--raw-dir", help="UN WPP 2024 raw directory (for --full)."),
    ] = None,
    manifests_dir: Annotated[
        Path | None,
        typer.Option("--manifests-dir", help="Manifest output directory (for --full / --wb)."),
    ] = None,
) -> None:
    """Ingest UN WPP 2024 (--sample/--full) or World Bank WDI (--wb) data into DuckDB."""
    selected_modes = int(sample) + int(full) + int(wb)
    if selected_modes != 1:
        _stderr_console.print(
            "Specify exactly one of --sample, --full, or --wb.",
            markup=False,
        )
        raise typer.Exit(code=2)

    db_path = _default_db_path(db)
    try:
        with PopIntelStore(db_path, read_only=False) as store:
            if sample:
                res = load_sample_bundle(store)
                size_mib = res.size_bytes / BYTES_PER_MIB
                _stdout_console.print(
                    f"Loaded offline sample bundle into {db_path} in {res.wall_seconds:.2f}s "
                    f"({size_mib:.2f} MiB, sha256={res.parquet_sha256[:12]}).",
                    markup=False,
                )
                _stdout_console.print(f"Row counts: {res.row_counts}", markup=False)
            elif full:
                src_cfg = load_sources_config()
                resolved_raw = raw_dir or Path(src_cfg.un_wpp_2024.download.dest_dir)
                resolved_manifests = manifests_dir or Path("data/manifests")
                manifest = UnWppAdapter(sources_cfg=src_cfg).ingest_to_store(
                    store,
                    resolved_raw,
                    manifests_dir=resolved_manifests,
                )
                _stdout_console.print(
                    f"Ingested full UN WPP 2024 into {db_path} in "
                    f"{manifest.metrics.wall_seconds:.2f}s "
                    f"(peak_ram={manifest.metrics.peak_ram_mb:.1f} MiB).",
                    markup=False,
                )
                _stdout_console.print(
                    f"Row counts: {manifest.metrics.row_counts}",
                    markup=False,
                )
            else:
                resolved_manifests = manifests_dir or Path("data/manifests")
                manifest = WorldBankAdapter().ingest_to_store(
                    store,
                    manifests_dir=resolved_manifests,
                )
                diag = manifest.metrics.diagnostics
                _stdout_console.print(
                    f"Ingested World Bank WDI into {db_path} in "
                    f"{manifest.metrics.wall_seconds:.2f}s "
                    f"(excluded_aggregates={diag.get('excluded_aggregates_count')}, "
                    f"namibia_iso2_preserved={diag.get('namibia_iso2_preserved')}).",
                    markup=False,
                )
                _stdout_console.print(
                    f"Row counts: {manifest.metrics.row_counts}",
                    markup=False,
                )
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except (FileNotFoundError, ValueError, httpx.HTTPError) as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc


@app.command("build-sample")
def build_sample_cmd(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Source full DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Output Parquet path (defaults to configs/sources.yaml)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Output manifest JSON path."),
    ] = None,
) -> None:
    """Build the 15-country curated offline sample bundle from a populated full DuckDB."""
    db_path = _default_db_path(db)
    try:
        with PopIntelStore(db_path, read_only=True) as store:
            result = build_sample_bundle(
                store,
                output_parquet=output,
                manifest_path=manifest,
            )
        _stdout_console.print(
            f"Built sample bundle {result.parquet_filename}: "
            f"{result.size_bytes / BYTES_PER_MIB:.2f} MiB "
            f"(cap {result.max_size_mb} MiB), sha256={result.parquet_sha256[:12]}.",
            markup=False,
        )
        _stdout_console.print(f"Row counts: {result.row_counts}", markup=False)
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except (FileNotFoundError, ValueError) as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc


@app.command("quality-report")
def quality_report_cmd(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", help="JSON report output path."),
    ] = Path("reports/data_quality.json"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit pure JSON report to stdout (no Rich formatting)."),
    ] = False,
) -> None:
    """Generate reports/data_quality.json summarizing coverage, year spans, and missingness."""
    db_path = _default_db_path(db)
    try:
        with PopIntelStore(db_path, read_only=True) as store:
            report = generate_data_quality_report(store, output_path=output)
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except OSError as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return

    mode = report.schema_meta.get("ingest_mode", "unknown")
    _stdout_console.print(
        f"Data quality report written to {output} "
        f"(ingest_mode={mode}, countries={report.country_coverage.total_countries}, "
        f"sovereign={report.country_coverage.sovereign_countries}, "
        f"demographics_rows={report.demographics.total_rows:,}, "
        f"cohort_rows={report.cohorts.total_rows:,}).",
        markup=False,
    )

    table = Table(title="Indicator Coverage & Missingness", box=box.ASCII)
    table.add_column("Indicator", style="bold", no_wrap=True)
    table.add_column("Source", no_wrap=True)
    table.add_column("Countries", justify="right", no_wrap=True)
    table.add_column("Years", justify="right", no_wrap=True)
    table.add_column("Rows", justify="right", no_wrap=True)
    table.add_column("Missing %", justify="right", no_wrap=True)
    for ind in report.demographics.indicators:
        span = f"{ind.year_min}-{ind.year_max}" if ind.year_min is not None else "n/a"
        table.add_row(
            ind.indicator_id,
            ind.source_id,
            str(ind.country_count),
            span,
            f"{ind.total_rows:,}",
            f"{ind.missing_rate * 100.0:.2f}%",
        )
    _stdout_console.print(table)


@app.command("compare")
def compare_cmd(
    iso3_codes: Annotated[
        list[str],
        typer.Argument(help="Two or more ISO-3 country codes (e.g., PAK JPN)."),
    ],
    start: Annotated[
        int,
        typer.Option("--start", help="Start year (Jan-1 stock)."),
    ] = 2000,
    end: Annotated[
        int,
        typer.Option("--end", help="End year (Jan-1 stock)."),
    ] = 2023,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit pure machine-readable JSON to stdout."),
    ] = False,
) -> None:
    """Compare countries over [start, end] reporting % growth and absolute population change."""
    db_path = _default_db_path(db)
    try:
        with PopIntelStore(db_path, read_only=True) as store:
            envelope = compare_countries(
                store,
                CompareRequest(
                    iso3_codes=tuple(iso3_codes),
                    start_year=start,
                    end_year=end,
                ),
            )
    except PopIntelError as exc:
        _fail_domain_error(exc)

    result = envelope.data
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    table = Table(
        title=f"PopIntel Country Comparison ({result.start_year}-{result.end_year}, "
        f"{result.horizon_years}y)",
        box=box.ASCII,
    )
    table.add_column("ISO3", style="bold", no_wrap=True)
    table.add_column("Country", no_wrap=True)
    table.add_column(f"Pop {result.start_year}", justify="right", no_wrap=True)
    table.add_column(f"Pop {result.end_year}", justify="right", no_wrap=True)
    table.add_column("Abs Change", justify="right", no_wrap=True)
    table.add_column("Total %", justify="right", no_wrap=True)
    table.add_column("Annual %/yr", justify="right", no_wrap=True)
    table.add_column("Class", no_wrap=True)
    table.add_column("TFR", justify="right", no_wrap=True)
    table.add_column("Med Age", justify="right", no_wrap=True)

    for entry in result.entries:
        tfr_str = f"{entry.tfr_end:.2f}" if entry.tfr_end is not None else "n/a"
        med_str = f"{entry.median_age_end:.1f}" if entry.median_age_end is not None else "n/a"
        table.add_row(
            entry.iso3,
            entry.country_name,
            _fmt_persons(entry.pop_start),
            _fmt_persons(entry.pop_end),
            _fmt_signed_persons(entry.absolute_change_persons),
            _fmt_signed_pct(entry.total_pct_change),
            _fmt_signed_pct(entry.annualized_growth_pct),
            entry.growth_class,
            tfr_str,
            med_str,
        )
    _stdout_console.print(table)

    if result.pairwise_deltas:
        _stdout_console.print("Pairwise differences (left minus right):", markup=False)
        for d in result.pairwise_deltas:
            _stdout_console.print(
                f"  {d.left_iso3} - {d.right_iso3}: "
                f"{_fmt_signed_persons(d.absolute_change_diff_persons)} persons | "
                f"{d.total_pct_change_diff_pp:+.2f} pp total | "
                f"{d.annualized_growth_diff_pp:+.2f} pp/yr annualized",
                markup=False,
            )

    _stdout_console.print(
        f"Sources: {', '.join(result.source_ids)} | "
        f"Observation types: {', '.join(result.observation_types)}",
        markup=False,
    )
    _stdout_console.print("Caveats:", markup=False)
    for caveat in result.caveats:
        _stdout_console.print(f"  - {caveat}", markup=False)


def _parse_origins_csv(raw: str) -> tuple[int, ...]:
    parts = [token.strip() for token in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"Invalid --origins list {raw!r}: expected comma-separated integer years")
    parsed: list[int] = []
    for token in parts:
        try:
            yr = int(token)
        except ValueError as exc:
            raise ValueError(
                f"Invalid year {token!r} in --origins {raw!r}: expected integer years"
            ) from exc
        parsed.append(yr)
    return tuple(parsed)


@app.command("simulate")
def simulate_cmd(
    iso3: Annotated[str, typer.Argument(help="ISO-3 country code (e.g., PAK).")],
    origin: Annotated[
        int,
        typer.Option("--origin", help="Origin year (Jan-1 stock, <= 2023)."),
    ] = 2023,
    horizon: Annotated[
        int,
        typer.Option("--horizon", help="Projection horizon in years (1..75)."),
    ] = 30,
    tfr_target: Annotated[
        float | None,
        typer.Option("--tfr-target", help="Target TFR (births/woman); omit to hold origin TFR."),
    ] = None,
    tfr_years: Annotated[
        int,
        typer.Option("--tfr-years", help="Years for linear TFR convergence."),
    ] = 15,
    e0_delta: Annotated[
        float,
        typer.Option("--e0-delta", help="Life expectancy shift in years (e.g., +3.0)."),
    ] = 0.0,
    mort_years: Annotated[
        int,
        typer.Option("--mort-years", help="Years for mortality shift convergence."),
    ] = 15,
    mig_mult: Annotated[
        float,
        typer.Option("--mig-mult", help="Multiplier on trailing 5-year baseline net migration."),
    ] = 1.0,
    mig_shock: Annotated[
        float,
        typer.Option("--mig-shock", help="Annual additive migration shock in persons/year."),
    ] = 0.0,
    decompose: Annotated[
        bool,
        typer.Option(
            "--decompose/--no-decompose",
            help="Include 3-run exact demographic momentum decomposition & dividend window.",
        ),
    ] = True,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit pure machine-readable JSON to stdout."),
    ] = False,
) -> None:
    """Run a single-year Leslie cohort-component scenario and optional momentum decomposition."""
    db_path = _default_db_path(db)
    try:
        req = SimulateCohortRequest(
            iso3=iso3,
            origin_year=origin,
            horizon_years=horizon,
            tfr_target=tfr_target,
            tfr_convergence_years=tfr_years,
            migration_multiplier=mig_mult,
            annual_migration_shock=mig_shock,
            life_expectancy_delta_years=e0_delta,
            mortality_convergence_years=mort_years,
            include_momentum_decomposition=decompose,
        )
        with PopIntelStore(db_path, read_only=True) as store:
            envelope = simulate_cohort(store, req)
    except PopIntelError as exc:
        _fail_domain_error(exc)

    sim_data = envelope.data
    if as_json:
        typer.echo(sim_data.model_dump_json(indent=2))
        return

    table = Table(
        title=(
            f"PopIntel Cohort Simulation: {sim_data.iso3} "
            f"({sim_data.origin_year}-{sim_data.target_year}, {sim_data.horizon_years}y)"
        ),
        box=box.ASCII,
    )
    table.add_column("Metric", style="bold", no_wrap=True)
    table.add_column("Value", justify="right", no_wrap=True)
    table.add_row(f"Population {sim_data.origin_year} (Jan-1)", _fmt_persons(sim_data.pop_origin))
    table.add_row(f"Population {sim_data.target_year} (Jan-1)", _fmt_persons(sim_data.pop_target))
    table.add_row(
        "Absolute Change (persons)",
        _fmt_signed_persons(sim_data.absolute_change_persons),
    )
    table.add_row("Total % Change", _fmt_signed_pct(sim_data.total_pct_change))
    table.add_row("Annualized Growth (%/yr)", _fmt_signed_pct(sim_data.annualized_growth_pct))
    table.add_row(
        "TFR Path (step 1 -> end)",
        f"{sim_data.tfr_start:.2f} -> {sim_data.tfr_end:.2f}",
    )
    _stdout_console.print(table)

    mom = sim_data.momentum_decomposition
    if mom is not None:
        mom_tbl = Table(
            title="Exact Demographic Momentum Decomposition (M -> B0 -> B)",
            box=box.ASCII,
        )
        mom_tbl.add_column("Component", style="bold", no_wrap=True)
        mom_tbl.add_column("Persons", justify="right", no_wrap=True)
        mom_tbl.add_row(
            "Age-structure momentum (P_M - P_0)",
            _fmt_signed_persons(mom.momentum_contribution),
        )
        mom_tbl.add_row(
            "Fertility above/below replacement (P_B0 - P_M)",
            _fmt_signed_persons(mom.fertility_above_replacement_contribution),
        )
        mom_tbl.add_row(
            "Net migration contribution (P_B - P_B0)",
            _fmt_signed_persons(mom.migration_contribution),
        )
        mom_tbl.add_row(
            "Total change (P_B - P_0)",
            _fmt_signed_persons(mom.total_change),
        )
        mom_tbl.add_row(
            f"Replacement TFR used ({mom.replacement_tfr_source})",
            f"{mom.replacement_tfr_used:.4f}",
        )
        _stdout_console.print(mom_tbl)

    dw = sim_data.dividend_window
    if dw is not None:
        if dw.status == "active":
            win_desc = (
                f"ACTIVE: {dw.first_year}-{dw.last_year} "
                f"({dw.duration_years} qualifying yrs; "
                f"peak working-age share {dw.peak_working_age_share:.2f}% "
                f"in {dw.peak_year}, min DR={dw.min_dependency_ratio:.1f})"
            )
        else:
            win_desc = (
                f"NONE (peak working-age share {dw.peak_working_age_share:.2f}% "
                f"in {dw.peak_year}, min DR={dw.min_dependency_ratio:.1f})"
            )
        _stdout_console.print(f"Demographic Dividend Window: {win_desc}", markup=False)

    _stdout_console.print("Assumptions:", markup=False)
    for item in sim_data.assumptions:
        _stdout_console.print(f"  - {item}", markup=False)


@app.command("backtest-sim")
def backtest_sim_cmd(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", help="JSON backtest report output path."),
    ] = Path("reports/simulator_backtest.json"),
    origins: Annotated[
        str | None,
        typer.Option("--origins", help="Comma-separated origin years (e.g., 2000,2005,2010,2013)."),
    ] = None,
    horizon: Annotated[
        int | None,
        typer.Option("--horizon", help="Backtest horizon in years (must satisfy origin+h<=2023)."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit pure machine-readable JSON to stdout."),
    ] = False,
) -> None:
    """Backtest Leslie simulator (oracle_rates & frozen_rates) and record NFR-01 latency."""
    parsed_origins: tuple[int, ...] | None = None
    if origins is not None:
        try:
            parsed_origins = _parse_origins_csv(origins)
        except ValueError as exc:
            _stderr_console.print(f"[invalid_origins] {exc}", markup=False)
            raise typer.Exit(code=2) from exc

    db_path = _default_db_path(db)
    try:
        with PopIntelStore(db_path, read_only=True) as store:
            report = run_simulator_backtest(
                store,
                origins=parsed_origins,
                horizon_years=horizon,
                output_path=output,
            )
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except (ValueError, OSError) as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    _stdout_console.print(
        f"Backtest report written to {output} in {report.wall_seconds:.2f}s "
        f"(origins={list(report.origins)}, horizon={report.horizon_years}y, "
        f"skipped={len(report.skipped_country_origins)}).",
        markup=False,
    )

    table = Table(title="Leslie Simulator Historical Backtest (Unfiltered Headline)", box=box.ASCII)
    table.add_column("Mode", style="bold", no_wrap=True)
    table.add_column("N", justify="right", no_wrap=True)
    table.add_column("Pop MAPE %", justify="right", no_wrap=True)
    table.add_column("Pop MedAPE %", justify="right", no_wrap=True)
    table.add_column("Pop MAE", justify="right", no_wrap=True)
    table.add_column("MedAge MAE (y)", justify="right", no_wrap=True)
    table.add_column("DR MAE (pp)", justify="right", no_wrap=True)
    for m in (report.oracle_rates, report.frozen_rates):
        table.add_row(
            m.mode,
            str(m.n_country_origins),
            f"{m.total_pop_mape_pct:.4f}%",
            f"{m.total_pop_median_ape_pct:.4f}%",
            _fmt_persons(m.total_pop_mae_persons),
            f"{m.median_age_mae_years:.4f}",
            f"{m.dependency_ratio_mae_pp:.4f}",
        )
    _stdout_console.print(table)

    tw = report.oracle_tripwire
    verdict = "PASS" if tw.passed else "EXCEEDED"
    _stdout_console.print(
        f"Oracle tripwire (provisional): {tw.measured_mape_pct:.4f}% vs "
        f"{tw.threshold_mape_pct:.2f}% -> {verdict}",
        markup=False,
    )
    if report.latency_benchmark is not None:
        lb = report.latency_benchmark
        _stdout_console.print(
            f"NFR-01 Latency (1 country x {lb.horizon_years}y active scenario, n={lb.n_runs}): "
            f"p50={lb.p50_ms:.2f}ms | p95={lb.p95_ms:.2f}ms | max={lb.max_ms:.2f}ms "
            f"(SLO < {lb.slo_p95_ms}ms: {lb.passes_slo}, CI guard < {lb.ci_guard_ms}ms: "
            f"{lb.passes_ci_guard})",
            markup=False,
        )


@app.command("serve")
def serve_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host (127.0.0.1 recommended; no auth in v0.1.0)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="TCP port for FastAPI / Uvicorn."),
    ] = 8000,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Read-only DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
) -> None:
    """Launch the local FastAPI REST server (Swagger UI at /docs)."""
    try:
        import uvicorn

        from popintel.api.app import create_app
    except ImportError as exc:
        _stderr_console.print(
            '[missing_extra] API extras not installed. Run `pip install -e ".[api]"`.',
            markup=False,
        )
        raise typer.Exit(code=1) from exc

    db_path = _default_db_path(db)
    api_app = create_app(db_path=db_path)
    _stdout_console.print(
        f"Starting PopIntel API on http://{host}:{port} (docs: http://{host}:{port}/docs, "
        f"db={db_path})",
        markup=False,
    )
    uvicorn.run(api_app, host=host, port=port)


def _resolve_ui_app_path() -> Path:
    return Path(__file__).resolve().parent / "ui" / "app.py"


def _terminate_process(proc: subprocess.Popen[bytes] | None, *, wait_seconds: float = 5.0) -> None:
    """Terminate a child subprocess cleanly with kill() fallback (safe on Windows)."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)


def _wait_for_api_startup(
    api_proc: subprocess.Popen[bytes],
    health_url: str,
    *,
    timeout_seconds: float = 45.0,
    poll_interval_seconds: float = 0.25,
) -> tuple[bool, str]:
    """Poll /health until the API is listening, failing fast if the subprocess crashes."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        exit_code = api_proc.poll()
        if exit_code is not None:
            return (
                False,
                f"API process exited prematurely with code {exit_code} before becoming ready.",
            )
        try:
            response = httpx.get(health_url, timeout=1.0)
            if response.status_code == 200:
                return True, "ok"
            if response.status_code == 503:
                try:
                    payload = response.json()
                    if isinstance(payload, dict) and (
                        isinstance(payload.get("error"), dict)
                        and payload["error"].get("code") == "not_ready"
                    ):
                        return True, "not_ready"
                except ValueError:
                    pass
        except httpx.RequestError:
            pass
        time.sleep(poll_interval_seconds)

    return False, f"Timed out after {timeout_seconds:.1f}s waiting for {health_url}."


@app.command("demo")
def demo_cmd(
    api_host: Annotated[
        str,
        typer.Option("--api-host", help="Bind host for FastAPI (127.0.0.1 recommended)."),
    ] = "127.0.0.1",
    api_port: Annotated[
        int,
        typer.Option("--api-port", help="TCP port for FastAPI / Uvicorn."),
    ] = 8000,
    ui_host: Annotated[
        str,
        typer.Option("--ui-host", help="Bind host for Streamlit UI."),
    ] = "127.0.0.1",
    ui_port: Annotated[
        int,
        typer.Option("--ui-port", help="TCP port for Streamlit UI."),
    ] = 8501,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Read-only DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--no-headless",
            help="Run Streamlit in headless mode without auto-opening a browser.",
        ),
    ] = False,
) -> None:
    """Launch both the local FastAPI API and thin Streamlit UI together (Demo 1)."""
    required_pkgs = ("fastapi", "uvicorn", "streamlit", "httpx")
    missing = [pkg for pkg in required_pkgs if importlib.util.find_spec(pkg) is None]
    if missing:
        _stderr_console.print(
            f"[missing_extra] Missing packages: {', '.join(missing)}. "
            'Run `pip install -e ".[api,ui]"`.',
            markup=False,
        )
        raise typer.Exit(code=1)

    ui_app_path = _resolve_ui_app_path()
    if not ui_app_path.is_file():
        _stderr_console.print(
            f"[missing_ui] Streamlit entrypoint not found at {ui_app_path}.",
            markup=False,
        )
        raise typer.Exit(code=1)

    db_path = _default_db_path(db)
    api_url = f"http://{api_host}:{api_port}"
    ui_url = f"http://{ui_host}:{ui_port}"
    health_url = f"{api_url}/health"

    api_cmd = [
        sys.executable,
        "-m",
        "popintel.cli",
        "serve",
        "--host",
        api_host,
        "--port",
        str(api_port),
        "--db",
        str(db_path),
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_app_path),
        "--server.address",
        ui_host,
        "--server.port",
        str(ui_port),
        "--server.headless",
        "true" if headless else "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    ui_env = {**os.environ, "POPINTEL_API_URL": api_url}

    api_proc: subprocess.Popen[bytes] | None = None
    ui_proc: subprocess.Popen[bytes] | None = None
    try:
        _stdout_console.print(
            f"Starting PopIntel API at {api_url} (db={db_path})...",
            markup=False,
        )
        api_proc = subprocess.Popen(api_cmd)

        ready, status_detail = _wait_for_api_startup(api_proc, health_url)
        if not ready:
            _stderr_console.print(f"[api_startup_failed] {status_detail}", markup=False)
            raise typer.Exit(code=1)

        if status_detail == "not_ready":
            _stdout_console.print(
                "Note: API is listening but database is not ready yet; "
                "run `popintel ingest --sample` to populate data.",
                markup=False,
            )

        _stdout_console.print(
            f"Starting PopIntel Streamlit UI at {ui_url} (POPINTEL_API_URL={api_url})...",
            markup=False,
        )
        ui_proc = subprocess.Popen(ui_cmd, env=ui_env)

        _stdout_console.print(
            f"PopIntel Demo ready | API Docs: {api_url}/docs | UI: {ui_url} | "
            "Press Ctrl+C to stop.",
            markup=False,
        )

        while True:
            api_rc = api_proc.poll()
            if api_rc is not None:
                _stderr_console.print(
                    f"[demo_stopped] API subprocess exited with code {api_rc}.",
                    markup=False,
                )
                raise typer.Exit(code=api_rc if api_rc != 0 else 1)

            ui_rc = ui_proc.poll()
            if ui_rc is not None:
                if ui_rc != 0:
                    _stderr_console.print(
                        f"[demo_stopped] Streamlit UI subprocess exited with code {ui_rc}.",
                        markup=False,
                    )
                    raise typer.Exit(code=ui_rc)
                break
            time.sleep(0.3)
    except KeyboardInterrupt:
        _stdout_console.print("Stopping PopIntel API and Streamlit UI...", markup=False)
    finally:
        _terminate_process(ui_proc)
        _terminate_process(api_proc)


@app.command("index-docs")
def index_docs_cmd(
    path: Annotated[
        Path | None,
        typer.Option(
            "--path",
            help="Optional PDF/Markdown file or directory (defaults to curated PopIntel docs).",
        ),
    ] = None,
    use_hashing_stub: Annotated[
        bool,
        typer.Option(
            "--use-hashing-stub",
            help="Use offline deterministic 384-dim HashingEmbedder instead of FastEmbed ONNX.",
        ),
    ] = False,
    clear: Annotated[
        bool,
        typer.Option(
            "--clear/--no-clear",
            help="Clear existing document_chunks before indexing to guarantee vector consistency.",
        ),
    ] = True,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB database path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit pure machine-readable JSON to stdout."),
    ] = False,
) -> None:
    """Index PDF/Markdown methodology docs into DuckDB (pypdf + FastEmbed/Hashing)."""
    from popintel.rag.embedder import FastEmbedEmbedder, HashingEmbedder, TextEmbedder
    from popintel.rag.indexer import (
        DocumentSpec,
        index_builtin_methodology_docs,
        index_documents,
    )

    db_path = _default_db_path(db)
    embedder: TextEmbedder = HashingEmbedder(dim=384) if use_hashing_stub else FastEmbedEmbedder()

    try:
        with PopIntelStore(db_path, read_only=False) as store:
            if path is None:
                summary = index_builtin_methodology_docs(
                    store,
                    embedder=embedder,
                    clear_existing=clear,
                )
            else:
                files: list[Path]
                if path.is_file():
                    files = [path]
                elif path.is_dir():
                    files = sorted(
                        p
                        for p in path.rglob("*")
                        if p.is_file() and p.suffix.lower() in (".pdf", ".md", ".markdown", ".txt")
                    )
                else:
                    raise FileNotFoundError(f"Path not found: {path}")
                if not files:
                    raise FileNotFoundError(f"No .pdf/.md/.txt files found under {path}")
                specs = [
                    DocumentSpec(
                        doc_id=p.stem.lower().replace(" ", "_"),
                        path=p,
                        title=p.stem.replace("_", " ").replace("-", " ").title(),
                        publisher="Local Methodology Document",
                        source_url=str(p),
                    )
                    for p in files
                ]
                summary = index_documents(
                    store,
                    specs,
                    embedder=embedder,
                    clear_existing=clear,
                )
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except (ValueError, OSError) as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(summary.model_dump_json(indent=2))
        return

    _stdout_console.print(
        f"Indexed {summary.documents_indexed} document(s) ({summary.chunks_indexed} chunks) "
        f"using embedder='{summary.embedder_name}' (dim={summary.embedding_dim}) into {db_path}.",
        markup=False,
    )


@app.command("mcp")
def mcp_cmd(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Read-only DuckDB path (defaults to POPINTEL_DB_PATH)."),
    ] = None,
) -> None:
    """Run the PopIntel FastMCP 4.x server over stdio (Claude Desktop / Cursor / Gemini CLI)."""
    if importlib.util.find_spec("fastmcp") is None:
        _stderr_console.print(
            '[missing_extra] FastMCP is not installed. Run `pip install -e ".[api]"`.',
            markup=False,
        )
        raise typer.Exit(code=1)

    from popintel.mcp.server import run_stdio_mcp_server

    db_path = _default_db_path(db)
    try:
        run_stdio_mcp_server(db_path=db_path)
    except PopIntelError as exc:
        _fail_domain_error(exc)
    except (ValueError, OSError) as exc:
        _stderr_console.print(f"[error] {exc}", markup=False)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
