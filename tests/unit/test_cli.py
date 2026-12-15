"""Unit tests for the Typer CLI and data quality report generator (T1.8 / DATA-06)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store
from typer.testing import CliRunner

from popintel import cli as cli_module
from popintel.analytics.quality import DataQualityReport
from popintel.cli import app
from popintel.db.store import PopIntelStore

runner = CliRunner()


@pytest.fixture(scope="module")
def synthetic_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("cli_synth") / "synth.duckdb"
    with PopIntelStore(path) as store:
        seed_synthetic_store(store, years=(2021, 2022, 2023, 2024), include_nulls=True)
    return path


def test_cli_quality_report_writes_valid_json_and_tracks_missingness(
    synthetic_db: Path,
    tmp_path: Path,
) -> None:
    db_path = synthetic_db
    out_json = tmp_path / "reports" / "data_quality.json"

    res = runner.invoke(
        app,
        ["quality-report", "--db", str(db_path), "--output", str(out_json)],
    )
    assert res.exit_code == 0, res.output
    assert out_json.is_file()

    report = DataQualityReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert report.schema_meta["ingest_mode"] == "sample"
    assert report.country_coverage.total_countries == 3
    assert report.country_coverage.namibia_iso2_preserved is True
    assert report.demographics.estimated_max_year == 2023
    assert report.demographics.projected_min_year == 2024
    assert report.accounting_identity.max_estimated_identity_year == 2022
    assert report.accounting_identity.checked_country_years > 0

    tfr_stats = next(i for i in report.demographics.indicators if i.indicator_id == "tfr")
    assert tfr_stats.missing_rows == 1
    assert tfr_stats.missing_rate > 0.0

    # Pure --json stdout mode (zero Rich ANSI codes, valid DataQualityReport JSON)
    out_json_2 = tmp_path / "reports" / "data_quality_stdout.json"
    json_res = runner.invoke(
        app,
        ["quality-report", "--db", str(db_path), "--output", str(out_json_2), "--json"],
    )
    assert json_res.exit_code == 0, json_res.output
    assert "\x1b[" not in json_res.stdout
    parsed_stdout = json.loads(json_res.stdout)
    report_from_stdout = DataQualityReport.model_validate(parsed_stdout)
    assert report_from_stdout.country_coverage.total_countries == 3
    assert report_from_stdout.demographics.estimated_max_year == 2023


def test_cli_compare_prints_pct_and_absolute_and_pure_json(synthetic_db: Path) -> None:
    db_path = synthetic_db

    table_res = runner.invoke(
        app,
        ["compare", "PAK", "JPN", "--start", "2022", "--end", "2023", "--db", str(db_path)],
    )
    assert table_res.exit_code == 0, table_res.output
    assert "PAK" in table_res.stdout
    assert "JPN" in table_res.stdout
    assert "Abs Change" in table_res.stdout
    assert "Annual %/yr" in table_res.stdout
    assert "%" in table_res.stdout
    assert "\u2026" not in table_res.stdout  # never truncate numbers with Unicode ellipsis
    assert "Crude birth and death rates" in table_res.stdout
    # Output must stay cp1252-encodable on native Windows consoles.
    table_res.stdout.encode("cp1252")

    json_res = runner.invoke(
        app,
        [
            "compare",
            "PAK",
            "JPN",
            "--start",
            "2022",
            "--end",
            "2023",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert json_res.exit_code == 0, json_res.output
    assert "\x1b[" not in json_res.stdout  # zero ANSI escape codes in pure JSON output
    payload = json.loads(json_res.stdout)
    assert payload["start_year"] == 2022
    assert payload["end_year"] == 2023
    assert [e["iso3"] for e in payload["entries"]] == ["PAK", "JPN"]
    assert "absolute_change_persons" in payload["entries"][0]
    assert "annualized_growth_pct" in payload["entries"][0]
    assert len(payload["pairwise_deltas"]) == 1


def test_cli_error_codes_and_flag_validation(synthetic_db: Path, tmp_path: Path) -> None:
    db_path = synthetic_db

    bad_range = runner.invoke(
        app,
        ["compare", "PAK", "JPN", "--start", "2023", "--end", "2022", "--db", str(db_path)],
    )
    assert bad_range.exit_code == 1
    assert "invalid_year_range" in bad_range.output

    bad_iso = runner.invoke(
        app,
        ["compare", "PAK", "ZZZ", "--start", "2022", "--end", "2023", "--db", str(db_path)],
    )
    assert bad_iso.exit_code == 1
    assert "unknown_country_code" in bad_iso.output

    missing_db = runner.invoke(
        app,
        [
            "compare",
            "PAK",
            "JPN",
            "--start",
            "2022",
            "--end",
            "2023",
            "--db",
            str(tmp_path / "nope.duckdb"),
        ],
    )
    assert missing_db.exit_code == 1
    assert "not_ready" in missing_db.output

    no_mode = runner.invoke(app, ["ingest"])
    assert no_mode.exit_code == 2

    both_modes = runner.invoke(app, ["ingest", "--sample", "--full"])
    assert both_modes.exit_code == 2


def test_cli_ingest_sample_and_build_sample_round_trip(tmp_path: Path) -> None:
    sample_db = tmp_path / "sample.duckdb"
    res_ingest = runner.invoke(app, ["ingest", "--sample", "--db", str(sample_db)])
    assert res_ingest.exit_code == 0, res_ingest.output
    assert "Loaded offline sample bundle" in res_ingest.stdout

    rebuilt_parquet = tmp_path / "rebuilt.parquet"
    rebuilt_manifest = tmp_path / "rebuilt.manifest.json"
    res_build = runner.invoke(
        app,
        [
            "build-sample",
            "--db",
            str(sample_db),
            "--output",
            str(rebuilt_parquet),
            "--manifest",
            str(rebuilt_manifest),
        ],
    )
    assert res_build.exit_code == 0, res_build.output
    assert rebuilt_parquet.is_file()
    assert rebuilt_manifest.is_file()


def test_cli_simulate_table_pure_json_and_bounds_error(synthetic_db: Path) -> None:
    db_path = synthetic_db

    table_res = runner.invoke(
        app,
        [
            "simulate",
            "PAK",
            "--origin",
            "2023",
            "--horizon",
            "10",
            "--tfr-target",
            "2.5",
            "--db",
            str(db_path),
        ],
    )
    assert table_res.exit_code == 0, table_res.output
    assert "PAK" in table_res.stdout
    assert "Exact Demographic Momentum Decomposition" in table_res.stdout
    assert "Assumptions:" in table_res.stdout
    assert "\u2026" not in table_res.stdout
    table_res.stdout.encode("cp1252")

    json_res = runner.invoke(
        app,
        [
            "simulate",
            "PAK",
            "--origin",
            "2023",
            "--horizon",
            "10",
            "--tfr-target",
            "2.5",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert json_res.exit_code == 0, json_res.output
    assert "\x1b[" not in json_res.stdout
    payload = json.loads(json_res.stdout)
    assert payload["iso3"] == "PAK"
    assert payload["origin_year"] == 2023
    assert payload["target_year"] == 2033
    assert payload["momentum_decomposition"] is not None
    assert abs(payload["momentum_decomposition"]["reconciliation_error"]) < 1e-6

    # Out-of-bounds TFR returns clean typed domain error code
    bad_tfr = runner.invoke(
        app,
        ["simulate", "PAK", "--tfr-target", "0.1", "--db", str(db_path)],
    )
    assert bad_tfr.exit_code == 1
    assert "input_out_of_bounds" in bad_tfr.output


def test_cli_backtest_sim_json_cutoff_guard_and_malformed_origins(
    synthetic_db: Path,
    tmp_path: Path,
) -> None:
    db_path = synthetic_db
    out_json = tmp_path / "bt_report.json"

    # Malformed --origins exits cleanly with code 2 (no raw traceback)
    bad_orig = runner.invoke(
        app,
        ["backtest-sim", "--origins", "2000, abc", "--db", str(db_path)],
    )
    assert bad_orig.exit_code == 2
    assert "invalid_origins" in bad_orig.output

    # Origin + horizon > 2023 rejected with projected_data_forbidden
    proj_orig = runner.invoke(
        app,
        [
            "backtest-sim",
            "--origins",
            "2014",
            "--horizon",
            "10",
            "--db",
            str(db_path),
            "--output",
            str(out_json),
        ],
    )
    assert proj_orig.exit_code == 1
    assert "projected_data_forbidden" in proj_orig.output

    # Valid tiny backtest (2021 -> 2023, horizon=2) with --json emits pure parseable JSON
    ok_res = runner.invoke(
        app,
        [
            "backtest-sim",
            "--origins",
            " 2021 ",
            "--horizon",
            "2",
            "--db",
            str(db_path),
            "--output",
            str(out_json),
            "--json",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "\x1b[" not in ok_res.stdout
    parsed = json.loads(ok_res.stdout)
    assert parsed["origins"] == [2021]
    assert parsed["horizon_years"] == 2
    assert parsed["latency_benchmark"] is not None
    assert out_json.is_file()


class _FakePopen:
    """Minimal subprocess.Popen stand-in for testing popintel demo supervision."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        exit_code: int | None = None,
    ) -> None:
        self.cmd = list(cmd)
        self.env = dict(env) if env is not None else None
        self.returncode: int | None = exit_code
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_cli_demo_help_and_clean_teardown_on_ctrl_c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    help_res = runner.invoke(app, ["demo", "--help"])
    assert help_res.exit_code == 0
    assert "--api-port" in help_res.stdout
    assert "--ui-port" in help_res.stdout
    assert "--db" in help_res.stdout
    assert "--headless" in help_res.stdout

    spawned: list[_FakePopen] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(cmd, env=kwargs.get("env"))
        spawned.append(proc)
        return proc

    monkeypatch.setattr(cli_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        cli_module,
        "_wait_for_api_startup",
        lambda _proc, _url: (True, "ok"),
    )

    def raise_ctrl_c(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module.time, "sleep", raise_ctrl_c)

    db_path = tmp_path / "demo.duckdb"
    res = runner.invoke(
        app,
        [
            "demo",
            "--api-port",
            "8123",
            "--ui-port",
            "8623",
            "--db",
            str(db_path),
            "--headless",
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(spawned) == 2

    api_proc, ui_proc = spawned
    assert api_proc.cmd[:4] == [sys.executable, "-m", "popintel.cli", "serve"]
    assert "--port" in api_proc.cmd and "8123" in api_proc.cmd
    assert ui_proc.cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert "--server.port" in ui_proc.cmd and "8623" in ui_proc.cmd
    assert ui_proc.env is not None
    assert ui_proc.env["POPINTEL_API_URL"] == "http://127.0.0.1:8123"
    assert api_proc.terminated is True
    assert ui_proc.terminated is True


def test_cli_demo_fails_fast_when_api_process_crashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    crashed_proc = _FakePopen(["python", "-m", "popintel.cli", "serve"], exit_code=2)

    t0 = time.monotonic()
    ok, msg = cli_module._wait_for_api_startup(
        crashed_proc,  # type: ignore[arg-type]
        "http://127.0.0.1:8999/health",
        timeout_seconds=15.0,
    )
    elapsed = time.monotonic() - t0
    assert ok is False
    assert "exited prematurely" in msg
    assert elapsed < 1.0

    spawned: list[_FakePopen] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(cmd, env=kwargs.get("env"), exit_code=1)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(cli_module.subprocess, "Popen", fake_popen)
    res = runner.invoke(app, ["demo", "--db", str(tmp_path / "missing.duckdb")])
    assert res.exit_code == 1
    assert "api_startup_failed" in res.output
    # UI subprocess must never be started if API startup fails
    assert len(spawned) == 1
