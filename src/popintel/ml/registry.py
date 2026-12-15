"""SHA-256 model artifact storage, DuckDB model_registry, and experiments.csv logger (T4.4)."""

from __future__ import annotations

import contextlib
import csv
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from popintel.config import load_modeling_config
from popintel.data.base import sha256_file
from popintel.db.store import PopIntelStore
from popintel.exceptions import (
    ModelArtifactInvalidError,
    NotReadyError,
    ProjectedDataForbiddenError,
)

ModelTaskType = Literal["regression", "classification", "clustering", "cohort_sim"]
ExperimentStatus = Literal["ok", "failed"]

DEFAULT_EXPERIMENTS_CSV = Path("reports/experiments.csv")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/models")

EXPERIMENT_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "timestamp_utc",
    "git_commit",
    "dataset_version",
    "phase_stage",
    "fold_id",
    "is_sealed_holdout",
    "holdout_reuse",
    "model_family",
    "status",
    "n_evaluated",
    "mae_pp",
    "rmse_pp",
    "bias_pp",
    "r2",
    "rel_mae_vs_persistence",
    "diff_ci_low",
    "diff_ci_high",
    "rel_mae_ci_low",
    "rel_mae_ci_high",
    "implied_pop_mape_pct",
    "runtime_seconds",
    "hyperparams_json",
    "artifact_sha256",
    "notes",
)


class ModelRegistryRecord(BaseModel):
    """Row contract matching sql/schema.sql model_registry (MODEL-06)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version: str
    model_family: str
    task_type: ModelTaskType
    target_name: str
    horizon_years: int | None = None
    feature_schema_json: str
    hyperparams_json: str
    metrics_json: str
    dataset_version: str
    trained_cutoff_year: int
    artifact_sha256: str
    artifact_path: str
    created_at_utc: str
    is_active: bool = False


class ExperimentLogRow(BaseModel):
    """Structured row appended to reports/experiments.csv on every benchmark run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    timestamp_utc: str
    git_commit: str
    dataset_version: str
    phase_stage: str
    fold_id: str
    is_sealed_holdout: bool
    holdout_reuse: bool = False
    model_family: str
    status: ExperimentStatus = "ok"
    n_evaluated: int = 0
    mae_pp: float | None = None
    rmse_pp: float | None = None
    bias_pp: float | None = None
    r2: float | None = None
    rel_mae_vs_persistence: float | None = None
    diff_ci_low: float | None = None
    diff_ci_high: float | None = None
    rel_mae_ci_low: float | None = None
    rel_mae_ci_high: float | None = None
    implied_pop_mape_pct: float | None = None
    runtime_seconds: float = 0.0
    hyperparams_json: str = "{}"
    artifact_sha256: str = ""
    notes: str = ""


def get_git_commit_sha() -> str:
    """Return short HEAD git SHA or 'uncommitted' when no commit exists yet."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "uncommitted"


def save_model_artifact(artifact: Any, artifact_path: Path) -> str:
    """Serialize a fitted model bundle atomically with joblib and return its hex SHA-256."""
    try:
        import joblib  # type: ignore[import-untyped]
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (joblib) are required to serialize model artifacts.",
            details={"missing_dependency": "joblib"},
        ) from exc
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = artifact_path.with_suffix(artifact_path.suffix + ".tmp")
    try:
        joblib.dump(artifact, tmp_path, compress=3)
        os.replace(tmp_path, artifact_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(artifact_path)


def load_verified_model_artifact(artifact_path: Path, expected_sha256: str) -> Any:
    """Verify SHA-256 digest BEFORE unpickling a joblib model artifact (NFR-06 / MODEL-06)."""
    if not artifact_path.is_file():
        raise ModelArtifactInvalidError(
            f"Model artifact not found: {artifact_path}",
            details={"artifact_path": str(artifact_path)},
        )
    actual_sha256 = sha256_file(artifact_path)
    if actual_sha256.lower() != expected_sha256.strip().lower():
        raise ModelArtifactInvalidError(
            f"SHA-256 mismatch for model artifact {artifact_path.name}: "
            f"expected {expected_sha256}, got {actual_sha256}. Refusing to deserialize.",
            details={
                "artifact_name": artifact_path.name,
                "expected_sha256": expected_sha256,
                "actual_sha256": actual_sha256,
            },
        )
    try:
        import joblib
    except ImportError as exc:
        raise NotReadyError(
            "Optional [ml] dependencies (joblib) are required to load model artifacts.",
            details={"missing_dependency": "joblib"},
        ) from exc
    return joblib.load(artifact_path)


def _parse_naive_utc(ts_iso: str) -> datetime:
    dt = datetime.fromisoformat(ts_iso)
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def register_model_in_store(
    store: PopIntelStore,
    record: ModelRegistryRecord,
    *,
    set_active: bool = True,
) -> None:
    """Persist a model version into DuckDB model_registry enforcing trained_cutoff_year <= 2023."""
    hard_cutoff = load_modeling_config().temporal_protocol.hard_observed_cutoff_year
    if record.trained_cutoff_year > hard_cutoff:
        raise ProjectedDataForbiddenError(
            f"Refusing to register model {record.model_version!r} with "
            f"trained_cutoff_year={record.trained_cutoff_year} > {hard_cutoff}.",
            details={
                "model_version": record.model_version,
                "trained_cutoff_year": record.trained_cutoff_year,
                "hard_observed_cutoff_year": hard_cutoff,
            },
        )

    created_ts = _parse_naive_utc(record.created_at_utc)
    store.execute("BEGIN TRANSACTION")
    try:
        if set_active:
            store.execute(
                "UPDATE model_registry SET is_active = FALSE "
                "WHERE task_type = ? AND target_name = ?",
                [record.task_type, record.target_name],
            )
        store.execute(
            """
            INSERT INTO model_registry (
                model_version, model_family, task_type, target_name, horizon_years,
                feature_schema_json, hyperparams_json, metrics_json, dataset_version,
                trained_cutoff_year, artifact_sha256, artifact_path, created_at_utc, is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (model_version) DO UPDATE SET
                model_family = excluded.model_family,
                task_type = excluded.task_type,
                target_name = excluded.target_name,
                horizon_years = excluded.horizon_years,
                feature_schema_json = excluded.feature_schema_json,
                hyperparams_json = excluded.hyperparams_json,
                metrics_json = excluded.metrics_json,
                dataset_version = excluded.dataset_version,
                trained_cutoff_year = excluded.trained_cutoff_year,
                artifact_sha256 = excluded.artifact_sha256,
                artifact_path = excluded.artifact_path,
                created_at_utc = excluded.created_at_utc,
                is_active = excluded.is_active
            """,
            [
                record.model_version,
                record.model_family,
                record.task_type,
                record.target_name,
                record.horizon_years,
                record.feature_schema_json,
                record.hyperparams_json,
                record.metrics_json,
                record.dataset_version,
                record.trained_cutoff_year,
                record.artifact_sha256,
                record.artifact_path,
                created_ts,
                bool(set_active or record.is_active),
            ],
        )
        store.execute("COMMIT")
    except Exception:
        store.execute("ROLLBACK")
        raise


def get_active_model_record(
    store: PopIntelStore,
    *,
    task_type: ModelTaskType = "regression",
    target_name: str = "annualized_5y_growth_pct",
) -> ModelRegistryRecord | None:
    """Return the active model_registry entry for (task_type, target_name), if any."""
    row = store.execute(
        """
        SELECT
            model_version, model_family, task_type, target_name, horizon_years,
            feature_schema_json, hyperparams_json, metrics_json, dataset_version,
            trained_cutoff_year, artifact_sha256, artifact_path, created_at_utc, is_active
        FROM model_registry
        WHERE task_type = ? AND target_name = ? AND is_active = TRUE
        ORDER BY created_at_utc DESC
        LIMIT 1
        """,
        [task_type, target_name],
    ).fetchone()
    if row is None:
        return None
    created_str = row[12].isoformat() if hasattr(row[12], "isoformat") else str(row[12])
    return ModelRegistryRecord(
        model_version=str(row[0]),
        model_family=str(row[1]),
        task_type=row[2],
        target_name=str(row[3]),
        horizon_years=None if row[4] is None else int(row[4]),
        feature_schema_json=str(row[5]),
        hyperparams_json=str(row[6]),
        metrics_json=str(row[7]),
        dataset_version=str(row[8]),
        trained_cutoff_year=int(row[9]),
        artifact_sha256=str(row[10]),
        artifact_path=str(row[11]),
        created_at_utc=created_str,
        is_active=bool(row[13]),
    )


def append_experiment_log(
    row: ExperimentLogRow,
    *,
    csv_path: Path = DEFAULT_EXPERIMENTS_CSV,
) -> Path:
    """Append a structured experiment row (including status='failed') to reports/experiments.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    dumped = row.model_dump()

    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPERIMENT_CSV_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                col: ("" if dumped.get(col) is None else dumped[col])
                for col in EXPERIMENT_CSV_COLUMNS
            }
        )
    return csv_path


def has_prior_holdout_run(
    csv_path: Path = DEFAULT_EXPERIMENTS_CSV,
    *,
    fold_id: str = "fold_3_holdout",
) -> bool:
    """Return True if reports/experiments.csv already logs a completed sealed holdout run."""
    if not csv_path.is_file():
        return False
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            if (
                rec.get("fold_id") == fold_id
                and str(rec.get("is_sealed_holdout", "")).lower() == "true"
                and rec.get("status") == "ok"
            ):
                return True
    return False
