"""Static contract tests for Dockerfile, docker-compose.yml, and .dockerignore (T7.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_cpu_python312_libgomp_nonroot_and_stdlib_healthcheck() -> None:
    """Verify Dockerfile meets Python 3.12, LightGBM libgomp1, non-root, and healthcheck rules."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    code_only = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    low = code_only.lower()

    assert "FROM python:3.12-slim" in code_only
    assert "libgomp1" in code_only
    assert "rm -rf /var/lib/apt/lists/*" in code_only
    assert "HEALTHCHECK" in code_only
    assert "urllib.request" in code_only
    assert "curl" not in low

    # Non-root user must be switched to AFTER creating and chown-ing writable dirs
    chown_idx = code_only.find("chown -R popintel:popintel")
    user_idx = code_only.find("USER popintel")
    assert chown_idx != -1, "Dockerfile must chown writable directories to popintel user"
    assert user_idx != -1, "Dockerfile must switch to non-root USER popintel"
    assert chown_idx < user_idx, "chown must happen before USER popintel"
    assert "/app/data/processed" in code_only
    assert "/app/artifacts" in code_only

    # Zero GPU/AGPL/banned dependencies
    for forbidden in ("torch", "cuda", "pymupdf", "mlflow"):
        assert forbidden not in low


def test_docker_compose_localhost_bindings_ro_api_and_strict_api_only_ui() -> None:
    """Verify Compose v2 contract: 127.0.0.1 ports, ro DuckDB on api, zero DB mount on ui."""
    compose_raw = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose: dict[str, Any] = yaml.safe_load(compose_raw)
    assert isinstance(compose, dict)

    services: dict[str, Any] = compose["services"]
    assert set(services.keys()) == {"init-sample", "api", "ui"}
    assert "popintel_data" in compose.get("volumes", {})

    # Zero external daemon containers (PostgreSQL, Redis, Chroma, Kafka, etc.)
    banned_daemons = ("postgres", "redis", "chroma", "kafka", "mongo", "qdrant", "weaviate")
    for svc_name, svc in services.items():
        img = str(svc.get("image", "")).lower()
        assert not any(d in img for d in banned_daemons), f"Forbidden daemon in {svc_name}: {img}"

        # Every published host port MUST bind strictly to 127.0.0.1:
        for port_mapping in svc.get("ports") or []:
            assert str(port_mapping).startswith("127.0.0.1:"), (
                f"Service {svc_name} port {port_mapping!r} must bind strictly to 127.0.0.1:"
            )

    # init-sample seeds DuckDB read-write into popintel_data volume
    init_svc = services["init-sample"]
    assert init_svc.get("restart") == "no"
    assert "popintel_data:/app/data/processed" in (init_svc.get("volumes") or [])

    # api mounts popintel_data read-only, waits for init-sample, uses structured optional env_file
    api_svc = services["api"]
    assert api_svc["depends_on"]["init-sample"]["condition"] == "service_completed_successfully"
    assert "popintel_data:/app/data/processed:ro" in (api_svc.get("volumes") or [])
    assert api_svc.get("env_file") == [{"path": ".env", "required": False}]
    assert "healthcheck" in api_svc
    assert "127.0.0.1:8000:8000" in api_svc["ports"]

    # ui is strictly API-only (zero DB volume mounts) and matches api_client.py env var verbatim
    ui_svc = services["ui"]
    assert ui_svc["depends_on"]["api"]["condition"] == "service_healthy"
    assert not ui_svc.get("volumes"), "Streamlit UI container must NEVER mount DuckDB volumes"
    assert "127.0.0.1:8501:8501" in ui_svc["ports"]

    api_client_src = (ROOT / "src" / "popintel" / "ui" / "api_client.py").read_text(
        encoding="utf-8"
    )
    assert 'os.getenv("POPINTEL_API_URL"' in api_client_src
    assert ui_svc["environment"]["POPINTEL_API_URL"] == "http://api:8000"


def test_dockerignore_excludes_secrets_and_raw_data_while_keeping_sample() -> None:
    """Verify .dockerignore strips secrets, venv, and raw/processed DBs while keeping sample."""
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    line_set = set(lines)

    for must_exclude in (".env", ".venv/", ".git/", "data/raw/", "data/processed/", "artifacts/"):
        assert must_exclude in line_set, (
            f".dockerignore missing required exclusion {must_exclude!r}"
        )

    for must_keep in ("data/sample/", "configs/", "sql/", "src/", "web/", "docs/", "reports/"):
        assert must_keep not in line_set, f".dockerignore must not exclude {must_keep!r}"
