"""Unit tests for Vercel serverless bootstrapper, RAG fallback, vercel.json, and api/index.py."""

from __future__ import annotations

import errno
import importlib.util
import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from popintel.config import resolve_repo_root
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError
from popintel.rag.embedder import HashingEmbedder, resolve_embedder
from popintel.rag.indexer import RAG_EMBEDDER_META_KEY, DocumentSpec, index_documents
from popintel.rag.retriever import HybridMethodologyRetriever
from popintel.vercel_bootstrap import _resolve_target_path, ensure_vercel_db

REPO_ROOT = resolve_repo_root()


def test_ensure_vercel_db_warm_reuse_skips_download_and_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm invocation reuses an existing non-empty DuckDB file immediately."""
    target = tmp_path / "popintel.duckdb"
    target.write_bytes(b"existing-warm-duckdb-bytes")

    # Even with an unreachable URL set, warm reuse must return immediately without touching network.
    monkeypatch.setenv("POPINTEL_DB_URL", "https://example.invalid/should-not-be-called.duckdb")

    called = False

    def _fail_transport(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        raise AssertionError("HTTP transport must not be called on warm reuse.")

    with httpx.Client(transport=httpx.MockTransport(_fail_transport)) as client:
        resolved = ensure_vercel_db(target_path=target, http_client=client)

    assert resolved == target
    assert not called
    assert target.read_bytes() == b"existing-warm-duckdb-bytes"


def test_ensure_vercel_db_atomic_download_and_secret_safe_errors(
    tmp_path: Path,
) -> None:
    """POPINTEL_DB_URL streams atomically via os.replace and never leaks signed URL tokens."""
    # Create a real minimal DuckDB file as the remote payload bytes.
    seed_path = tmp_path / "seed.duckdb"
    with PopIntelStore(seed_path, read_only=False) as seed_store:
        seed_store.bootstrap_schema(ingest_mode="sample")
    payload_bytes = seed_path.read_bytes()
    assert len(payload_bytes) > 0

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        # Simulate GitHub Release 302 redirect to objects.githubusercontent.com
        if request.url.host == "github.example.test":
            return httpx.Response(
                302,
                headers={"location": "https://objects.example.test/assets/popintel_vercel.duckdb"},
            )
        assert request.url.host == "objects.example.test"
        return httpx.Response(
            200,
            headers={"content-length": str(len(payload_bytes))},
            content=payload_bytes,
        )

    target = tmp_path / "downloaded" / "popintel.duckdb"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Plant a stale failed download temp file to verify pre-download cleanup
    stale_tmp = target.parent / ".popintel.duckdb.99999.1.tmp"
    stale_tmp.write_bytes(b"stale-leftover-bytes")

    with httpx.Client(
        transport=httpx.MockTransport(_ok_handler),
        follow_redirects=True,
    ) as client:
        resolved = ensure_vercel_db(
            target_path=target,
            db_url="https://github.example.test/releases/download/v0.1.0/popintel.duckdb?token=SECRET_XYZ",
            http_client=client,
        )

    assert resolved == target
    assert target.is_file()
    assert target.read_bytes() == payload_bytes
    assert not stale_tmp.exists()
    assert list(target.parent.glob("*.tmp")) == []

    # Verify the downloaded DuckDB opens cleanly in read-only mode.
    with PopIntelStore(target, read_only=True) as ro_store:
        assert ro_store.get_schema_meta().get("ingest_mode") == "sample"

    # Error path: HTTP 403 must clean up temp files and NEVER leak the secret query token.
    def _forbidden_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden")

    failed_target = tmp_path / "failed" / "popintel.duckdb"
    with (
        httpx.Client(transport=httpx.MockTransport(_forbidden_handler)) as client,
        pytest.raises(NotReadyError) as exc_info,
    ):
        ensure_vercel_db(
            target_path=failed_target,
            db_url="https://downloads.example.test/private.duckdb?token=SUPER_SECRET_TOKEN_999",
            http_client=client,
        )

    assert "SUPER_SECRET_TOKEN_999" not in exc_info.value.message
    assert "SUPER_SECRET_TOKEN_999" not in json.dumps(exc_info.value.details)
    assert not failed_target.exists()
    assert not failed_target.parent.exists() or list(failed_target.parent.glob("*.tmp")) == []

    # Non-HTTP scheme is rejected cleanly.
    with pytest.raises(NotReadyError):
        ensure_vercel_db(
            target_path=tmp_path / "bad_scheme.duckdb",
            db_url="file:///etc/passwd",
        )


def test_vercel_bootstrap_forces_tmp_and_reports_safe_errno_on_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under VERCEL=1, non-/tmp paths coerce to temp dir and OSError reports errno safely."""
    monkeypatch.setenv("VERCEL", "1")
    coerced = _resolve_target_path(Path("data/processed/popintel.duckdb"))
    assert coerced.name == "popintel.duckdb"
    assert "data" not in coerced.parts

    # Simulate an OSError(errno=30, Read-only file system) during atomic swap
    def _ok_bytes(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"duckdb-test-bytes")

    def _raise_erofs(_src: object, _dst: object) -> None:
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr("popintel.vercel_bootstrap.os.replace", _raise_erofs)
    target = tmp_path / "erofs_test.duckdb"
    with (
        httpx.Client(transport=httpx.MockTransport(_ok_bytes)) as client,
        pytest.raises(NotReadyError) as exc_info,
    ):
        ensure_vercel_db(
            target_path=target,
            db_url="https://example.test/db.duckdb?token=TOP_SECRET_42",
            http_client=client,
        )

    assert "errno=30" in exc_info.value.message
    assert exc_info.value.details.get("errno") == 30
    assert "TOP_SECRET_42" not in exc_info.value.message
    assert "TOP_SECRET_42" not in json.dumps(exc_info.value.details)
    stderr_out = capsys.readouterr().err
    assert "errno=30" in stderr_out
    assert "TOP_SECRET_42" not in stderr_out
    assert list(tmp_path.glob("*.tmp")) == []


def test_vercel_bootstrap_enospc_falls_back_to_sample_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When POPINTEL_DB_URL streaming hits errno=28 (ENOSPC), fall back cleanly to sample DB."""
    monkeypatch.delenv("VERCEL", raising=False)

    def _raise_enospc(_request: httpx.Request) -> httpx.Response:
        raise OSError(errno.ENOSPC, "No space left on device")

    target = tmp_path / "enospc_fallback.duckdb"
    with httpx.Client(transport=httpx.MockTransport(_raise_enospc)) as client:
        resolved = ensure_vercel_db(
            target_path=target,
            db_url="https://example.test/huge.duckdb?token=HIDDEN_TOKEN_777",
            repo_root=REPO_ROOT,
            http_client=client,
        )

    assert resolved == target
    assert target.is_file() and target.stat().st_size > 0
    assert list(tmp_path.glob("*.tmp")) == []

    stderr_out = capsys.readouterr().err
    assert "ENOSPC" in stderr_out
    assert "HIDDEN_TOKEN_777" not in stderr_out

    with PopIntelStore(target, read_only=True) as store:
        n_sov = int(
            store.execute(
                "SELECT COUNT(*) FROM countries WHERE is_sovereign_entity = TRUE"
            ).fetchone()[0]  # type: ignore[index]
        )
        assert n_sov == 15
        assert store.get_schema_meta().get("ingest_mode") == "sample"


def test_ensure_vercel_db_zero_config_sample_fallback_and_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without POPINTEL_DB_URL, builds from sample Parquet + HashingEmbedder RAG thread-safely."""
    monkeypatch.delenv("POPINTEL_DB_URL", raising=False)
    target = tmp_path / "cold_sample.duckdb"

    results: list[Path] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def _worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            results.append(ensure_vercel_db(target_path=target, repo_root=REPO_ROOT))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=60.0)
    t2.join(timeout=60.0)

    assert not errors, f"Concurrent cold start failed: {errors}"
    assert results == [target, target]
    assert target.is_file() and target.stat().st_size > 0
    assert list(tmp_path.glob("*.tmp")) == []

    with PopIntelStore(target, read_only=True) as store:
        n_countries = int(
            store.execute(
                "SELECT COUNT(*) FROM countries WHERE is_sovereign_entity = TRUE"
            ).fetchone()[0]  # type: ignore[index]
        )
        n_chunks = int(store.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0])  # type: ignore[index]
        meta = store.get_schema_meta()

    assert n_countries == 15
    assert n_chunks > 0
    assert meta.get("ingest_mode") == "sample"
    assert meta.get(RAG_EMBEDDER_META_KEY) == "hashing_embedder_384"


def test_vercel_env_rag_falls_back_gracefully_without_fastembed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under VERCEL=1, resolve_embedder uses HashingEmbedder and FastEmbed-indexed DBs use BM25."""
    monkeypatch.setenv("VERCEL", "1")
    embedder = resolve_embedder("BAAI/bge-small-en-v1.5")
    assert isinstance(embedder, HashingEmbedder)

    doc_file = tmp_path / "methodology.md"
    doc_file.write_text(
        "# Demographic Momentum\n\n"
        "UN WPP 2024 historical estimates end in 2023. Demographic momentum measures "
        "population growth from age structure alone under replacement fertility.\n",
        encoding="utf-8",
    )

    with PopIntelStore(":memory:", read_only=False) as store:
        store.bootstrap_schema(ingest_mode="sample")
        index_documents(
            store,
            [
                DocumentSpec(
                    doc_id="test_meth",
                    path=doc_file,
                    title="Test Methodology",
                    publisher="PopIntel",
                )
            ],
            embedder=HashingEmbedder(),
        )
        # Simulate a full DB downloaded via POPINTEL_DB_URL that was indexed with FastEmbed locally.
        store.set_schema_meta(RAG_EMBEDDER_META_KEY, "BAAI/bge-small-en-v1.5")

        retriever = HybridMethodologyRetriever(store)
        hits = retriever.search("demographic momentum 2023 cutoff", top_k=3)

    assert len(hits) == 1
    assert hits[0].doc_id == "test_meth"
    assert hits[0].retrieval_mode == "bm25_only_embedder_mismatch"


def test_vercel_json_contract_and_exclusions() -> None:
    """Validate vercel.json schema, maxDuration=60, brace-expanded excludeFiles, native routing."""
    vercel_json_path = REPO_ROOT / "vercel.json"
    assert vercel_json_path.is_file(), "vercel.json must exist at repository root."

    cfg = json.loads(vercel_json_path.read_text(encoding="utf-8"))
    assert cfg["$schema"] == "https://openapi.vercel.sh/vercel.json"
    assert "rewrites" not in cfg, "Use Vercel native FastAPI preset routing without catch-all."

    fn_cfg = cfg["functions"]["api/index.py"]
    assert fn_cfg["maxDuration"] == 60
    exclude_glob = fn_cfg["excludeFiles"]
    assert isinstance(exclude_glob, str)
    assert exclude_glob.startswith("{") and exclude_glob.endswith("}")

    for required_pattern in (
        "tests/**",
        "notebooks/**",
        "data/raw/**",
        "data/processed/**",
        "artifacts/**",
        ".venv/**",
        "src/popintel/ui/**",
    ):
        assert required_pattern in exclude_glob, f"Missing excludeFiles pattern: {required_pattern}"


@pytest.mark.asyncio
async def test_api_index_entrypoint_imports_and_serves_web_and_health(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """api/index.py exports a FastAPI app cleanly and serves /, /chat, and /health via lifespan."""
    entry_path = REPO_ROOT / "api" / "index.py"
    assert entry_path.is_file()

    # Point bootstrapper to an isolated temp DB built from the committed sample parquet.
    isolated_db = tmp_path / "vercel_smoke.duckdb"
    monkeypatch.delenv("POPINTEL_DB_URL", raising=False)
    monkeypatch.setattr(
        "popintel.vercel_bootstrap.default_vercel_db_path",
        lambda: isolated_db,
    )

    spec = importlib.util.spec_from_file_location("popintel_vercel_api_index", entry_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert hasattr(module, "app")
    assert isinstance(module.app, FastAPI)

    async with module.app.router.lifespan_context(module.app):
        transport = httpx.ASGITransport(app=module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_root = await client.get("/")
            assert r_root.status_code == 200
            assert "PopIntel" in r_root.text

            r_chat = await client.get("/chat")
            assert r_chat.status_code == 200
            assert "PopIntel" in r_chat.text

    assert isolated_db.is_file()
