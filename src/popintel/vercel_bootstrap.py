"""Thread-safe cold-start DuckDB bootstrapper for Vercel serverless deployments.

Because Vercel's Python serverless filesystem is read-only outside ``/tmp``, this module
materializes a read-only-ready DuckDB database at ``/tmp/popintel.duckdb`` (or
``<tempdir>/popintel.duckdb`` on non-POSIX hosts) via three deterministic paths:

1. **Warm reuse:** if the target file already exists and is non-empty, return immediately.
2. **Remote DB download (``POPINTEL_DB_URL``):** stream-download via ``httpx`` to a unique
   temporary file and atomically swap via ``os.replace()`` without ever logging secret URLs.
3. **Zero-config sample fallback:** build from the committed SHA-256-verified
   ``data/sample/popintel_sample_v1.parquet`` bundle and index the curated methodology docs
   with ``HashingEmbedder`` (zero ONNX / network downloads) before atomic swap.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from pathlib import Path

import httpx

from popintel.config import load_sources_config, resolve_repo_root
from popintel.data.adapters.sample_builder import load_sample_bundle
from popintel.db.store import PopIntelStore
from popintel.exceptions import NotReadyError
from popintel.rag.embedder import HashingEmbedder
from popintel.rag.indexer import index_builtin_methodology_docs

_BOOTSTRAP_LOCK = threading.Lock()
_DOWNLOAD_CHUNK_BYTES = 262_144  # 256 KiB streaming chunks


def default_vercel_db_path() -> Path:
    """Return the writable serverless DuckDB path (/tmp/popintel.duckdb on POSIX)."""
    if os.name == "posix":
        return Path("/tmp/popintel.duckdb")
    return Path(tempfile.gettempdir()) / "popintel.duckdb"


def _unique_tmp_path(target_path: Path) -> Path:
    """Return a unique sibling temp path for atomic os.replace() swaps."""
    return target_path.parent / (f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _cleanup_temp_duckdb(tmp_path: Path) -> None:
    """Remove temporary DuckDB and any companion WAL file quietly on failure."""
    with contextlib.suppress(OSError):
        tmp_path.unlink(missing_ok=True)
    wal_path = Path(f"{tmp_path}.wal")
    with contextlib.suppress(OSError):
        wal_path.unlink(missing_ok=True)


def _download_db_atomically(
    db_url: str,
    target_path: Path,
    *,
    timeout_seconds: float = 60.0,
    http_client: httpx.Client | None = None,
) -> Path:
    """Stream-download a remote DuckDB file to a temp path and atomically swap into place.

    Never includes the raw URL (which may contain signed query tokens) in error messages.
    """
    if not db_url.startswith(("https://", "http://")):
        raise NotReadyError(
            "POPINTEL_DB_URL must use an http:// or https:// scheme.",
            details={"reason": "invalid_db_url_scheme"},
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(target_path)
    _cleanup_temp_duckdb(tmp_path)

    owns_client = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(follow_redirects=True, timeout=timeout_seconds)
    )
    try:
        bytes_written = 0
        with client.stream("GET", db_url) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                    if chunk:
                        fh.write(chunk)
                        bytes_written += len(chunk)

        if bytes_written <= 0:
            raise NotReadyError(
                "Downloaded POPINTEL_DB_URL payload was empty.",
                details={"reason": "empty_download"},
            )

        os.replace(tmp_path, target_path)
        return target_path
    except NotReadyError:
        _cleanup_temp_duckdb(tmp_path)
        raise
    except httpx.HTTPStatusError as exc:
        _cleanup_temp_duckdb(tmp_path)
        raise NotReadyError(
            f"Failed to download PopIntel database (HTTP {exc.response.status_code}).",
            details={"reason": "download_http_error", "status_code": exc.response.status_code},
        ) from exc
    except Exception as exc:
        _cleanup_temp_duckdb(tmp_path)
        raise NotReadyError(
            f"Failed to download PopIntel database ({type(exc).__name__}).",
            details={"reason": "download_failed", "error_type": type(exc).__name__},
        ) from exc
    finally:
        if owns_client:
            client.close()


def _build_sample_db_atomically(
    target_path: Path,
    *,
    repo_root: Path,
) -> Path:
    """Build DuckDB from committed sample Parquet + HashingEmbedder methodology RAG."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(target_path)
    _cleanup_temp_duckdb(tmp_path)

    src_cfg = load_sources_config()
    bundle_cfg = src_cfg.sample_bundle
    parquet_path = repo_root / bundle_cfg.path
    manifest_path = repo_root / bundle_cfg.manifest_path

    try:
        with PopIntelStore(tmp_path, read_only=False) as store:
            load_sample_bundle(
                store,
                parquet_path=parquet_path,
                manifest_path=manifest_path,
                validate_contracts=False,
                sources_cfg=src_cfg,
            )
            with contextlib.suppress(FileNotFoundError):
                index_builtin_methodology_docs(
                    store,
                    embedder=HashingEmbedder(),
                    repo_root=repo_root,
                    clear_existing=True,
                )

        if not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
            raise NotReadyError(
                "Sample DuckDB bootstrap did not produce a valid database file.",
                details={"reason": "empty_sample_build"},
            )
        os.replace(tmp_path, target_path)
        return target_path
    except NotReadyError:
        _cleanup_temp_duckdb(tmp_path)
        raise
    except Exception as exc:
        _cleanup_temp_duckdb(tmp_path)
        raise NotReadyError(
            f"Failed to build sample PopIntel database ({type(exc).__name__}).",
            details={"reason": "sample_build_failed", "error_type": type(exc).__name__},
        ) from exc


def ensure_vercel_db(
    target_path: Path | None = None,
    *,
    db_url: str | None = None,
    repo_root: Path | None = None,
    http_client: httpx.Client | None = None,
) -> Path:
    """Ensure a ready DuckDB database exists at ``target_path`` (thread-safe cold start).

    1. Reuses an existing non-empty file immediately (warm serverless invocations).
    2. Downloads from ``POPINTEL_DB_URL`` atomically if provided.
    3. Otherwise builds from ``data/sample/popintel_sample_v1.parquet`` + hashing RAG docs.
    """
    dest = Path(target_path) if target_path is not None else default_vercel_db_path()
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    with _BOOTSTRAP_LOCK:
        # Double-check after acquiring lock so concurrent cold starts never duplicate work.
        if dest.is_file() and dest.stat().st_size > 0:
            return dest

        eff_url = (
            db_url.strip() if db_url is not None else os.environ.get("POPINTEL_DB_URL", "").strip()
        )
        if eff_url:
            return _download_db_atomically(eff_url, dest, http_client=http_client)

        root = repo_root if repo_root is not None else resolve_repo_root()
        return _build_sample_db_atomically(dest, repo_root=root)
