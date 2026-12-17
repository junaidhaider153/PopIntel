"""Thread-safe cold-start DuckDB bootstrapper for Vercel serverless deployments.

Because Vercel's Python serverless filesystem is read-only outside ``/tmp``, this module
materializes a read-only-ready DuckDB database strictly inside ``/tmp`` (default
``/tmp/popintel.duckdb`` on POSIX/Vercel, or ``<tempdir>/popintel.duckdb`` on Windows)
via three deterministic paths:

1. **Warm reuse:** if the target file already exists and is non-empty, return immediately.
2. **Remote DB download (``POPINTEL_DB_URL``):** cleans up stale ``*popintel*.tmp`` files
   in the target directory first, stream-downloads via ``httpx`` (``follow_redirects=True``)
   directly to a same-directory temporary file without buffering in RAM, and atomically
   swaps via ``os.replace()`` without ever logging secret URLs or tokens.
3. **Zero-config sample fallback:** builds from the committed SHA-256-verified
   ``data/sample/popintel_sample_v1.parquet`` bundle and indexes the curated methodology
   docs with ``HashingEmbedder`` (zero ONNX / network downloads) before atomic swap.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import sys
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
_VERCEL_TMP_ROOT = Path("/tmp")


def is_vercel_runtime() -> bool:
    """Return True when running inside a Vercel serverless environment."""
    return bool(os.environ.get("VERCEL", "").strip())


def default_vercel_db_path() -> Path:
    """Return the writable serverless DuckDB path (/tmp/popintel.duckdb on Vercel/POSIX)."""
    if is_vercel_runtime() or os.name == "posix":
        return _VERCEL_TMP_ROOT / "popintel.duckdb"
    return Path(tempfile.gettempdir()) / "popintel.duckdb"


def _resolve_target_path(target_path: Path | None) -> Path:
    """Resolve target DB path, strictly enforcing /tmp when running on Vercel."""
    if target_path is None:
        return default_vercel_db_path()

    candidate = Path(target_path)
    if is_vercel_runtime():
        # Never allow writes into read-only /var/task (e.g., data/processed/...).
        # On POSIX Vercel, coerce any path outside /tmp into /tmp/<filename>.
        tmp_root = _VERCEL_TMP_ROOT if os.name == "posix" else Path(tempfile.gettempdir())
        try:
            resolved_root = tmp_root.resolve()
            resolved_cand = candidate.resolve()
            is_inside_tmp = resolved_cand == resolved_root or resolved_root in resolved_cand.parents
        except OSError:
            is_inside_tmp = False
        if not is_inside_tmp:
            safe_name = candidate.name or "popintel.duckdb"
            return tmp_root / safe_name
    return candidate


def _unique_tmp_path(target_path: Path) -> Path:
    """Return a unique same-directory temp path so os.replace() never hits EXDEV."""
    return target_path.parent / (f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _cleanup_temp_duckdb(tmp_path: Path) -> None:
    """Remove temporary DuckDB and any companion WAL file quietly on failure."""
    with contextlib.suppress(OSError):
        tmp_path.unlink(missing_ok=True)
    wal_path = Path(f"{tmp_path}.wal")
    with contextlib.suppress(OSError):
        wal_path.unlink(missing_ok=True)


def _sweep_stale_tmp_files(directory: Path) -> int:
    """Remove leftover *popintel*.tmp(.wal) files in ``directory`` so /tmp never fills up."""
    removed = 0
    if not directory.is_dir():
        return 0
    for pattern in ("*popintel*.tmp", "*popintel*.tmp.wal"):
        for stale in directory.glob(pattern):
            if stale.is_file():
                try:
                    stale.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
    return removed


def _safe_free_space_mb(directory: Path) -> float | None:
    try:
        return round(shutil.disk_usage(directory).free / (1024 * 1024), 2)
    except OSError:
        return None


def _log_bootstrap_stderr(message: str) -> None:
    """Write a safe diagnostic line to stderr (never includes URLs or secrets)."""
    print(f"[popintel.vercel_bootstrap] {message}", file=sys.stderr, flush=True)


def _format_os_error(prefix: str, exc: OSError) -> tuple[str, dict[str, object]]:
    """Format an OSError with its safe numeric errno without leaking URLs or tokens."""
    err_name = type(exc).__name__
    err_no = exc.errno
    if err_no is not None:
        msg = f"{prefix} ({err_name} errno={err_no})."
    else:
        msg = f"{prefix} ({err_name})."
    details: dict[str, object] = {
        "error_type": err_name,
        "errno": err_no,
    }
    return msg, details


def _download_db_atomically(
    db_url: str,
    target_path: Path,
    *,
    timeout_seconds: float = 60.0,
    http_client: httpx.Client | None = None,
) -> Path:
    """Stream-download a remote DuckDB file to a same-dir temp path and atomically swap.

    Uses ``follow_redirects=True`` (required for GitHub Release 302 redirects) and streams
    256 KiB chunks directly to disk without buffering the file in RAM. Never includes the
    raw URL (which may contain signed query tokens) in error messages or stderr logs.
    """
    if not db_url.startswith(("https://", "http://")):
        raise NotReadyError(
            "POPINTEL_DB_URL must use an http:// or https:// scheme.",
            details={"reason": "invalid_db_url_scheme"},
        )

    tmp_path = _unique_tmp_path(target_path)
    stage = "prepare_dir"
    bytes_written = 0
    content_length: str | None = None

    owns_client = http_client is None
    client: httpx.Client | None = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        swept = _sweep_stale_tmp_files(target_path.parent)
        if swept > 0:
            _log_bootstrap_stderr(
                f"Removed {swept} stale temporary file(s) from {target_path.parent.as_posix()}."
            )
        _cleanup_temp_duckdb(tmp_path)

        stage = "stream_download"
        client = (
            http_client
            if http_client is not None
            else httpx.Client(follow_redirects=True, timeout=timeout_seconds)
        )
        with client.stream("GET", db_url) as response:
            response.raise_for_status()
            content_length = response.headers.get("content-length")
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

        stage = "atomic_replace"
        os.replace(tmp_path, target_path)
        return target_path
    except NotReadyError:
        _cleanup_temp_duckdb(tmp_path)
        raise
    except httpx.HTTPStatusError as exc:
        _cleanup_temp_duckdb(tmp_path)
        _log_bootstrap_stderr(
            f"download_http_error stage={stage} status={exc.response.status_code} "
            f"target={target_path.as_posix()}"
        )
        raise NotReadyError(
            f"Failed to download PopIntel database (HTTP {exc.response.status_code}).",
            details={"reason": "download_http_error", "status_code": exc.response.status_code},
        ) from exc
    except OSError as exc:
        _cleanup_temp_duckdb(tmp_path)
        free_mb = _safe_free_space_mb(target_path.parent)
        msg, err_details = _format_os_error("Failed to download PopIntel database", exc)
        err_details.update(
            {
                "reason": "download_os_error",
                "stage": stage,
                "bytes_written": bytes_written,
            }
        )
        _log_bootstrap_stderr(
            f"download_os_error stage={stage} errno={exc.errno} "
            f"bytes_written={bytes_written} content_length={content_length} "
            f"free_mb={free_mb} target={target_path.as_posix()}"
        )
        raise NotReadyError(msg, details=err_details) from exc
    except Exception as exc:
        _cleanup_temp_duckdb(tmp_path)
        _log_bootstrap_stderr(
            f"download_failed stage={stage} error_type={type(exc).__name__} "
            f"bytes_written={bytes_written} target={target_path.as_posix()}"
        )
        raise NotReadyError(
            f"Failed to download PopIntel database ({type(exc).__name__}).",
            details={
                "reason": "download_failed",
                "stage": stage,
                "error_type": type(exc).__name__,
            },
        ) from exc
    finally:
        if owns_client and client is not None:
            client.close()


def _build_sample_db_atomically(
    target_path: Path,
    *,
    repo_root: Path,
) -> Path:
    """Build DuckDB from committed sample Parquet + HashingEmbedder methodology RAG."""
    tmp_path = _unique_tmp_path(target_path)
    stage = "prepare_dir"

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        _sweep_stale_tmp_files(target_path.parent)
        _cleanup_temp_duckdb(tmp_path)

        src_cfg = load_sources_config()
        bundle_cfg = src_cfg.sample_bundle
        parquet_path = repo_root / bundle_cfg.path
        manifest_path = repo_root / bundle_cfg.manifest_path

        stage = "build_sample"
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
        stage = "atomic_replace"
        os.replace(tmp_path, target_path)
        return target_path
    except NotReadyError:
        _cleanup_temp_duckdb(tmp_path)
        raise
    except OSError as exc:
        _cleanup_temp_duckdb(tmp_path)
        free_mb = _safe_free_space_mb(target_path.parent)
        msg, err_details = _format_os_error("Failed to build sample PopIntel database", exc)
        err_details.update({"reason": "sample_build_os_error", "stage": stage})
        _log_bootstrap_stderr(
            f"sample_build_os_error stage={stage} errno={exc.errno} "
            f"free_mb={free_mb} target={target_path.as_posix()}"
        )
        raise NotReadyError(msg, details=err_details) from exc
    except Exception as exc:
        _cleanup_temp_duckdb(tmp_path)
        _log_bootstrap_stderr(
            f"sample_build_failed stage={stage} error_type={type(exc).__name__} "
            f"target={target_path.as_posix()}"
        )
        raise NotReadyError(
            f"Failed to build sample PopIntel database ({type(exc).__name__}).",
            details={
                "reason": "sample_build_failed",
                "stage": stage,
                "error_type": type(exc).__name__,
            },
        ) from exc


def ensure_vercel_db(
    target_path: Path | None = None,
    *,
    db_url: str | None = None,
    repo_root: Path | None = None,
    http_client: httpx.Client | None = None,
) -> Path:
    """Ensure a ready DuckDB database exists at ``target_path`` (thread-safe cold start).

    1. Enforces ``/tmp`` when ``VERCEL`` is set so writes never target read-only ``/var/task``.
    2. Reuses an existing non-empty file immediately (warm serverless invocations).
    3. Downloads from ``POPINTEL_DB_URL`` atomically if provided (sweeping stale ``.tmp`` first).
    4. Otherwise builds from ``data/sample/popintel_sample_v1.parquet`` + hashing RAG docs.
    """
    dest = _resolve_target_path(target_path)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    with _BOOTSTRAP_LOCK:
        # Double-check after acquiring lock so concurrent cold starts never duplicate work.
        if dest.is_file() and dest.stat().st_size > 0:
            return dest

        eff_url = (
            db_url.strip() if db_url is not None else os.environ.get("POPINTEL_DB_URL", "").strip()
        )
        root = repo_root if repo_root is not None else resolve_repo_root()
        if eff_url:
            try:
                return _download_db_atomically(eff_url, dest, http_client=http_client)
            except NotReadyError as exc:
                if exc.details.get("errno") == errno.ENOSPC:
                    _sweep_stale_tmp_files(dest.parent)
                    _log_bootstrap_stderr(
                        "Remote DB download hit ENOSPC (errno=28) in "
                        f"{dest.parent.as_posix()}; falling back to bundled 15-country "
                        "sample Parquet database."
                    )
                    return _build_sample_db_atomically(dest, repo_root=root)
                raise

        return _build_sample_db_atomically(dest, repo_root=root)
