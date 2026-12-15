"""Adapter protocol, streaming SHA-256 hashing, peak RAM measurement, and manifest writer."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from popintel.db.store import PopIntelStore

HASH_CHUNK_BYTES = 1 << 20  # 1 MiB streaming buffer


class RawFileChecksum(BaseModel):
    """SHA-256 and byte-size record for a single raw input file (DATA-05)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class IngestMetrics(BaseModel):
    """Measured runtime, peak RAM, table row counts, and scientific diagnostics (NFR-08)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wall_seconds: float = Field(ge=0.0)
    peak_ram_mb: float = Field(ge=0.0)
    row_counts: dict[str, int]
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class IngestManifest(BaseModel):
    """Immutable provenance manifest written to data/manifests/{source_id}_{ts}.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    publisher: str
    release_version: str
    license: str
    dataset_version: str
    schema_version: str
    ingested_at_utc: str
    files: tuple[RawFileChecksum, ...]
    metrics: IngestMetrics
    notes: str | None = None


@runtime_checkable
class DataSourceAdapter(Protocol):
    """Extensible adapter contract for external demographic and socioeconomic sources."""

    source_id: str

    def fetch_raw(self, raw_dir: Path) -> list[Path]: ...

    def ingest_to_store(
        self,
        store: PopIntelStore,
        raw_dir: Path,
        *,
        manifests_dir: Path | None = None,
    ) -> IngestManifest: ...


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using fixed-size streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def hash_raw_files(paths: list[Path], *, base_dir: Path) -> tuple[RawFileChecksum, ...]:
    """Compute SHA-256 checksums for all raw input files in deterministic sorted order."""
    records: list[RawFileChecksum] = []
    for path in sorted(paths, key=lambda p: str(p)):
        try:
            rel = path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            rel = path.name
        records.append(
            RawFileChecksum(
                filename=path.name,
                relative_path=rel,
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
            )
        )
    return tuple(records)


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across Windows and POSIX platforms."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def write_manifest(manifest: IngestManifest, manifests_dir: Path) -> Path:
    """Persist an ingestion manifest JSON atomically into data/manifests/."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = manifests_dir / f"{manifest.source_id}_{ts_slug}.json"
    tmp_target = target.with_suffix(".json.tmp")
    tmp_target.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_target, target)
    return target
