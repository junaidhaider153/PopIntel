"""Vercel native Python FastAPI entrypoint for PopIntel (/ , /chat , /v1/* , /mcp)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"

os.environ.setdefault("POPINTEL_REPO_ROOT", str(_REPO_ROOT))
if os.environ.get("VERCEL") and os.name == "posix":
    # Ensure DuckDB and any runtime caches resolve writable /tmp instead of read-only /var/task.
    os.environ.setdefault("HOME", "/tmp")
    os.environ.setdefault("TMPDIR", "/tmp")

if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from popintel.api.app import create_app  # noqa: E402
from popintel.vercel_bootstrap import ensure_vercel_db  # noqa: E402


def _bootstrap_vercel_db() -> Path:
    return ensure_vercel_db(repo_root=_REPO_ROOT)


app = create_app(
    db_bootstrap_fn=_bootstrap_vercel_db,
    reports_dir=_REPO_ROOT / "reports",
)
