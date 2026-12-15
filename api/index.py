"""Vercel native Python FastAPI entrypoint for PopIntel (/ , /chat , /v1/* , /mcp)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"

os.environ.setdefault("POPINTEL_REPO_ROOT", str(_REPO_ROOT))
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from popintel.api.app import create_app  # noqa: E402
from popintel.vercel_bootstrap import ensure_vercel_db  # noqa: E402

app = create_app(
    db_bootstrap_fn=ensure_vercel_db,
    reports_dir=_REPO_ROOT / "reports",
)
