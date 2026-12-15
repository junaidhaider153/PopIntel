"""Verify repository scaffold, config integrity, and cross-document consistency."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_consistency_script_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_consistency.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Consistency check failed:\n{proc.stdout}\n{proc.stderr}"


def test_package_importable() -> None:
    import popintel

    assert popintel.__version__ == "0.1.0"
