"""A serving process opens the DB read-only (TDD 3.1); writes must fail."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_read_only_connection_cannot_write(tmp_path: Path) -> None:
    db = tmp_path / "t.duckdb"
    rw = duckdb.connect(str(db))
    rw.execute((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    rw.execute("INSERT INTO schema_meta VALUES ('schema_version','1.3')")
    rw.close()
    ro = duckdb.connect(str(db), read_only=True)
    assert ro.execute("SELECT value FROM schema_meta").fetchone() == ("1.3",)
    with pytest.raises(duckdb.Error):
        ro.execute("INSERT INTO schema_meta VALUES ('x','y')")
