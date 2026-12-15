"""Executable proof of the database-level data guards (G1) before any application code exists."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    c.execute("INSERT INTO data_sources VALUES ('s','p','d','v',now(),'u','l',NULL,NULL)")
    c.execute("INSERT INTO countries(iso3,country_name,region) VALUES ('PAK','Pakistan','Asia')")
    c.execute(
        "INSERT INTO countries(iso3,country_name,region,is_sovereign_entity) "
        "VALUES ('PRI','Puerto Rico','Americas',FALSE)"
    )
    c.execute(
        "INSERT INTO indicators(indicator_id,source_id,source_code,indicator_name,domain,unit) "
        "VALUES ('tfr','s','TFR','TFR','fertility','births_per_woman')"
    )
    return c


def _add(c: duckdb.DuckDBPyConnection, iso3: str, year: int, obs: str) -> None:
    c.execute(
        "INSERT INTO country_demographics VALUES (?, ?, 'tfr', 3.0, ?, 'medium', 's', now())",
        [iso3, year, obs],
    )


def test_ml_view_excludes_projected_and_post_2023(con: duckdb.DuckDBPyConnection) -> None:
    for year, obs in [(2022, "estimated"), (2023, "estimated"), (2024, "projected")]:
        _add(con, "PAK", year, obs)
    years = [
        r[0] for r in con.execute("SELECT year FROM v_ml_observed_panel ORDER BY year").fetchall()
    ]
    assert years == [2022, 2023]


def test_ml_view_excludes_non_sovereign(con: duckdb.DuckDBPyConnection) -> None:
    _add(con, "PRI", 2020, "estimated")
    assert con.execute("SELECT count(*) FROM v_ml_observed_panel").fetchone() == (0,)


def test_observation_type_enum_guard(con: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(duckdb.ConstraintException):
        _add(con, "PAK", 2020, "bogus")


def test_model_registry_rejects_cutoff_after_2023(con: duckdb.DuckDBPyConnection) -> None:
    sql = (
        "INSERT INTO model_registry VALUES "
        "('m','f','regression','t',5,'{}','{}','{}','d',?,'x','p',now(),FALSE)"
    )
    con.execute(sql, [2023])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(sql.replace("'m'", "'m2'"), [2024])


def test_duplicate_composite_key_rejected(con: duckdb.DuckDBPyConnection) -> None:
    _add(con, "PAK", 2020, "estimated")
    with pytest.raises(duckdb.ConstraintException):
        _add(con, "PAK", 2020, "estimated")
