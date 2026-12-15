"""Real-data integration test for full UN WPP 2024 DuckDB ingestion (T1.4 / NFR-08)."""

from __future__ import annotations

from pathlib import Path

import pytest

from popintel.data.adapters.un_wpp import UnWppAdapter
from popintel.db.store import PopIntelStore

ROOT = Path(__file__).resolve().parents[2]
RAW_UN_DIR = ROOT / "data" / "raw" / "un_wpp_2024"


@pytest.mark.needs_data
@pytest.mark.slow
def test_full_un_wpp_2024_ingest_and_acceptance_checks(tmp_path: Path) -> None:
    if not (RAW_UN_DIR / "WPP2024_Demographic_Indicators_Medium.csv.gz").is_file():
        pytest.skip(f"UN WPP 2024 raw files not present in {RAW_UN_DIR}")

    adapter = UnWppAdapter()
    db_path = tmp_path / "un_wpp_full.duckdb"
    manifests_dir = tmp_path / "manifests"

    with PopIntelStore(db_path) as store:
        manifest = adapter.ingest_to_store(
            store,
            RAW_UN_DIR,
            manifests_dir=manifests_dir,
        )

        # Print measured performance and scientific verification diagnostics (NFR-08 / T1.4).
        print("\n=== T1.4 FULL UN WPP 2024 INGEST REPORT ===")
        print(f"Wall time (s):     {manifest.metrics.wall_seconds}")
        print(f"Peak RAM (MiB):    {manifest.metrics.peak_ram_mb}")
        print(f"Row counts:        {manifest.metrics.row_counts}")
        print(f"Life-table diag:   {manifest.metrics.diagnostics['life_table_identities']}")
        print(f"Reconciliation:    {manifest.metrics.diagnostics['pyramid_reconciliation']}")
        print(f"Togo overlay:      {manifest.metrics.diagnostics['togo_overlay']}")

        assert manifest.metrics.row_counts["countries"] == 237
        assert manifest.metrics.row_counts["indicators"] == 17
        assert manifest.metrics.row_counts["country_demographics"] == 237 * 151 * 17
        assert manifest.metrics.row_counts["country_age_sex_cohorts"] == 237 * 151 * 101 * 2
        assert 0.0 < manifest.metrics.peak_ram_mb < 4096.0

        # Namibia ISO2='NA' preserved; USA/Northern America fallback resolved.
        nam_iso2 = store.execute("SELECT iso2 FROM countries WHERE iso3 = 'NAM'").fetchone()
        assert nam_iso2 == ("NA",)
        usa_reg = store.execute(
            "SELECT region, subregion FROM countries WHERE iso3 = 'USA'"
        ).fetchone()
        assert usa_reg == ("Northern America", "Northern America")

        # Pakistan 2023 single-age pyramid sums to population_jan1 indicator total.
        rec = manifest.metrics.diagnostics["pyramid_reconciliation"]
        assert rec["pak_2023_indicator_pop"] > 200_000_000.0
        assert rec["pak_2023_abs_diff"] == pytest.approx(0.0, abs=1.0)

        # Life-table identity checks recorded for both sexes within UN published rounding bounds.
        lt_diag = manifest.metrics.diagnostics["life_table_identities"]
        assert set(lt_diag.keys()) == {"F", "M"}
        for sex in ("F", "M"):
            assert lt_diag[sex]["max_rel_tx_over_radix"] <= 1e-6
            assert lt_diag[sex]["max_abs_ex0_err"] <= 5.5e-5

        # ML panel guard still blocks 2024+ projected rows on real full UN data.
        ml_df = store.fetch_ml_panel(iso3_codes=["PAK"], indicators=["population_jan1"])
        assert int(ml_df["year"].max()) == 2023
        assert set(ml_df["observation_type"]) == {"estimated"}
