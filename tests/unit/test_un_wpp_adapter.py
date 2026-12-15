"""Offline unit tests for the DuckDB-native UN WPP 2024 adapter (T1.4)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest
from tests.fixtures.life_table import gompertz_makeham_table

from popintel.config import load_modeling_config, load_sources_config
from popintel.data.adapters.un_wpp import (
    UnWppAdapter,
    build_explicit_duckdb_names,
    build_migration_age_sex_weights,
)
from popintel.db.store import PopIntelStore

_DEMO_HEADERS = [
    "SortOrder",
    "LocID",
    "Notes",
    "ISO3_code",
    "ISO2_code",
    "SDMX_code",
    "LocTypeID",
    "LocTypeName",
    "ParentID",
    "Location",
    "VarID",
    "Variant",
    "Time",
    "TPopulation1Jan",
    "TPopulation1July",
    "MedianAgePop",
    "PopGrowthRate",
    "Births",
    "CBR",
    "TFR",
    "NRR",
    "SRB",
    "Deaths",
    "CDR",
    "LEx",
    "LExMale",
    "LExFemale",
    "IMR",
    "NetMigrations",
    "CNMR",
]

_POP_HEADERS = [
    "SortOrder",
    "LocID",
    "Notes",
    "ISO3_code",
    "ISO2_code",
    "SDMX_code",
    "LocTypeID",
    "LocTypeName",
    "ParentID",
    "Location",
    "VarID",
    "Variant",
    "Time",
    "MidPeriod",
    "AgeGrp",
    "AgeGrpStart",
    "AgeGrpSpan",
    "PopMale",
    "PopFemale",
    "PopTotal",
]

_ASFR_HEADERS = [
    "SortOrder",
    "LocID",
    "Notes",
    "ISO3_code",
    "ISO2_code",
    "SDMX_code",
    "LocTypeID",
    "LocTypeName",
    "ParentID",
    "Location",
    "VarID",
    "Variant",
    "Time",
    "MidPeriod",
    "AgeGrp",
    "AgeGrpStart",
    "AgeGrpSpan",
    "ASFR",
    "PASFR",
    "Births",
]

_LT_HEADERS = [
    "SortOrder",
    "LocID",
    "Notes",
    "ISO3_code",
    "ISO2_code",
    "SDMX_code",
    "LocTypeID",
    "LocTypeName",
    "ParentID",
    "Location",
    "VarID",
    "Variant",
    "Time",
    "MidPeriod",
    "SexID",
    "Sex",
    "AgeGrp",
    "AgeGrpStart",
    "AgeGrpSpan",
    "mx",
    "qx",
    "px",
    "lx",
    "dx",
    "Lx",
    "Sx",
    "Tx",
    "ex",
    "ax",
]


def _write_csv(path: Path, headers: list[str], rows: list[list[object]], *, gz: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)
    else:
        with path.open("wt", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)


def _build_synthetic_un_bundle(raw_dir: Path, *, corrupt_life_table: bool = False) -> None:
    src = load_sources_config().un_wpp_2024.files
    lt = gompertz_makeham_table()
    radix = 100_000.0

    # Hierarchy + 3 countries (PAK, NAM with ISO2='NA', TGO) + 1 aggregate ('World')
    # plus Time=2101 (must be dropped) and Variant='High' (must be filtered out).
    demo_rows: list[list[object]] = [
        [
            "1",
            "900",
            "",
            "",
            "",
            "900",
            "1",
            "World",
            "0",
            "World",
            "2",
            "Medium",
            "2023",
            "8000000",
            "8050000",
            "30.5",
            "0.9",
            "134000",
            "16.7",
            "2.3",
            "1.08",
            "105.0",
            "61000",
            "7.6",
            "73.0",
            "70.5",
            "75.6",
            "27.0",
            "0.0",
            "0.0",
        ],
        [
            "2",
            "935",
            "",
            "",
            "",
            "935",
            "2",
            "Geographic region",
            "900",
            "Asia",
            "2",
            "Medium",
            "2023",
            "4700000",
            "4710000",
            "32.0",
            "0.6",
            "67000",
            "14.0",
            "1.9",
            "0.9",
            "106.0",
            "34000",
            "7.2",
            "74.0",
            "71.5",
            "76.6",
            "20.0",
            "-1000",
            "-0.2",
        ],
        [
            "3",
            "5501",
            "",
            "",
            "",
            "5501",
            "3",
            "Subregion",
            "935",
            "Southern Asia",
            "2",
            "Medium",
            "2023",
            "2000000",
            "2010000",
            "28.0",
            "1.0",
            "35000",
            "17.0",
            "2.2",
            "1.0",
            "106.0",
            "14000",
            "7.0",
            "71.0",
            "69.0",
            "73.0",
            "30.0",
            "-500",
            "-0.2",
        ],
        [
            "4",
            "903",
            "",
            "",
            "",
            "903",
            "2",
            "Geographic region",
            "900",
            "Africa",
            "2",
            "Medium",
            "2023",
            "1400000",
            "1420000",
            "19.0",
            "2.3",
            "45000",
            "32.0",
            "4.2",
            "1.9",
            "103.0",
            "11000",
            "7.8",
            "63.0",
            "61.0",
            "65.0",
            "45.0",
            "-300",
            "-0.2",
        ],
        [
            "5",
            "913",
            "",
            "",
            "",
            "913",
            "3",
            "Subregion",
            "903",
            "Southern Africa",
            "2",
            "Medium",
            "2023",
            "70000",
            "71000",
            "27.0",
            "1.1",
            "1400",
            "20.0",
            "2.4",
            "1.1",
            "103.0",
            "600",
            "8.5",
            "65.0",
            "62.0",
            "68.0",
            "28.0",
            "10",
            "0.1",
        ],
        [
            "6",
            "914",
            "",
            "",
            "",
            "914",
            "3",
            "Subregion",
            "903",
            "Western Africa",
            "2",
            "Medium",
            "2023",
            "440000",
            "445000",
            "18.5",
            "2.4",
            "15000",
            "34.0",
            "4.5",
            "2.0",
            "103.0",
            "3600",
            "8.1",
            "61.0",
            "59.5",
            "62.5",
            "52.0",
            "-100",
            "-0.2",
        ],
    ]

    countries_meta = [
        ("586", "PAK", "PK", "5501", "Pakistan", 202.0, -100.0),
        ("516", "NAM", "NA", "913", "Namibia", 202.0, 5.0),
        ("768", "TGO", "TG", "914", "Togo", 101.0, -10.0),  # base TGO overwritten by update
    ]

    for loc_id, iso3, iso2, parent_id, name, pop_k, nm_k in countries_meta:
        for yr in (2023, 2024, 2101):
            demo_rows.append(
                [
                    "10",
                    loc_id,
                    "",
                    iso3,
                    iso2,
                    loc_id,
                    "4",
                    "Country/Area",
                    parent_id,
                    name,
                    "2",
                    "Medium",
                    str(yr),
                    f"{pop_k:.3f}",
                    f"{pop_k + 1.0:.3f}",
                    "21.5",
                    "1.9",
                    "5.0",
                    "25.0",
                    "3.4",
                    "1.5",
                    "105.0",
                    "1.5",
                    "7.0",
                    "67.0",
                    "65.0",
                    "69.0",
                    "50.0",
                    f"{nm_k:.3f}",
                    "-0.5",
                ]
            )
    _write_csv(raw_dir / src["demographic_indicators"].filename, _DEMO_HEADERS, demo_rows, gz=True)

    # Togo demographic update (changes TPopulation1Jan from 101.0k to 202.0k)
    tgo_demo_rows: list[list[object]] = []
    for yr in (2023, 2024):
        tgo_demo_rows.append(
            [
                "10",
                "768",
                "",
                "TGO",
                "TG",
                "768",
                "4",
                "Country/Area",
                "914",
                "Togo",
                "2",
                "Medium",
                str(yr),
                "202.000",
                "203.000",
                "19.8",
                "2.3",
                "6.0",
                "30.0",
                "4.1",
                "1.8",
                "103.0",
                "1.6",
                "7.9",
                "62.5",
                "61.0",
                "64.0",
                "44.0",
                "-2.000",
                "-0.1",
            ]
        )
    upd_demo_name = src["demographic_indicators"].update_filename
    assert upd_demo_name is not None
    _write_csv(raw_dir / "update" / upd_demo_name, _DEMO_HEADERS, tgo_demo_rows, gz=False)

    # Single-age pop: 101 ages x 1.0k M + 1.0k F = 202.0k total (base TGO = 0.5k each)
    pop_hist_rows: list[list[object]] = []
    pop_proj_rows: list[list[object]] = []
    pop_tgo_upd_rows: list[list[object]] = []
    for loc_id, iso3, iso2, parent_id, name, pop_k, _ in countries_meta:
        per_age_sex = pop_k / 202.0  # 1.0k for PAK/NAM, 0.5k for base TGO
        for age in range(101):
            age_label = "100+" if age == 100 else str(age)
            pop_hist_rows.append(
                [
                    "10",
                    loc_id,
                    "",
                    iso3,
                    iso2,
                    loc_id,
                    "4",
                    "Country/Area",
                    parent_id,
                    name,
                    "2",
                    "Medium",
                    "2023",
                    "2023",
                    age_label,
                    str(age),
                    "1",
                    f"{per_age_sex:.3f}",
                    f"{per_age_sex:.3f}",
                    f"{2 * per_age_sex:.3f}",
                ]
            )
            for yr in (2024, 2101):
                pop_proj_rows.append(
                    [
                        "10",
                        loc_id,
                        "",
                        iso3,
                        iso2,
                        loc_id,
                        "4",
                        "Country/Area",
                        parent_id,
                        name,
                        "2",
                        "Medium",
                        str(yr),
                        str(yr),
                        age_label,
                        str(age),
                        "1",
                        f"{per_age_sex:.3f}",
                        f"{per_age_sex:.3f}",
                        f"{2 * per_age_sex:.3f}",
                    ]
                )
            if iso3 == "TGO":
                for yr in (2023, 2024):
                    pop_tgo_upd_rows.append(
                        [
                            "10",
                            loc_id,
                            "",
                            iso3,
                            iso2,
                            loc_id,
                            "4",
                            "Country/Area",
                            parent_id,
                            name,
                            "2",
                            "Medium",
                            str(yr),
                            str(yr),
                            age_label,
                            str(age),
                            "1",
                            "1.000",
                            "1.000",
                            "2.000",
                        ]
                    )

    _write_csv(
        raw_dir / src["population_single_age_sex_hist"].filename,
        _POP_HEADERS,
        pop_hist_rows,
        gz=True,
    )
    _write_csv(
        raw_dir / src["population_single_age_sex_proj"].filename,
        _POP_HEADERS,
        pop_proj_rows,
        gz=True,
    )
    upd_pop_name = src["population_single_age_sex_proj"].update_filename
    assert upd_pop_name is not None
    _write_csv(raw_dir / "update" / upd_pop_name, _POP_HEADERS, pop_tgo_upd_rows, gz=False)

    # ASFR (includes both Medium and High variants so we prove Variant='Medium' pushdown works)
    asfr_rows: list[list[object]] = []
    for loc_id, iso3, iso2, parent_id, name, _, _ in countries_meta:
        for variant, rate in (("Medium", 100.0), ("High", 250.0)):
            for yr in (2023, 2024):
                for age in range(15, 50):
                    asfr_rows.append(
                        [
                            "10",
                            loc_id,
                            "",
                            iso3,
                            iso2,
                            loc_id,
                            "4",
                            "Country/Area",
                            parent_id,
                            name,
                            "2",
                            variant,
                            str(yr),
                            f"{yr}.5",
                            str(age),
                            str(age),
                            "1",
                            f"{rate:.3f}",
                            "2.85",
                            "1.0",
                        ]
                    )
    _write_csv(raw_dir / src["fertility_asfr"].filename, _ASFR_HEADERS, asfr_rows, gz=True)

    # Complete life tables (both Female and Male, using Gompertz-Makeham fixture with radix 100,000)
    for key, sex_id, sex_name in (
        ("mortality_life_table_female", "2", "Female"),
        ("mortality_life_table_male", "1", "Male"),
    ):
        lt_rows: list[list[object]] = []
        for loc_id, iso3, iso2, parent_id, name, _, _ in countries_meta:
            for age in range(101):
                lx_val = float(lt.l[age]) * radix
                big_l_val = float(lt.big_l[age]) * radix
                if corrupt_life_table and iso3 == "PAK" and age == 50:
                    big_l_val = lx_val * 1.5  # deliberately break Tx(x) - Tx(x+1) == Lx(x)
                tx_val = float(lt.t[age]) * radix
                ex_val = tx_val / lx_val if lx_val > 0 else 0.0
                if age == 0:
                    sx_val = big_l_val / lx_val
                elif age < 100:
                    sx_val = float(lt.big_l[age]) / float(lt.big_l[age - 1])
                else:
                    sx_val = float(lt.t[100]) / float(lt.t[99])
                lt_rows.append(
                    [
                        "10",
                        loc_id,
                        "",
                        iso3,
                        iso2,
                        loc_id,
                        "4",
                        "Country/Area",
                        parent_id,
                        name,
                        "2",
                        "Medium",
                        "2023",
                        "2023.5",
                        sex_id,
                        sex_name,
                        "100+" if age == 100 else str(age),
                        str(age),
                        "1",
                        "0.01",
                        "0.01",
                        "0.99",
                        f"{lx_val:.6f}",
                        "100.0",
                        f"{big_l_val:.6f}",
                        f"{sx_val:.8f}",
                        f"{tx_val:.6f}",
                        f"{ex_val:.6f}",
                        "0.5",
                    ]
                )
        _write_csv(raw_dir / src[key].filename, _LT_HEADERS, lt_rows, gz=True)


def test_explicit_names_resolves_lx_collision_and_migration_weights_sum_to_one() -> None:
    names = build_explicit_duckdb_names(_LT_HEADERS, is_life_table=True)
    assert "lx_survivors" in names
    assert "Lx_person_years" in names
    assert len({n.lower() for n in names}) == len(names)

    weights = build_migration_age_sex_weights(load_modeling_config())
    assert len(weights) == 202
    assert pytest.approx(sum(w for _, _, w in weights), abs=1e-12) == 1.0


def test_un_wpp_adapter_ingests_synthetic_bundle_idempotently(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    manifests_dir = tmp_path / "manifests"
    _build_synthetic_un_bundle(raw_dir)

    adapter = UnWppAdapter()
    with PopIntelStore(tmp_path / "popintel.duckdb") as store:
        manifest = adapter.ingest_to_store(store, raw_dir, manifests_dir=manifests_dir)

        # World excluded; only PAK, NAM, TGO loaded; Namibia ISO2='NA' preserved verbatim.
        countries = store.query_df(
            "SELECT iso3, iso2, region, subregion FROM countries ORDER BY iso3"
        )
        assert list(countries["iso3"]) == ["NAM", "PAK", "TGO"]
        assert countries.loc[countries["iso3"] == "NAM", "iso2"].iloc[0] == "NA"
        assert countries.loc[countries["iso3"] == "PAK", "region"].iloc[0] == "Asia"
        assert countries.loc[countries["iso3"] == "PAK", "subregion"].iloc[0] == "Southern Asia"

        # Year 2101 dropped; 2023='estimated', 2024='projected'; thousands -> persons.
        years_obs = store.execute(
            "SELECT DISTINCT year, observation_type FROM country_demographics ORDER BY year"
        ).fetchall()
        assert years_obs == [(2023, "estimated"), (2024, "projected")]

        # Togo count overlay applied (202,000 persons, NOT base 101,000).
        tgo_pop = store.execute(
            "SELECT value FROM country_demographics "
            "WHERE iso3 = 'TGO' AND year = 2023 AND indicator_id = 'population_jan1'"
        ).fetchone()
        assert tgo_pop is not None and pytest.approx(float(tgo_pop[0])) == 202_000.0

        # Pakistan 2023 pyramid sums exactly to population_jan1 (202,000 persons).
        pak_pyr = store.execute(
            "SELECT SUM(population) FROM country_age_sex_cohorts WHERE iso3 = 'PAK' AND year = 2023"
        ).fetchone()
        assert pak_pyr is not None and pytest.approx(float(pak_pyr[0])) == 202_000.0

        # ASFR filtered to Variant='Medium' (100.0, not High 250.0) and female ages 15..49 only.
        asfr_vals = store.execute(
            "SELECT DISTINCT asfr_per_1000 FROM country_age_sex_cohorts "
            "WHERE asfr_per_1000 IS NOT NULL"
        ).fetchall()
        assert asfr_vals == [(100.0,)]

        # Manifest + SHA-256 + wall_seconds / peak_ram_mb persisted.
        manifest_files = list(manifests_dir.glob("un_wpp_2024_*.json"))
        assert len(manifest_files) == 1
        saved = json.loads(manifest_files[0].read_text(encoding="utf-8"))
        assert saved["source_id"] == "un_wpp_2024"
        assert len(saved["files"]) == 8  # 6 core .csv.gz + 2 Togo count _Update.csv
        assert saved["metrics"]["wall_seconds"] >= 0.0
        assert saved["metrics"]["peak_ram_mb"] > 0.0
        assert manifest.metrics.row_counts["countries"] == 3
        assert manifest.metrics.row_counts["country_demographics"] == 3 * 2 * 17
        assert manifest.metrics.row_counts["country_age_sex_cohorts"] == 3 * 2 * 101 * 2

        # Re-ingesting must be idempotent with identical row counts and zero PK errors.
        second = adapter.ingest_to_store(store, raw_dir)
        assert second.metrics.row_counts == manifest.metrics.row_counts


def test_corrupted_life_table_identity_fails_ingest_and_rolls_back(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_bad"
    _build_synthetic_un_bundle(raw_dir, corrupt_life_table=True)

    adapter = UnWppAdapter()
    with PopIntelStore(tmp_path / "bad.duckdb") as store:
        with pytest.raises(ValueError, match="Life-table identity"):
            adapter.ingest_to_store(store, raw_dir)
        # Transaction rolled back cleanly: zero rows committed to country_demographics.
        count = store.execute("SELECT COUNT(*) FROM country_demographics").fetchone()
        assert count == (0,)
