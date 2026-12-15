"""Tests-first unit tests for historical Leslie simulator backtesting (T2.4 / FORE-04)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from tests.fixtures.life_table import gompertz_makeham_table

from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError
from popintel.simulation.backtest import (
    SimulatorBacktestReport,
    compute_backtest_point_metrics,
    compute_median_age_from_cohorts,
    run_simulator_backtest,
)
from popintel.simulation.leslie import (
    CohortState,
    build_migration_vectors,
    compute_life_expectancy_from_stock_ratios,
    step_cohort_matrix,
)


def _seed_exact_leslie_store(
    store: PopIntelStore,
    *,
    iso3: str = "PAK",
    start_year: int = 2009,
    end_year: int = 2023,
    tfr_by_year: dict[int, float] | None = None,
) -> None:
    """Seed a tiny store whose Jan-1 cohorts evolve via exact Leslie steps (oracle check).

    Includes 2009..2023 so origin=2013 + horizon=10 -> 2023 has a complete trailing 5-year
    migration window [2009..2013] and exact ground-truth Jan-1 cohorts through 2023.
    """
    store.bootstrap_schema(schema_version="1.3", dataset_version="2026.12", ingest_mode="sample")
    ts = datetime(2026, 12, 14, 0, 0, 0)
    store.register_data_source(
        source_id="un_wpp_2024",
        publisher="Synthetic",
        dataset_name="Exact Leslie Backtest Fixture",
        release_version="test-v1",
        source_url="https://example.invalid",
        license_name="MIT",
        retrieved_at_utc=ts,
    )
    store.execute(
        "INSERT INTO countries "
        "(iso3, iso2, un_m49_code, country_name, region, is_sovereign_entity) "
        "VALUES (?, 'PK', 586, 'Testland', 'Asia', TRUE)",
        [iso3],
    )
    for ind_id, code, domain, unit in (
        ("population_jan1", "TPopulation1Jan", "population", "persons"),
        ("life_expectancy_male", "LExMale", "mortality", "years"),
        ("life_expectancy_female", "LExFemale", "mortality", "years"),
        ("infant_mortality_per_1000", "IMR", "mortality", "per_1000_live_births"),
        ("srb", "SRB", "fertility", "male_per_100_female_births"),
        ("net_migrants", "NetMigrations", "migration", "persons"),
    ):
        store.execute(
            "INSERT INTO indicators "
            "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
            "VALUES (?, 'un_wpp_2024', ?, ?, ?, ?)",
            [ind_id, code, ind_id, domain, unit],
        )

    lt = gompertz_makeham_table()
    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    closure = float(lt.t[100] / lt.t[99])
    surv[99] = closure
    surv[100] = closure
    s_birth = float(lt.s_birth)
    e0 = compute_life_expectancy_from_stock_ratios(surv, s_birth)

    pop_m = (lt.big_l / lt.big_l.sum()) * 5_000_000.0
    pop_f = (lt.big_l / lt.big_l.sum()) * 5_000_000.0
    srb = 105.0

    demo_rows: list[tuple[object, ...]] = []
    cohort_rows: list[tuple[object, ...]] = []

    for yr in range(start_year, end_year + 1):
        tfr = (tfr_by_year or {}).get(yr, 2.8)
        asfr = np.zeros(101, dtype=np.float64)
        asfr[15:50] = (tfr * 1000.0) / 35.0
        net_mig_total = 10_000.0 if yr <= 2013 else 40_000.0
        mig_m, mig_f = build_migration_vectors(net_mig_total)

        tot_pop = float(pop_m.sum() + pop_f.sum())
        for ind_id, val in (
            ("population_jan1", tot_pop),
            ("life_expectancy_male", e0),
            ("life_expectancy_female", e0),
            ("infant_mortality_per_1000", 25.0),
            ("srb", srb),
            ("net_migrants", net_mig_total),
        ):
            demo_rows.append((iso3, yr, ind_id, val, "estimated", "medium", "un_wpp_2024", ts))

        for age in range(101):
            cohort_rows.append(
                (
                    iso3,
                    yr,
                    age,
                    "M",
                    float(pop_m[age]),
                    None,
                    float(surv[age]),
                    float(mig_m[age]),
                    "estimated",
                    "medium",
                    "un_wpp_2024",
                )
            )
            cohort_rows.append(
                (
                    iso3,
                    yr,
                    age,
                    "F",
                    float(pop_f[age]),
                    float(asfr[age]) if 15 <= age <= 49 else None,
                    float(surv[age]),
                    float(mig_f[age]),
                    "estimated",
                    "medium",
                    "un_wpp_2024",
                )
            )

        step = step_cohort_matrix(
            CohortState(
                pop_male=pop_m,
                pop_female=pop_f,
                asfr_per_1000=asfr,
                survival_male=surv,
                survival_female=surv,
                s_birth_male=s_birth,
                s_birth_female=s_birth,
                srb_males_per_100_females=srb,
                net_migration_male=mig_m,
                net_migration_female=mig_f,
            )
        )
        pop_m, pop_f = step.pop_male, step.pop_female

    store.connection.executemany(
        "INSERT INTO country_demographics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        demo_rows,
    )
    store.connection.executemany(
        "INSERT INTO country_age_sex_cohorts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        cohort_rows,
    )


def test_median_age_interpolation_and_point_metrics() -> None:
    # 10 people evenly split across ages 0..9 (1 per age) -> exact median age = 5.0
    uniform_10 = np.array([1.0] * 10 + [0.0] * 91, dtype=np.float64)
    assert compute_median_age_from_cohorts(uniform_10) == pytest.approx(5.0, abs=1e-12)

    # All 100 people in age bin 20 -> median is midpoint 20.5
    spike = np.zeros(101, dtype=np.float64)
    spike[20] = 100.0
    assert compute_median_age_from_cohorts(spike) == pytest.approx(20.5, abs=1e-12)

    actual = np.zeros(101, dtype=np.float64)
    actual[10] = 200.0
    actual[30] = 600.0
    actual[70] = 200.0
    pred = actual * 1.05  # +5% uniform scaling preserves age shares & median age exactly!
    metrics = compute_backtest_point_metrics(pred * 0.5, pred * 0.5, actual * 0.5, actual * 0.5)
    assert metrics["total_pop_ape_pct"] == pytest.approx(5.0, abs=1e-12)
    assert metrics["median_age_abs_err_years"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["dependency_ratio_abs_err_pp"] == pytest.approx(0.0, abs=1e-12)


def test_backtest_enforces_2023_cutoff_boundary_2013_allowed_2014_forbidden() -> None:
    with PopIntelStore(":memory:") as store:
        _seed_exact_leslie_store(store, start_year=2009, end_year=2023)

        # 2013 + 10 == 2023 is strictly allowed
        ok = run_simulator_backtest(
            store,
            origins=(2013,),
            horizon_years=10,
            iso3_codes=("PAK",),
        )
        assert ok.origins == (2013,)
        assert ok.horizon_years == 10
        assert ok.skipped_country_origins == ()

        # 2014 + 10 == 2024 exceeds hard cutoff 2023 -> ProjectedDataForbiddenError
        with pytest.raises(ProjectedDataForbiddenError):
            run_simulator_backtest(
                store,
                origins=(2014,),
                horizon_years=10,
                iso3_codes=("PAK",),
            )


def test_oracle_exact_tracking_frozen_zero_future_leakage_and_skipped_tracking(
    tmp_path: Path,
) -> None:
    tfr_schedule = {yr: 2.8 if yr <= 2013 else 1.8 for yr in range(2009, 2024)}
    out_json = tmp_path / "simulator_backtest.json"

    with PopIntelStore(":memory:") as store:
        _seed_exact_leslie_store(store, start_year=2009, end_year=2023, tfr_by_year=tfr_schedule)

        # Add a second country missing cohorts so we prove skipped_country_origins is never silent.
        store.execute(
            "INSERT INTO countries (iso3, iso2, country_name, region, is_sovereign_entity) "
            "VALUES ('JPN', 'JP', 'EmptyLand', 'Asia', TRUE)"
        )

        run_simulator_backtest(
            store,
            origins=(2013,),
            horizon_years=10,
            iso3_codes=("PAK", "JPN"),
            output_path=out_json,
        )
        assert out_json.is_file()
        parsed = SimulatorBacktestReport.model_validate_json(out_json.read_text(encoding="utf-8"))
        assert parsed.oracle_tripwire.passed is True

        # Oracle tracks exact Leslie ground truth to numerical precision (< 1e-6% APE)
        assert parsed.oracle_rates.total_pop_mape_pct < 1e-6
        assert parsed.oracle_rates.median_age_mae_years < 1e-6
        assert parsed.oracle_rates.dependency_ratio_mae_pp < 1e-6

        # Frozen rates diverge because actual post-2013 TFR dropped 2.8 -> 1.8 & migration jumped.
        assert parsed.frozen_rates.total_pop_mape_pct > 1.0
        frozen_pred_before = parsed.frozen_rates.worst_errors[0].predicted_total_pop

        # JPN was explicitly recorded as skipped (zero silent drops!)
        assert any(
            s.iso3 == "JPN" and s.origin_year == 2013 for s in parsed.skipped_country_origins
        )

        # Mutate future rates (2014..2022) and prove frozen_rates prediction stays bit-identical.
        store.execute(
            "UPDATE country_age_sex_cohorts SET asfr_per_1000 = asfr_per_1000 * 1.5 "
            "WHERE iso3 = 'PAK' AND year BETWEEN 2014 AND 2022 AND asfr_per_1000 IS NOT NULL"
        )
        store.execute(
            "UPDATE country_demographics SET value = value + 50000.0 "
            "WHERE iso3 = 'PAK' AND year BETWEEN 2014 AND 2022 AND indicator_id = 'net_migrants'"
        )
        report_2 = run_simulator_backtest(
            store,
            origins=(2013,),
            horizon_years=10,
            iso3_codes=("PAK",),
        )
        frozen_pred_after = report_2.frozen_rates.worst_errors[0].predicted_total_pop
        assert frozen_pred_after == pytest.approx(frozen_pred_before, rel=0.0, abs=1e-12)
