"""Unit tests for Persistence & Demographic Momentum baselines and metrics (T4.3 / MODEL-02)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from tests.fixtures.life_table import gompertz_makeham_table

from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.baselines import (
    DemographicMomentumBaseline,
    PersistenceBaseline,
    compute_regression_metrics,
    evaluate_baselines_on_folds,
    paired_country_bootstrap_mae_diff,
)


def _seed_stationary_store(
    store: PopIntelStore,
    *,
    years: tuple[int, ...] = tuple(range(1985, 2024)),
    countries: tuple[str, ...] = ("PAK", "JPN"),
    mutate_after_year: int | None = None,
) -> None:
    """Seed a deterministic DuckDB store with stationary Gompertz-Makeham cohorts (1985..2023)."""
    lt = gompertz_makeham_table()
    ages = np.arange(101, dtype=np.int64)
    pop_f = lt.big_l * 500_000.0
    pop_m = lt.big_l * 500_000.0
    tot_pop_stationary = float(np.sum(pop_f + pop_m))

    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    surv[99] = float(lt.t[100] / lt.t[99])
    surv[100] = float(lt.t[100] / lt.t[99])

    asfr_f = np.zeros(101, dtype=np.float64)
    asfr_f[20:35] = 1.0
    # Calibrate ASFR so births_f * S_birth == pop_f[0] (exact stationary population)
    s_birth = float(lt.s_birth)
    target_births_total = (float(pop_f[0]) / s_birth) * 2.0  # SRB=100 -> 50/50 split
    denom = float(np.sum(asfr_f[15:50] * pop_f[15:50]))
    asfr_f[15:50] = asfr_f[15:50] * (target_births_total * 1000.0 / denom)
    tfr_stationary = float(np.sum(asfr_f[15:50]) / 1000.0)
    e0_stationary = float(lt.t[0])

    store.bootstrap_schema(
        schema_version="1.3", dataset_version="test-stationary", ingest_mode="sample"
    )
    store.register_data_source(
        source_id="un_wpp_2024",
        publisher="Synthetic",
        dataset_name="Stationary Test",
        release_version="v1",
        source_url="https://example.invalid/un",
        license_name="MIT",
    )

    for iso3, name in (("PAK", "Pakistan"), ("JPN", "Japan")):
        if iso3 not in countries:
            continue
        store.execute(
            "INSERT INTO countries (iso3, iso2, country_name, region, is_sovereign_entity) "
            "VALUES (?, ?, ?, 'Asia', TRUE)",
            [iso3, iso3[:2], name],
        )

    for ind_id in (
        "population_jan1",
        "tfr",
        "nrr",
        "srb",
        "crude_birth_rate",
        "crude_death_rate",
        "median_age",
        "life_expectancy_both",
        "life_expectancy_male",
        "life_expectancy_female",
        "infant_mortality_per_1000",
        "net_migration_rate_per_1000",
        "net_migrants",
    ):
        store.execute(
            "INSERT INTO indicators "
            "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
            "VALUES (?, 'un_wpp_2024', ?, ?, 'test', 'unit')",
            [ind_id, ind_id, ind_id],
        )

    demo_rows: list[dict[str, object]] = []
    coh_rows: list[dict[str, object]] = []
    ts = pd.Timestamp("2026-12-14 00:00:00")

    for iso3 in countries:
        for yr in years:
            scale = 1.0
            if mutate_after_year is not None and yr > mutate_after_year:
                scale = 2.5  # dramatic shock strictly AFTER origin year
            pop_yr = tot_pop_stationary * scale
            tfr_yr = tfr_stationary * scale
            e0_yr = e0_stationary
            for ind_id, val in (
                ("population_jan1", pop_yr),
                ("tfr", tfr_yr),
                ("nrr", 1.0),
                ("srb", 100.0),
                ("crude_birth_rate", 14.0),
                ("crude_death_rate", 14.0),
                ("median_age", 38.0),
                ("life_expectancy_both", e0_yr),
                ("life_expectancy_male", e0_yr),
                ("life_expectancy_female", e0_yr),
                ("infant_mortality_per_1000", 5.0),
                ("net_migration_rate_per_1000", 0.0),
                ("net_migrants", 0.0),
            ):
                demo_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "indicator_id": ind_id,
                        "value": val,
                        "observation_type": "estimated",
                        "variant": "medium",
                        "source_id": "un_wpp_2024",
                        "ingested_at_utc": ts,
                    }
                )

            for age in ages:
                coh_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": int(age),
                        "sex": "M",
                        "population": float(pop_m[age]) * scale,
                        "asfr_per_1000": np.nan,
                        "survival_ratio": float(surv[age]),
                        "net_migrants": 0.0,
                        "observation_type": "estimated",
                        "variant": "medium",
                        "source_id": "un_wpp_2024",
                    }
                )
                coh_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": int(age),
                        "sex": "F",
                        "population": float(pop_f[age]) * scale,
                        "asfr_per_1000": float(asfr_f[age]) * scale if 15 <= age <= 49 else np.nan,
                        "survival_ratio": float(surv[age]),
                        "net_migrants": 0.0,
                        "observation_type": "estimated",
                        "variant": "medium",
                        "source_id": "un_wpp_2024",
                    }
                )

    store.connection.register("_tmp_d", pd.DataFrame(demo_rows))
    store.execute("INSERT INTO country_demographics SELECT * FROM _tmp_d")
    store.connection.unregister("_tmp_d")

    store.connection.register("_tmp_c", pd.DataFrame(coh_rows))
    store.execute("INSERT INTO country_age_sex_cohorts SELECT * FROM _tmp_c")
    store.connection.unregister("_tmp_c")


def test_persistence_baseline_returns_past_5y_growth_and_preserves_nans() -> None:
    df = pd.DataFrame(
        {
            "iso3": ["PAK", "JPN", "BRA"],
            "year": [2008, 2008, 2008],
            "past_5y_growth_pct": [2.15, -0.08, np.nan],
        }
    )
    preds = PersistenceBaseline().predict(df)
    assert preds.dtype == np.float64
    assert preds[0] == pytest.approx(2.15)
    assert preds[1] == pytest.approx(-0.08)
    assert np.isnan(preds[2])


def test_demographic_momentum_baseline_stationary_invariance_and_zero_future_leakage(
    tmp_path: Path,
) -> None:
    db_clean = tmp_path / "stationary_clean.duckdb"
    db_mut = tmp_path / "stationary_mut.duckdb"
    origin = 2008

    with PopIntelStore(db_clean) as s_clean:
        _seed_stationary_store(s_clean, years=tuple(range(2003, 2015)), countries=("PAK",))
        base_clean = DemographicMomentumBaseline(s_clean)
        rows = pd.DataFrame({"iso3": ["PAK"], "year": [origin]})
        pred_clean = base_clean.predict(rows)
        # Stationary population must project ~0.0% annualized 5-year growth
        assert pred_clean[0] == pytest.approx(0.0, abs=1e-7)

        # Reject post-allowed origin year (2019 + 5 = 2024 > 2023)
        with pytest.raises(ProjectedDataForbiddenError):
            base_clean.predict(pd.DataFrame({"iso3": ["PAK"], "year": [2019]}))

    # Mutate every year > 2008 in a second DB: momentum baseline at origin=2008 must be IDENTICAL
    with PopIntelStore(db_mut) as s_mut:
        _seed_stationary_store(
            s_mut,
            years=tuple(range(2003, 2015)),
            countries=("PAK",),
            mutate_after_year=origin,
        )
        base_mut = DemographicMomentumBaseline(s_mut)
        pred_mut = base_mut.predict(pd.DataFrame({"iso3": ["PAK"], "year": [origin]}))
        assert pred_mut[0] == pytest.approx(pred_clean[0], abs=1e-12)


def test_regression_metrics_and_paired_bootstrap_ci_completeness_and_nan_guard() -> None:
    countries = np.array(["PAK", "JPN", "BRA", "IND", "NGA", "USA", "DEU", "KEN"])
    y_true = np.array([2.0, -0.2, 1.0, 1.3, 2.5, 0.7, 0.1, 2.2])
    y_pers = np.array([2.5, 0.3, 1.5, 1.8, 3.0, 1.2, 0.6, 2.7])  # exact +0.50 MAE
    y_model = np.array([2.1, -0.1, 1.1, 1.4, 2.6, 0.8, 0.2, 2.3])  # exact +0.10 MAE
    pop_origin = np.full(len(countries), 100_000_000.0)
    pop_target = pop_origin * np.power(1.0 + y_true / 100.0, 5.0)

    metrics = compute_regression_metrics(
        y_true=y_true,
        y_pred=y_model,
        y_persistence=y_pers,
        pop_origin=pop_origin,
        pop_target=pop_target,
        countries=countries,
        horizon_years=5,
        n_resamples=500,
        random_seed=42,
    )
    assert metrics.n_evaluated == 8
    assert metrics.mae_pp == pytest.approx(0.10, abs=1e-9)
    assert metrics.rmse_pp == pytest.approx(0.10, abs=1e-9)
    assert metrics.bias_pp == pytest.approx(0.10, abs=1e-9)
    assert metrics.rel_mae_vs_persistence == pytest.approx(0.20, abs=1e-9)
    assert metrics.bootstrap is not None
    assert metrics.bootstrap.mae_diff_pp == pytest.approx(-0.40, abs=1e-9)
    assert (
        metrics.bootstrap.diff_ci_low
        <= metrics.bootstrap.mae_diff_pp
        <= metrics.bootstrap.diff_ci_high
    )
    assert metrics.bootstrap.rel_mae_ci_low is not None
    assert metrics.bootstrap.rel_mae_ci_high is not None
    assert metrics.bootstrap.rel_mae_ci_low <= 0.20 <= metrics.bootstrap.rel_mae_ci_high
    assert metrics.bootstrap.beats_persistence_significantly is True

    # Determinism check
    boot_a = paired_country_bootstrap_mae_diff(
        y_true=y_true,
        y_pred=y_model,
        y_persistence=y_pers,
        countries=countries,
        n_resamples=300,
        random_seed=42,
    )
    boot_b = paired_country_bootstrap_mae_diff(
        y_true=y_true,
        y_pred=y_model,
        y_persistence=y_pers,
        countries=countries,
        n_resamples=300,
        random_seed=42,
    )
    assert boot_a == boot_b

    # Non-finite values MUST fail fast (no silent NaN dropping)
    bad_pred = y_model.copy()
    bad_pred[2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_regression_metrics(
            y_true=y_true,
            y_pred=bad_pred,
            y_persistence=y_pers,
            pop_origin=pop_origin,
            pop_target=pop_target,
            countries=countries,
        )

    # Zero persistence MAE handled cleanly without division-by-zero / inf
    boot_zero = paired_country_bootstrap_mae_diff(
        y_true=y_true,
        y_pred=y_model,
        y_persistence=y_true,
        countries=countries,
        n_resamples=100,
        random_seed=42,
    )
    assert boot_zero.rel_mae_vs_persistence is None
    assert boot_zero.rel_mae_ci_low is None
    assert boot_zero.rel_mae_ci_high is None
    assert boot_zero.beats_persistence_significantly is False


def test_evaluate_baselines_on_folds_keeps_holdout_sealed_by_default(tmp_path: Path) -> None:
    db_path = tmp_path / "folds_base.duckdb"
    with PopIntelStore(db_path) as store:
        _seed_stationary_store(store, years=tuple(range(1985, 2024)), countries=("PAK", "JPN"))
        panel = build_ml_feature_panel(store, first_origin_year=1990)

        results = evaluate_baselines_on_folds(panel, store)
        # Default must ONLY evaluate tuning folds (fold_1, fold_2), keeping fold_3_holdout sealed
        fold_ids = [r.fold_id for r in results]
        assert fold_ids == ["fold_1", "fold_1", "fold_2", "fold_2"]
        model_names = [r.model_name for r in results]
        assert model_names == [
            "persistence_baseline",
            "demographic_momentum_baseline",
            "persistence_baseline",
            "demographic_momentum_baseline",
        ]
        for res in results:
            assert res.is_sealed_holdout is False
            assert res.metrics.n_evaluated == 2
            assert res.metrics.mae_pp == pytest.approx(0.0, abs=1e-6)
