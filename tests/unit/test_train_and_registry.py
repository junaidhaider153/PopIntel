"""Unit tests for ML trainer, SHA-256 registry, experiments.csv, and sealed holdout (T4.4)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from tests.fixtures.life_table import gompertz_makeham_table

from popintel.db.store import PopIntelStore
from popintel.exceptions import ProjectedDataForbiddenError
from popintel.features.builder import build_ml_feature_panel
from popintel.ml.registry import (
    ExperimentLogRow,
    ModelRegistryRecord,
    append_experiment_log,
    get_active_model_record,
    has_prior_holdout_run,
    load_verified_model_artifact,
    register_model_in_store,
    save_model_artifact,
)
from popintel.ml.train import (
    FittedModelBundle,
    evaluate_sealed_holdout,
    run_country_group_spatial_audit,
    select_fit_features,
    tune_and_select_models,
)


def _seed_five_country_store(store: PopIntelStore) -> None:
    """Seed a deterministic 5-country (1985..2023) DuckDB store including UKR for shock flags."""
    lt = gompertz_makeham_table()
    ages = np.arange(101, dtype=np.int64)
    surv = np.empty(101, dtype=np.float64)
    surv[:99] = lt.big_l[1:100] / lt.big_l[:99]
    surv[99] = float(lt.t[100] / lt.t[99])
    surv[100] = float(lt.t[100] / lt.t[99])
    e0_base = float(lt.t[0])

    asfr_base = np.zeros(101, dtype=np.float64)
    asfr_base[20:35] = 120.0

    store.bootstrap_schema(schema_version="1.3", dataset_version="synth-ml", ingest_mode="sample")
    store.register_data_source(
        source_id="un_wpp_2024",
        publisher="Synthetic",
        dataset_name="UN Synth",
        release_version="v1",
        source_url="https://example.invalid/un",
        license_name="MIT",
    )
    store.register_data_source(
        source_id="world_bank_wdi",
        publisher="Synthetic",
        dataset_name="WB Synth",
        release_version="v1",
        source_url="https://example.invalid/wb",
        license_name="MIT",
    )

    countries = (
        ("PAK", "PK", "Pakistan", "Asia", 1.021, 3.8),
        ("JPN", "JP", "Japan", "Asia", 0.998, 1.35),
        ("BRA", "BR", "Brazil", "Latin America", 1.010, 1.9),
        ("UKR", "UA", "Ukraine", "Europe", 0.993, 1.4),
        ("KEN", "KE", "Kenya", "Africa", 1.024, 4.1),
    )
    for iso3, iso2, name, region, _, _ in countries:
        store.execute(
            "INSERT INTO countries (iso3, iso2, country_name, region, is_sovereign_entity) "
            "VALUES (?, ?, ?, ?, TRUE)",
            [iso3, iso2, name, region],
        )

    un_inds = (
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
    )
    wb_inds = ("urban_population_pct", "under5_mortality_per_1000", "gdp_growth_annual_pct")
    for ind_id in un_inds:
        store.execute(
            "INSERT INTO indicators "
            "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
            "VALUES (?, 'un_wpp_2024', ?, ?, 'demo', 'unit')",
            [ind_id, ind_id, ind_id],
        )
    for ind_id in wb_inds:
        store.execute(
            "INSERT INTO indicators "
            "(indicator_id, source_id, source_code, indicator_name, domain, unit) "
            "VALUES (?, 'world_bank_wdi', ?, ?, 'wb', 'unit')",
            [ind_id, ind_id, ind_id],
        )

    demo_rows: list[dict[str, object]] = []
    coh_rows: list[dict[str, object]] = []
    ts = pd.Timestamp("2026-12-14 00:00:00")
    tot_lt = float(np.sum(lt.big_l))

    for c_idx, (iso3, _, _, _, g_rate, tfr0) in enumerate(countries):
        for yr in range(1985, 2024):
            dt = yr - 1985
            pop = (30_000_000.0 + 10_000_000.0 * c_idx) * (g_rate**dt)
            if iso3 == "UKR" and yr >= 2022:
                pop *= 0.85  # synthetic exogenous shock in 2022-2023
            tfr = max(1.0, tfr0 - 0.02 * dt)
            med_age = 19.0 + 5.0 * c_idx + 0.18 * dt
            nmr = -0.5 + 0.3 * c_idx + 0.05 * np.sin(dt)

            for ind_id, val, src_id, obs_t in (
                ("population_jan1", pop, "un_wpp_2024", "estimated"),
                ("tfr", tfr, "un_wpp_2024", "estimated"),
                ("nrr", tfr * 0.47, "un_wpp_2024", "estimated"),
                ("srb", 105.0, "un_wpp_2024", "estimated"),
                ("crude_birth_rate", 7.0 + 6.0 * tfr, "un_wpp_2024", "estimated"),
                ("crude_death_rate", 8.0 + 0.5 * c_idx, "un_wpp_2024", "estimated"),
                ("median_age", med_age, "un_wpp_2024", "estimated"),
                ("life_expectancy_both", e0_base, "un_wpp_2024", "estimated"),
                ("life_expectancy_male", e0_base - 1.5, "un_wpp_2024", "estimated"),
                ("life_expectancy_female", e0_base + 1.5, "un_wpp_2024", "estimated"),
                (
                    "infant_mortality_per_1000",
                    max(3.0, 50.0 - 0.8 * dt),
                    "un_wpp_2024",
                    "estimated",
                ),
                ("net_migration_rate_per_1000", nmr, "un_wpp_2024", "estimated"),
                ("net_migrants", pop * nmr / 1000.0, "un_wpp_2024", "estimated"),
                (
                    "urban_population_pct",
                    35.0 + 10.0 * c_idx + 0.3 * dt,
                    "world_bank_wdi",
                    "observed",
                ),
                ("under5_mortality_per_1000", max(4.0, 65.0 - dt), "world_bank_wdi", "observed"),
                (
                    "gdp_growth_annual_pct",
                    2.5 + 0.4 * np.cos(dt + c_idx),
                    "world_bank_wdi",
                    "observed",
                ),
            ):
                demo_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "indicator_id": ind_id,
                        "value": val,
                        "observation_type": obs_t,
                        "variant": "medium",
                        "source_id": src_id,
                        "ingested_at_utc": ts,
                    }
                )

            scale_lt = pop / (2.0 * tot_lt)
            asfr_scale = tfr / (float(np.sum(asfr_base[15:50])) / 1000.0)
            for age in ages:
                p_age = float(lt.big_l[age]) * scale_lt
                coh_rows.append(
                    {
                        "iso3": iso3,
                        "year": yr,
                        "age_year": int(age),
                        "sex": "M",
                        "population": p_age,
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
                        "population": p_age,
                        "asfr_per_1000": float(asfr_base[age] * asfr_scale)
                        if 15 <= age <= 49
                        else np.nan,
                        "survival_ratio": float(surv[age]),
                        "net_migrants": 0.0,
                        "observation_type": "estimated",
                        "variant": "medium",
                        "source_id": "un_wpp_2024",
                    }
                )

    store.connection.register("_d", pd.DataFrame(demo_rows))
    store.execute("INSERT INTO country_demographics SELECT * FROM _d")
    store.connection.unregister("_d")

    store.connection.register("_c", pd.DataFrame(coh_rows))
    store.execute("INSERT INTO country_age_sex_cohorts SELECT * FROM _c")
    store.connection.unregister("_c")


def test_select_fit_features_screens_strictly_on_fit_df() -> None:
    fit_df = pd.DataFrame(
        {
            "clean_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
            "borderline_ok": [1.0, np.nan, 3.0, np.nan, 5.0],  # 0.40 <= 0.40 -> keep
            "too_sparse_in_fit": [1.0, np.nan, np.nan, np.nan, 5.0],  # 0.60 > 0.40 -> exclude
        }
    )
    selected, excluded = select_fit_features(
        fit_df,
        ("clean_feat", "borderline_ok", "too_sparse_in_fit"),
        max_missing_rate=0.40,
    )
    assert selected == ("clean_feat", "borderline_ok")
    assert excluded == ("too_sparse_in_fit",)


def test_artifact_sha256_tamper_detection_and_registry_cutoff_guard(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.joblib"
    payload = {"weights": [1.0, 2.0], "selected_feature_names": ("tfr", "median_age")}
    digest = save_model_artifact(payload, artifact_path)

    loaded = load_verified_model_artifact(artifact_path, digest)
    assert loaded == payload

    # Flip 1 byte -> MUST fail SHA-256 verification before joblib.load
    raw = bytearray(artifact_path.read_bytes())
    raw[-1] ^= 0xFF
    artifact_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_model_artifact(artifact_path, digest)

    # Registry enforces trained_cutoff_year <= 2023 and active toggling
    db_path = tmp_path / "reg.duckdb"
    with PopIntelStore(db_path) as store:
        store.bootstrap_schema(ingest_mode="sample")
        bad_rec = ModelRegistryRecord(
            model_version="bad_v1",
            model_family="ridge_regression",
            task_type="regression",
            target_name="annualized_5y_growth_pct",
            horizon_years=5,
            feature_schema_json="{}",
            hyperparams_json="{}",
            metrics_json="{}",
            dataset_version="test",
            trained_cutoff_year=2024,
            artifact_sha256=digest,
            artifact_path=str(artifact_path),
            created_at_utc="2026-12-14T00:00:00+00:00",
            is_active=True,
        )
        with pytest.raises(ProjectedDataForbiddenError):
            register_model_in_store(store, bad_rec)

        rec1 = bad_rec.model_copy(update={"model_version": "m_v1", "trained_cutoff_year": 2023})
        rec2 = bad_rec.model_copy(update={"model_version": "m_v2", "trained_cutoff_year": 2023})
        register_model_in_store(store, rec1, set_active=True)
        register_model_in_store(store, rec2, set_active=True)
        active = get_active_model_record(store)
        assert active is not None
        assert active.model_version == "m_v2"


def test_experiment_csv_logs_failed_runs_and_detects_holdout_reuse(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiments.csv"
    assert has_prior_holdout_run(csv_path) is False

    append_experiment_log(
        ExperimentLogRow(
            run_id="r_fail",
            timestamp_utc="2026-12-14T00:00:00+00:00",
            git_commit="abc123",
            dataset_version="test",
            phase_stage="tuning",
            fold_id="fold_1",
            is_sealed_holdout=False,
            model_family="xgboost_regressor",
            status="failed",
            notes="simulated failure",
        ),
        csv_path=csv_path,
    )
    assert has_prior_holdout_run(csv_path) is False

    append_experiment_log(
        ExperimentLogRow(
            run_id="r_hold",
            timestamp_utc="2026-12-14T00:01:00+00:00",
            git_commit="abc123",
            dataset_version="test",
            phase_stage="sealed_holdout",
            fold_id="fold_3_holdout",
            is_sealed_holdout=True,
            model_family="ridge_regression",
            status="ok",
            n_evaluated=5,
            mae_pp=0.35,
        ),
        csv_path=csv_path,
    )
    assert has_prior_holdout_run(csv_path) is True

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["status"] == "failed"
    assert rows[1]["status"] == "ok"


def test_end_to_end_tuning_sealed_holdout_and_spatial_audit_on_synthetic_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ml_synth.duckdb"
    selection_path = tmp_path / "frozen_model_selection.json"
    exp_csv = tmp_path / "experiments.csv"
    artifacts_dir = tmp_path / "artifacts"

    tiny_grids: dict[str, tuple[dict[str, Any], ...]] = {
        "ridge_regression": ({"alpha": 1.0}, {"alpha": 10.0}),
        "random_forest_regressor": ({"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 2},),
        "lightgbm_regressor": (
            {"n_estimators": 20, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5},
        ),
        "xgboost_regressor": ({"n_estimators": 20, "learning_rate": 0.05, "max_depth": 3},),
    }

    with PopIntelStore(db_path) as store:
        _seed_five_country_store(store)
        panel = build_ml_feature_panel(store, first_origin_year=1990)

        # 1. Tune strictly on fold_1 + fold_2 (fold_3_holdout untouched)
        selection = tune_and_select_models(
            panel,
            store,
            param_grids=tiny_grids,
            output_selection_path=selection_path,
            experiments_csv=exp_csv,
        )
        assert selection_path.is_file()
        assert selection.tuning_folds == ("fold_1", "fold_2")
        assert all(not r.is_sealed_holdout for r in selection.tuning_fold_results)
        assert set(selection.selected_hyperparams.keys()) == set(tiny_grids.keys())
        assert has_prior_holdout_run(exp_csv) is False

        # 2. Evaluate synthetic fold_3_holdout once -> holdout_reuse=False
        report1 = evaluate_sealed_holdout(
            panel,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=exp_csv,
            register_in_store=True,
        )
        assert report1.fold_id == "fold_3_holdout"
        assert report1.holdout_reuse is False
        assert len(report1.holdout_results) == 6  # 2 baselines + 4 ML families

        # Verify UKR shock flag captured in worst_errors
        headline_res = next(
            r for r in report1.holdout_results if r.model_family == report1.headline_ml_model_family
        )
        ukr_entries = [w for w in headline_res.worst_errors if w.iso3 == "UKR"]
        assert len(ukr_entries) == 1
        assert "covid19" in ukr_entries[0].known_shock_flags
        assert "ukraine_war_refugees" in ukr_entries[0].known_shock_flags

        # Verify saved artifact reloads via SHA-256 and carries exact selected_feature_names
        active_rec = get_active_model_record(store)
        assert active_rec is not None
        assert active_rec.model_version == report1.model_version
        loaded_bundle = load_verified_model_artifact(
            Path(active_rec.artifact_path),
            active_rec.artifact_sha256,
        )
        assert isinstance(loaded_bundle, FittedModelBundle)
        schema_meta = json.loads(active_rec.feature_schema_json)
        assert list(loaded_bundle.selected_feature_names) == schema_meta["selected_feature_names"]
        assert "wb_population_total" not in loaded_bundle.selected_feature_names
        assert "wb_tfr" not in loaded_bundle.selected_feature_names

        # Second synthetic holdout run MUST honestly log holdout_reuse=True
        report2 = evaluate_sealed_holdout(
            panel,
            store,
            selection,
            artifacts_dir=artifacts_dir,
            experiments_csv=exp_csv,
            register_in_store=False,
        )
        assert report2.holdout_reuse is True

        # 3. Non-temporal 5-fold country GroupKFold spatial audit
        spatial = run_country_group_spatial_audit(panel, selection)
        assert len(spatial) == 5
        assert all(s.n_eval_countries == 1 for s in spatial)
