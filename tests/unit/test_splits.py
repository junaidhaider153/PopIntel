"""Unit tests for three-way embargoed temporal folds and country GroupKFold (T4.2 / MODEL-01)."""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from popintel.exceptions import (
    InsufficientDataError,
    LeakageViolationError,
    ProjectedDataForbiddenError,
)
from popintel.ml.splits import (
    get_sealed_holdout_split,
    iter_country_group_splits,
    iter_rolling_origin_splits,
    validate_fold_embargo,
)


def _make_panel_df(
    *,
    countries: tuple[str, ...] = ("BRA", "DEU", "IND", "JPN", "NGA", "PAK", "USA"),
    years: range = range(1980, 2019),
    custom_index: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for iso3 in countries:
        for yr in years:
            rows.append(
                {
                    "iso3": iso3,
                    "year": yr,
                    "observation_type": "estimated",
                    "feature_x": float(yr - 1980) * 0.1,
                    "annualized_5y_growth_pct": 1.25,
                }
            )
    df = pd.DataFrame(rows)
    if custom_index:
        # Deliberately non-0-based, non-monotonic index to verify positional np.intp safety
        df.index = pd.Index([1000 + i * 7 for i in range(len(df))])
    return df


def test_rolling_origin_tuning_and_sealed_holdout_embargo_invariants() -> None:
    df = _make_panel_df(custom_index=True)

    # Default iterator yields ONLY tuning folds (fold_1, fold_2), keeping fold_3_holdout sealed
    tuning_splits = list(iter_rolling_origin_splits(df))
    assert [s.fold_id for s in tuning_splits] == ["fold_1", "fold_2"]
    assert all(not s.is_sealed_holdout for s in tuning_splits)

    # Explicit opt-in includes fold_3_holdout; get_sealed_holdout_split fetches it directly
    all_splits = list(iter_rolling_origin_splits(df, include_sealed_holdout=True))
    assert [s.fold_id for s in all_splits] == ["fold_1", "fold_2", "fold_3_holdout"]
    sealed = get_sealed_holdout_split(df)
    assert sealed.fold_id == "fold_3_holdout"
    assert sealed.is_sealed_holdout is True
    assert np.array_equal(sealed.eval_idx, all_splits[-1].eval_idx)

    expected_bounds = {
        "fold_1": (1994, 1999, 2003, 2008),
        "fold_2": (1999, 2004, 2008, 2013),
        "fold_3_holdout": (2004, 2009, 2013, 2018),
    }

    for split in all_splits:
        fit_end, cal_min, cal_max, eval_yr = expected_bounds[split.fold_id]

        # Positional np.intp arrays safe with .iloc regardless of df.index
        for idx_arr in (split.fit_idx, split.calibration_idx, split.eval_idx):
            assert idx_arr.dtype == np.intp
            assert len(idx_arr) > 0
            assert int(idx_arr.min()) >= 0
            assert int(idx_arr.max()) < len(df)

        # Pairwise disjointness across fit, calibration, and eval
        fit_set = set(split.fit_idx.tolist())
        cal_set = set(split.calibration_idx.tolist())
        eval_set = set(split.eval_idx.tolist())
        assert fit_set.isdisjoint(cal_set)
        assert fit_set.isdisjoint(eval_set)
        assert cal_set.isdisjoint(eval_set)

        fit_years = df.iloc[split.fit_idx]["year"]
        cal_years = df.iloc[split.calibration_idx]["year"]
        eval_years = df.iloc[split.eval_idx]["year"]

        # Exact config boundaries
        assert int(fit_years.max()) == fit_end
        assert int(cal_years.min()) == cal_min
        assert int(cal_years.max()) == cal_max
        assert set(eval_years.unique().tolist()) == {eval_yr}

        # Mandatory inner embargo, outer embargo, and 2023 ground-truth ceiling
        assert int(fit_years.max()) + 5 <= int(cal_years.min())
        assert int(cal_years.max()) + 5 <= int(eval_years.min())
        assert int(fit_years.max()) + 5 <= int(eval_years.min())
        assert int(eval_years.max()) + 5 <= 2023


def test_validate_fold_embargo_rejects_every_leakage_mode() -> None:
    # Inner embargo violation: fit_max=1995 + 5 = 2000 > cal_min=1999
    with pytest.raises(LeakageViolationError, match="Inner embargo"):
        validate_fold_embargo(
            fit_years=np.array([1990, 1995]),
            calibration_years=np.array([1999, 2003]),
            eval_years=np.array([2008]),
            embargo_gap_years=5,
            horizon_years=5,
            hard_cutoff_year=2023,
        )

    # Outer embargo violation: cal_max=2004 + 5 = 2009 > eval_min=2008
    with pytest.raises(LeakageViolationError, match="Outer embargo"):
        validate_fold_embargo(
            fit_years=np.array([1990, 1994]),
            calibration_years=np.array([1999, 2004]),
            eval_years=np.array([2008]),
            embargo_gap_years=5,
            horizon_years=5,
            hard_cutoff_year=2023,
        )

    # Future calibration window (cal_min > eval_min)
    with pytest.raises(LeakageViolationError, match="Outer embargo"):
        validate_fold_embargo(
            fit_years=np.array([1990, 1994]),
            calibration_years=np.array([2010, 2012]),
            eval_years=np.array([2008]),
            embargo_gap_years=5,
            horizon_years=5,
            hard_cutoff_year=2023,
        )

    # Post-cutoff target violation: eval=2019 + 5 = 2024 > 2023
    with pytest.raises(ProjectedDataForbiddenError):
        validate_fold_embargo(
            fit_years=np.array([1995, 2004]),
            calibration_years=np.array([2009, 2013]),
            eval_years=np.array([2019]),
            embargo_gap_years=5,
            horizon_years=5,
            hard_cutoff_year=2023,
        )


def test_fail_fast_epistemic_guards_reject_projected_and_post_cutoff_rows() -> None:
    df = _make_panel_df()

    # year > 2023 fails immediately even if outside fold origins
    df_2024 = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "iso3": "PAK",
                        "year": 2024,
                        "observation_type": "estimated",
                        "feature_x": 4.4,
                        "annualized_5y_growth_pct": 1.1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ProjectedDataForbiddenError):
        list(iter_rolling_origin_splits(df_2024))
    with pytest.raises(ProjectedDataForbiddenError):
        list(iter_country_group_splits(df_2024))

    # observation_type == 'projected' fails immediately even when year <= 2023
    df_proj = df.copy()
    df_proj.loc[0, "observation_type"] = "projected"
    with pytest.raises(ProjectedDataForbiddenError):
        list(iter_rolling_origin_splits(df_proj))
    with pytest.raises(ProjectedDataForbiddenError):
        list(iter_country_group_splits(df_proj))


def test_target_col_filtering_and_non_empty_split_guard() -> None:
    df = _make_panel_df()
    # Mark one country's 2008 target as NaN -> excluded cleanly while fold_1 remains non-empty
    df.loc[(df["iso3"] == "PAK") & (df["year"] == 2008), "annualized_5y_growth_pct"] = np.nan
    fold_1 = next(iter_rolling_origin_splits(df, target_col="annualized_5y_growth_pct"))
    eval_slice = df.iloc[fold_1.eval_idx]
    assert "PAK" not in set(eval_slice["iso3"].tolist())
    assert len(eval_slice) == 6

    # Marking ALL 2008 targets as NaN leaves eval_idx empty -> InsufficientDataError
    df_empty_eval = df.copy()
    df_empty_eval.loc[df_empty_eval["year"] == 2008, "annualized_5y_growth_pct"] = np.nan
    with pytest.raises(InsufficientDataError):
        list(iter_rolling_origin_splits(df_empty_eval, target_col="annualized_5y_growth_pct"))

    # Missing calibration years -> InsufficientDataError
    df_no_cal = df.loc[(df["year"] < 1999) | (df["year"] > 2003)].copy()
    with pytest.raises(InsufficientDataError):
        list(iter_rolling_origin_splits(df_no_cal))


def test_country_group_splits_disjoint_deterministic_and_cutoff_guarded() -> None:
    df = _make_panel_df(
        countries=("BRA", "CHN", "DEU", "IND", "JPN", "KEN", "NGA", "PAK", "USA", "VNM"),
        years=range(2000, 2021),  # includes 2019 & 2020 (valid <=2023 rows, > max_origin=2018)
        custom_index=True,
    )

    splits_a = list(iter_country_group_splits(df, n_splits=5))
    assert len(splits_a) == 5

    all_eval_countries: list[str] = []
    for sp in splits_a:
        assert sp.train_idx.dtype == np.intp
        assert sp.eval_idx.dtype == np.intp
        assert set(sp.train_countries).isdisjoint(set(sp.eval_countries))
        assert set(sp.train_idx.tolist()).isdisjoint(set(sp.eval_idx.tolist()))
        # Default max_origin_year = 2018 excludes 2019/2020 from split indices
        assert int(df.iloc[sp.train_idx]["year"].max()) <= 2018
        assert int(df.iloc[sp.eval_idx]["year"].max()) <= 2018
        all_eval_countries.extend(sp.eval_countries)

    # Every country appears in eval exactly once across the 5 folds
    assert sorted(all_eval_countries) == sorted(df["iso3"].unique().tolist())

    # Shuffling input rows produces IDENTICAL country fold assignments (tie-safe determinism)
    df_shuffled = df.sample(frac=1.0, random_state=123)
    splits_b = list(iter_country_group_splits(df_shuffled, n_splits=5))
    assert [sp.eval_countries for sp in splits_a] == [sp.eval_countries for sp in splits_b]
    assert [sp.train_countries for sp in splits_a] == [sp.train_countries for sp in splits_b]

    # Too few distinct countries raises InsufficientDataError
    tiny_df = _make_panel_df(countries=("PAK", "JPN", "USA"))
    with pytest.raises(InsufficientDataError):
        list(iter_country_group_splits(tiny_df, n_splits=5))

    # Requesting max_origin_year > 2018 raises ProjectedDataForbiddenError
    with pytest.raises(ProjectedDataForbiddenError):
        list(iter_country_group_splits(df, max_origin_year=2019))
