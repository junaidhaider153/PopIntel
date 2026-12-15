"""Three-way embargoed temporal validation and country GroupKFold splits (T4.2 / MODEL-01).

Enforces the zero-leakage protocol from ``configs/modeling.yaml`` and ``ml-protocol.md``:
- Fail-fast cutoff guard rejects ``year > 2023`` or ``observation_type == 'projected'``.
- Three-way rolling-origin splits ``(fit, calibration, eval)`` verify inner embargo
  (``fit_max + 5 <= calibration_min``), outer embargo (``calibration_max + 5 <= eval_origin``),
  and ground-truth ceiling (``eval_origin + 5 <= 2023``).
- Tuning folds (``fold_1``, ``fold_2``) are yielded by default; ``fold_3_holdout`` requires
  explicit opt-in via ``include_sealed_holdout=True`` or ``get_sealed_holdout_split()``.
- All returned indices are 0-based positional ``np.intp`` arrays safe with ``.iloc`` and NumPy
  matrices regardless of ``df.index``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]

from popintel.config import ModelingConfig, RollingOriginFold, load_modeling_config
from popintel.exceptions import (
    InsufficientDataError,
    LeakageViolationError,
    ProjectedDataForbiddenError,
)

IntIndexArray = npt.NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class TemporalFoldSplit:
    """Three-way embargoed temporal fold carrying 0-based positional ``np.intp`` indices."""

    fold_id: str
    is_sealed_holdout: bool
    fit_idx: IntIndexArray
    calibration_idx: IntIndexArray
    eval_idx: IntIndexArray
    fit_origin_end: int
    calibration_origin_range: tuple[int, int]
    eval_origin: int
    embargo_gap_years: int
    horizon_years: int


@dataclass(frozen=True, slots=True)
class CountryGroupSplit:
    """Spatial unseen-country audit split (non-temporal; mixes eras, reported separately)."""

    fold_index: int
    train_idx: IntIndexArray
    eval_idx: IntIndexArray
    train_countries: tuple[str, ...]
    eval_countries: tuple[str, ...]
    max_origin_year: int


def _assert_panel_epistemic_hygiene(
    df: pd.DataFrame,
    *,
    hard_cutoff_year: int,
    allowed_observation_types: frozenset[str],
    require_iso3: bool = False,
    target_col: str | None = None,
) -> None:
    """Fail fast if required columns are missing or projected / >2023 rows appear in df."""
    if "year" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'year' column.")
    if require_iso3 and "iso3" not in df.columns:
        raise ValueError("Input DataFrame must contain an 'iso3' column for GroupKFold splits.")
    if target_col is not None and target_col not in df.columns:
        raise ValueError(f"Requested target_col {target_col!r} not found in DataFrame columns.")

    if df.empty:
        return

    max_year = int(df["year"].max())
    if max_year > hard_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"Input panel contains year={max_year} > hard_observed_cutoff_year="
            f"{hard_cutoff_year}. Projected years are forbidden in ML splits.",
            details={
                "max_year": max_year,
                "hard_observed_cutoff_year": hard_cutoff_year,
            },
        )

    if "observation_type" in df.columns:
        obs_types = {str(v) for v in df["observation_type"].dropna().unique().tolist()}
        disallowed = sorted(obs_types - allowed_observation_types)
        if disallowed:
            raise ProjectedDataForbiddenError(
                f"Input panel contains disallowed observation_type(s) {disallowed}; "
                f"allowed={sorted(allowed_observation_types)}.",
                details={"disallowed_observation_types": disallowed},
            )


def validate_fold_embargo(
    *,
    fit_years: npt.ArrayLike,
    calibration_years: npt.ArrayLike,
    eval_years: npt.ArrayLike,
    embargo_gap_years: int = 5,
    horizon_years: int = 5,
    hard_cutoff_year: int = 2023,
    fold_id: str = "custom",
) -> None:
    """Programmatically verify non-emptiness, inner/outer embargoes, and <=2023 cutoff."""
    fit_arr = np.asarray(fit_years, dtype=np.int64)
    cal_arr = np.asarray(calibration_years, dtype=np.int64)
    eval_arr = np.asarray(eval_years, dtype=np.int64)

    if fit_arr.size == 0 or cal_arr.size == 0 or eval_arr.size == 0:
        raise InsufficientDataError(
            f"Fold '{fold_id}' has an empty split "
            f"(fit={fit_arr.size}, calibration={cal_arr.size}, eval={eval_arr.size}).",
            details={
                "fold_id": fold_id,
                "fit_rows": int(fit_arr.size),
                "calibration_rows": int(cal_arr.size),
                "eval_rows": int(eval_arr.size),
            },
        )

    fit_max = int(np.max(fit_arr))
    cal_min = int(np.min(cal_arr))
    cal_max = int(np.max(cal_arr))
    eval_min = int(np.min(eval_arr))
    eval_max = int(np.max(eval_arr))

    if eval_max + horizon_years > hard_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"Fold '{fold_id}' eval target year ({eval_max} + {horizon_years} = "
            f"{eval_max + horizon_years}) exceeds hard_observed_cutoff_year ({hard_cutoff_year}).",
            details={
                "fold_id": fold_id,
                "eval_max": eval_max,
                "horizon_years": horizon_years,
                "hard_observed_cutoff_year": hard_cutoff_year,
            },
        )

    if fit_max + embargo_gap_years > cal_min:
        raise LeakageViolationError(
            f"Inner embargo violated on fold '{fold_id}': "
            f"fit_max ({fit_max}) + embargo ({embargo_gap_years}) > cal_min ({cal_min}).",
            details={
                "fold_id": fold_id,
                "fit_max": fit_max,
                "cal_min": cal_min,
                "embargo_gap_years": embargo_gap_years,
            },
        )

    if cal_max + embargo_gap_years > eval_min:
        raise LeakageViolationError(
            f"Outer embargo violated on fold '{fold_id}': "
            f"cal_max ({cal_max}) + embargo ({embargo_gap_years}) > eval_min ({eval_min}).",
            details={
                "fold_id": fold_id,
                "cal_max": cal_max,
                "eval_min": eval_min,
                "embargo_gap_years": embargo_gap_years,
            },
        )

    if fit_max + embargo_gap_years > eval_min:
        raise LeakageViolationError(
            f"Outer embargo violated on fold '{fold_id}': "
            f"fit_max ({fit_max}) + embargo ({embargo_gap_years}) > eval_min ({eval_min}).",
            details={
                "fold_id": fold_id,
                "fit_max": fit_max,
                "eval_min": eval_min,
                "embargo_gap_years": embargo_gap_years,
            },
        )


def _build_temporal_split(
    years_arr: npt.NDArray[np.int64],
    valid_mask: npt.NDArray[np.bool_],
    fold_cfg: RollingOriginFold,
    *,
    is_sealed_holdout: bool,
    embargo_gap_years: int,
    horizon_years: int,
    hard_cutoff_year: int,
) -> TemporalFoldSplit:
    cal_min, cal_max = fold_cfg.calibration_origins

    fit_mask = valid_mask & (years_arr <= fold_cfg.fit_origin_end)
    cal_mask = valid_mask & (years_arr >= cal_min) & (years_arr <= cal_max)
    eval_mask = valid_mask & (years_arr == fold_cfg.eval_origin)

    fit_idx = np.flatnonzero(fit_mask).astype(np.intp)
    cal_idx = np.flatnonzero(cal_mask).astype(np.intp)
    eval_idx = np.flatnonzero(eval_mask).astype(np.intp)

    validate_fold_embargo(
        fit_years=years_arr[fit_idx],
        calibration_years=years_arr[cal_idx],
        eval_years=years_arr[eval_idx],
        embargo_gap_years=embargo_gap_years,
        horizon_years=horizon_years,
        hard_cutoff_year=hard_cutoff_year,
        fold_id=fold_cfg.fold_id,
    )

    return TemporalFoldSplit(
        fold_id=fold_cfg.fold_id,
        is_sealed_holdout=is_sealed_holdout,
        fit_idx=fit_idx,
        calibration_idx=cal_idx,
        eval_idx=eval_idx,
        fit_origin_end=fold_cfg.fit_origin_end,
        calibration_origin_range=(cal_min, cal_max),
        eval_origin=fold_cfg.eval_origin,
        embargo_gap_years=embargo_gap_years,
        horizon_years=horizon_years,
    )


def iter_rolling_origin_splits(
    df: pd.DataFrame,
    *,
    include_sealed_holdout: bool = False,
    target_col: str | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> Iterator[TemporalFoldSplit]:
    """Yield three-way embargoed temporal folds from ``configs/modeling.yaml``.

    By default ``include_sealed_holdout=False`` yields only tuning folds (``fold_1``, ``fold_2``)
    so ``fold_3_holdout`` remains sealed until model selection is frozen (ADR-017).
    """
    cfg = modeling_cfg or load_modeling_config()
    tp = cfg.temporal_protocol
    sealed_id = cfg.model_selection_policy.sealed_holdout_fold

    _assert_panel_epistemic_hygiene(
        df,
        hard_cutoff_year=tp.hard_observed_cutoff_year,
        allowed_observation_types=frozenset(tp.allowed_observation_types),
        require_iso3=False,
        target_col=target_col,
    )

    years_arr = df["year"].to_numpy(dtype=np.int64)
    if target_col is not None:
        valid_mask = df[target_col].notna().to_numpy(dtype=np.bool_)
    else:
        valid_mask = np.ones(len(df), dtype=np.bool_)

    for fold_cfg in tp.rolling_origin_folds:
        is_sealed = fold_cfg.fold_id == sealed_id
        if is_sealed and not include_sealed_holdout:
            continue
        yield _build_temporal_split(
            years_arr,
            valid_mask,
            fold_cfg,
            is_sealed_holdout=is_sealed,
            embargo_gap_years=tp.embargo_gap_years,
            horizon_years=tp.forecast_horizon_years,
            hard_cutoff_year=tp.hard_observed_cutoff_year,
        )


def get_sealed_holdout_split(
    df: pd.DataFrame,
    *,
    target_col: str | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> TemporalFoldSplit:
    """Explicitly retrieve the sealed temporal holdout fold (``fold_3_holdout``)."""
    cfg = modeling_cfg or load_modeling_config()
    sealed_id = cfg.model_selection_policy.sealed_holdout_fold

    for split in iter_rolling_origin_splits(
        df,
        include_sealed_holdout=True,
        target_col=target_col,
        modeling_cfg=cfg,
    ):
        if split.fold_id == sealed_id:
            return split

    raise ValueError(f"Configured sealed holdout fold {sealed_id!r} not found in modeling config.")


def iter_country_group_splits(
    df: pd.DataFrame,
    *,
    n_splits: int | None = None,
    max_origin_year: int | None = None,
    target_col: str | None = None,
    modeling_cfg: ModelingConfig | None = None,
) -> Iterator[CountryGroupSplit]:
    """Yield deterministic country-level GroupKFold splits (zero iso3 overlap; spatial audit).

    Countries are assigned greedily by descending row count with lexicographic ``iso3`` tie
    breaking so fold membership is 100% deterministic regardless of DataFrame row order.
    """
    cfg = modeling_cfg or load_modeling_config()
    tp = cfg.temporal_protocol

    _assert_panel_epistemic_hygiene(
        df,
        hard_cutoff_year=tp.hard_observed_cutoff_year,
        allowed_observation_types=frozenset(tp.allowed_observation_types),
        require_iso3=True,
        target_col=target_col,
    )

    resolved_splits = tp.country_holdout_folds if n_splits is None else int(n_splits)
    if resolved_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {resolved_splits}")

    max_allowed_origin = tp.hard_observed_cutoff_year - tp.forecast_horizon_years
    resolved_max_origin = max_allowed_origin if max_origin_year is None else int(max_origin_year)
    if resolved_max_origin + tp.forecast_horizon_years > tp.hard_observed_cutoff_year:
        raise ProjectedDataForbiddenError(
            f"max_origin_year={resolved_max_origin} with horizon={tp.forecast_horizon_years} "
            f"exceeds hard_observed_cutoff_year={tp.hard_observed_cutoff_year}.",
            details={
                "max_origin_year": resolved_max_origin,
                "horizon_years": tp.forecast_horizon_years,
                "hard_observed_cutoff_year": tp.hard_observed_cutoff_year,
            },
        )

    years_arr = df["year"].to_numpy(dtype=np.int64)
    eligible_mask = years_arr <= resolved_max_origin
    if target_col is not None:
        eligible_mask = eligible_mask & df[target_col].notna().to_numpy(dtype=np.bool_)

    eligible_pos = np.flatnonzero(eligible_mask).astype(np.intp)
    if eligible_pos.size == 0:
        raise InsufficientDataError(
            f"No eligible rows found for country GroupKFold with year <= {resolved_max_origin}."
        )

    iso_values = df["iso3"].astype(str).to_numpy()
    eligible_iso = iso_values[eligible_pos]

    # Count rows per country and sort deterministically: (-count, iso3)
    counts_by_iso: dict[str, int] = {}
    for code in eligible_iso:
        counts_by_iso[code] = counts_by_iso.get(code, 0) + 1

    if len(counts_by_iso) < resolved_splits:
        raise InsufficientDataError(
            f"Cannot build {resolved_splits}-fold country GroupKFold with only "
            f"{len(counts_by_iso)} distinct sovereign countries.",
            details={
                "n_splits": resolved_splits,
                "distinct_countries": len(counts_by_iso),
            },
        )

    sorted_groups = sorted(counts_by_iso.items(), key=lambda kv: (-kv[1], kv[0]))
    fold_sizes = [0] * resolved_splits
    fold_members: list[list[str]] = [[] for _ in range(resolved_splits)]

    for iso3, count in sorted_groups:
        # Pick lightest fold; lowest fold index breaks ties deterministically
        target_fold = min(range(resolved_splits), key=lambda idx: (fold_sizes[idx], idx))
        fold_members[target_fold].append(iso3)
        fold_sizes[target_fold] += count

    all_countries_sorted = sorted(counts_by_iso)
    for fold_idx in range(resolved_splits):
        eval_country_set = set(fold_members[fold_idx])
        eval_countries = tuple(sorted(eval_country_set))
        train_countries = tuple(c for c in all_countries_sorted if c not in eval_country_set)

        eval_mask = eligible_mask & np.isin(iso_values, list(eval_country_set))
        train_mask = eligible_mask & (~eval_mask)

        train_idx = np.flatnonzero(train_mask).astype(np.intp)
        eval_idx = np.flatnonzero(eval_mask).astype(np.intp)
        if train_idx.size == 0 or eval_idx.size == 0:
            raise InsufficientDataError(
                f"Country GroupKFold fold {fold_idx} produced an empty split."
            )

        yield CountryGroupSplit(
            fold_index=fold_idx,
            train_idx=train_idx,
            eval_idx=eval_idx,
            train_countries=train_countries,
            eval_countries=eval_countries,
            max_origin_year=resolved_max_origin,
        )
