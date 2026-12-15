"""Unit tests for exploratory clustering and Demographic Twin Finder (T4.7 / MODEL-05)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from popintel.config import load_agent_config
from popintel.exceptions import ProjectedDataForbiddenError, UnknownCountryCodeError
from popintel.ml.clustering import (
    EXPLORATORY_PROFILE_LABEL,
    find_demographic_twins,
    run_demographic_clustering,
)


def _make_clustering_df(*, n_per_regime: int = 6, include_outlier: bool = True) -> pd.DataFrame:
    """Create a deterministic multi-regime sovereign panel for year 2023."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    regimes = [
        # (prefix, region, tfr, med_age, e0, nmr, g5, gdp, urb, dr)
        ("Y", "Africa", 4.6, 18.5, 62.0, -0.5, 2.5, 2500.0, 38.0, 82.0),
        ("T", "Asia", 2.1, 31.0, 74.0, -0.2, 1.0, 14000.0, 62.0, 48.0),
        ("A", "Europe", 1.4, 44.5, 82.0, 2.0, -0.1, 52000.0, 81.0, 58.0),
    ]
    for r_idx, (pfx, reg, tfr, ma, e0, nmr, g5, gdp, urb, dr) in enumerate(regimes):
        for i in range(n_per_regime):
            iso3 = f"{pfx}{r_idx}{chr(65 + i)}"
            rows.append(
                {
                    "iso3": iso3,
                    "year": 2023,
                    "country_name": f"Country {iso3}",
                    "region": reg,
                    "income_group": "Test",
                    "observation_type": "estimated",
                    "tfr": float(tfr + rng.normal(0, 0.15)),
                    "median_age": float(ma + rng.normal(0, 0.8)),
                    "life_expectancy_both": float(e0 + rng.normal(0, 0.7)),
                    "net_migration_rate_per_1000": float(nmr + rng.normal(0, 0.3)),
                    "past_5y_growth_pct": float(g5 + rng.normal(0, 0.12)),
                    "gdp_per_capita_ppp_const": float(gdp * (1.0 + rng.normal(0, 0.05))),
                    "urban_population_pct": float(urb + rng.normal(0, 1.5)),
                    "dependency_ratio_total": float(dr + rng.normal(0, 1.5)),
                }
            )
    if include_outlier:
        rows.append(
            {
                "iso3": "QAT",
                "year": 2023,
                "country_name": "Qatar-Like Outlier",
                "region": "Asia",
                "income_group": "High income",
                "observation_type": "estimated",
                "tfr": 1.8,
                "median_age": 34.0,
                "life_expectancy_both": 81.0,
                "net_migration_rate_per_1000": 42.0,  # extreme migration outlier
                "past_5y_growth_pct": 5.8,
                "gdp_per_capita_ppp_const": 115000.0,
                "urban_population_pct": 99.0,
                "dependency_ratio_total": 18.0,
            }
        )
    return pd.DataFrame(rows)


def test_clustering_hygiene_determinism_json_and_hdbscan_edge_guard(tmp_path: Path) -> None:
    df = _make_clustering_df(n_per_regime=6, include_outlier=True)
    out_json = tmp_path / "clustering_summary.json"

    res_a = run_demographic_clustering(df, reference_year=2023, output_path=out_json)
    res_b = run_demographic_clustering(df, reference_year=2023)

    assert res_a.exploratory_label == EXPLORATORY_PROFILE_LABEL
    assert res_a.reference_year == 2023
    assert res_a.n_countries == len(df)
    # Deterministic assignments across repeated runs
    assert res_a.assignments == res_b.assignments
    assert res_a.gmm_benchmark == res_b.gmm_benchmark
    assert res_a.kmeans_benchmark == res_b.kmeans_benchmark
    assert res_a.hdbscan_benchmark.n_clusters >= 1

    # Strict JSON check (zero NaN/Infinity tokens)
    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant: {tok!r}")

    parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject)
    assert parsed["exploratory_label"] == EXPLORATORY_PROFILE_LABEL

    # Post-2023 or projected data rejected immediately
    bad_df = df.copy()
    bad_df.loc[0, "observation_type"] = "projected"
    with pytest.raises(ProjectedDataForbiddenError):
        run_demographic_clustering(bad_df, reference_year=2023)

    with pytest.raises(ProjectedDataForbiddenError):
        run_demographic_clustering(df, reference_year=2024)

    # HDBSCAN edge-case guard: < 2 non-noise clusters returns None metrics cleanly
    tiny_blob = _make_clustering_df(n_per_regime=3, include_outlier=False).iloc[:6].copy()
    for col in (
        "tfr",
        "median_age",
        "life_expectancy_both",
        "net_migration_rate_per_1000",
        "past_5y_growth_pct",
        "gdp_per_capita_ppp_const",
        "urban_population_pct",
        "dependency_ratio_total",
    ):
        tiny_blob[col] = 10.0 + np.arange(len(tiny_blob)) * 1e-4
    blob_res = run_demographic_clustering(tiny_blob, reference_year=2023)
    if blob_res.hdbscan_benchmark.n_clusters < 2:
        assert blob_res.hdbscan_benchmark.silhouette_score is None
        assert blob_res.hdbscan_benchmark.davies_bouldin_score is None


def test_demographic_twin_finder_exact_match_contiguity_exclusion_and_2003_cutoff() -> None:
    years = list(range(1960, 2024))
    rows: list[dict[str, Any]] = []

    # Target trajectory shape over 20 steps (step = 0..19)
    t_steps = np.arange(20, dtype=np.float64)
    target_tfr = 5.0 - 0.10 * t_steps
    target_ma = 18.0 + 0.25 * t_steps
    target_dr = 86.0 - 1.1 * t_steps
    target_urb = 30.0 + 0.6 * t_steps

    for yr in years:
        # AAA: 2004..2023 matches target trajectory exactly
        if yr >= 2004:
            k = yr - 2004
            tfr, ma, dr, urb = target_tfr[k], target_ma[k], target_dr[k], target_urb[k]
        else:
            tfr, ma, dr, urb = 6.2, 16.0, 95.0, 20.0
        rows.append(
            {
                "iso3": "AAA",
                "year": yr,
                "country_name": "Alpha",
                "observation_type": "estimated",
                "tfr": float(tfr),
                "median_age": float(ma),
                "dependency_ratio_total": float(dr),
                "urban_population_pct": float(urb),
                "age_15_64_pct": float(100.0 / (1.0 + dr / 100.0)),
                "gdp_per_capita_ppp_const": np.nan if yr < 1990 else 4500.0 + (yr - 1990) * 120.0,
                "pop_origin_jan1": 100_000_000.0 * (1.018 ** (yr - 1960)),
            }
        )

        # BBB: 1984..2003 matches target trajectory EXACTLY, then transitions over 2003..2023
        if 1984 <= yr <= 2003:
            k = yr - 1984
            tfr, ma, dr, urb = target_tfr[k], target_ma[k], target_dr[k], target_urb[k]
        elif yr > 2003:
            d = yr - 2003
            tfr = float(target_tfr[-1] - 0.05 * d)
            ma = float(target_ma[-1] + 0.4 * d)
            dr = float(target_dr[-1] - 0.8 * d)
            urb = float(target_urb[-1] + 0.9 * d)
        else:
            tfr, ma, dr, urb = 6.5, 15.5, 98.0, 18.0
        rows.append(
            {
                "iso3": "BBB",
                "year": yr,
                "country_name": "Beta Twin",
                "observation_type": "estimated",
                "tfr": float(tfr),
                "median_age": float(ma),
                "dependency_ratio_total": float(dr),
                "urban_population_pct": float(urb),
                "age_15_64_pct": float(100.0 / (1.0 + dr / 100.0)),
                # Explicitly NaN in 2003 to test nullable GDP outcome (must stay None, never 0.0)
                "gdp_per_capita_ppp_const": np.nan if yr <= 2003 else 9500.0,
                "pop_origin_jan1": 80_000_000.0 * (1.015 ** (yr - 1960)),
            }
        )

        # CCC: would match 1984..2003, EXCEPT year 1992 is missing (non-contiguous -> MUST skip)
        if yr != 1992:
            if 1984 <= yr <= 2003:
                k = yr - 1984
                tfr, ma, dr, urb = target_tfr[k], target_ma[k], target_dr[k], target_urb[k]
            else:
                tfr, ma, dr, urb = 3.0, 28.0, 55.0, 50.0
            rows.append(
                {
                    "iso3": "CCC",
                    "year": yr,
                    "country_name": "Gamma Gapped",
                    "observation_type": "estimated",
                    "tfr": float(tfr),
                    "median_age": float(ma),
                    "dependency_ratio_total": float(dr),
                    "urban_population_pct": float(urb),
                    "age_15_64_pct": float(100.0 / (1.0 + dr / 100.0)),
                    "gdp_per_capita_ppp_const": 6000.0,
                    "pop_origin_jan1": 50_000_000.0 * (1.01 ** (yr - 1960)),
                }
            )

        # DDD: matches ONLY on 1990..2009 (window_end=2009 > 2003 -> MUST NOT be matched)
        if 1990 <= yr <= 2009:
            k = yr - 1990
            tfr, ma, dr, urb = target_tfr[k], target_ma[k], target_dr[k], target_urb[k]
        else:
            tfr, ma, dr, urb = 1.5, 42.0, 50.0, 82.0
        rows.append(
            {
                "iso3": "DDD",
                "year": yr,
                "country_name": "Delta Late",
                "observation_type": "estimated",
                "tfr": float(tfr),
                "median_age": float(ma),
                "dependency_ratio_total": float(dr),
                "urban_population_pct": float(urb),
                "age_15_64_pct": float(100.0 / (1.0 + dr / 100.0)),
                "gdp_per_capita_ppp_const": 30000.0,
                "pop_origin_jan1": 60_000_000.0 * (1.005 ** (yr - 1960)),
            }
        )

    panel_df = pd.DataFrame(rows)
    result = find_demographic_twins(panel_df, iso3="AAA", reference_year=2023, top_k=3)

    assert result.target_iso3 == "AAA"
    assert result.target_window == (2004, 2023)
    assert len(result.twins) >= 1

    # Top twin MUST be BBB (1984..2003) with ~0 distance
    top = result.twins[0]
    assert top.twin_iso3 == "BBB"
    assert top.window_start == 1984
    assert top.window_end == 2003
    assert top.distance_score == pytest.approx(0.0, abs=1e-9)
    assert top.observed_20y_outcome.outcome_start_year == 2003
    assert top.observed_20y_outcome.outcome_end_year == 2023
    # Nullable GDP preserved cleanly as None (never coerced to 0.0)
    assert top.observed_20y_outcome.gdp_per_capita_start is None
    assert top.observed_20y_outcome.gdp_per_capita_end == pytest.approx(9500.0)
    assert top.observed_20y_outcome.gdp_per_capita_delta is None

    # Own country NEVER listed; every twin ends <= 2003; gapped CCC window 1984..2003 excluded
    for twin in result.twins:
        assert twin.twin_iso3 != "AAA"
        assert twin.window_end <= 2003
        assert twin.observed_20y_outcome.outcome_end_year <= 2023
        assert not (
            twin.twin_iso3 == "CCC" and twin.window_start == 1984 and twin.window_end == 2003
        )

    # Disclaimer carries zero banned causal phrases
    banned = load_agent_config().claim_auditor.forbid_causal_phrases_without_design
    for phrase in banned:
        assert phrase.lower() not in result.disclaimer.lower()

    # Unknown country & post-cutoff guards
    with pytest.raises(UnknownCountryCodeError):
        find_demographic_twins(panel_df, iso3="ZZZ", reference_year=2023)
    with pytest.raises(ProjectedDataForbiddenError):
        find_demographic_twins(panel_df, iso3="AAA", reference_year=2024)
