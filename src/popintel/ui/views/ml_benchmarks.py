"""Screen 4: ML Benchmarks & Collinearity-Aware Grouped SHAP (Phase 3 / T4.8)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from popintel.ui.api_client import (
    ApiClientError,
    cached_ml_benchmarks,
    cached_ml_prediction,
)
from popintel.ui.components import (
    HISTORICAL_CUTOFF_YEAR,
    build_grouped_shap_figure,
    country_option_label,
    format_number,
    render_api_error,
    render_provenance_strip,
)


def _default_country_index(countries: list[dict[str, Any]], preferred_iso3: str = "PAK") -> int:
    for idx, item in enumerate(countries):
        if str(item.get("iso3", "")).upper() == preferred_iso3:
            return idx
    return 0


def _format_ci(low: Any, high: Any, *, decimals: int = 3) -> str:
    if low is None or high is None:
        return "n/a"
    return f"[{float(low):.{decimals}f}, {float(high):.{decimals}f}]"


def render_ml_benchmarks(base_url: str, countries: list[dict[str, Any]]) -> None:
    """Render Screen 4: Embargoed ML Benchmarks, Conformal Intervals & Grouped SHAP."""
    st.header("Embargoed ML Benchmarks & Grouped SHAP")
    st.info(
        "**Zero-Leakage Protocol & Non-Causal Framing:** Every regression model is benchmarked "
        "side-by-side against **Persistence** and **Demographic Momentum** baselines on identical "
        "5-year embargoed folds (cutoff <= 2023). Conformal coverage is **empirical, not "
        "guaranteed** (non-exchangeable temporal panels). SHAP and linear attributions reflect "
        "statistical associations only — never causal mechanisms."
    )

    try:
        with st.spinner("Loading embargoed ML benchmark tables..."):
            bench_env = cached_ml_benchmarks(base_url)
    except ApiClientError as exc:
        render_api_error(exc)
        return

    data: dict[str, Any] = bench_env["data"]
    provenance: dict[str, Any] = bench_env.get("provenance") or {}
    tuning: dict[str, Any] = data["tuning_selection"]
    holdout: dict[str, Any] = data["sealed_holdout"]
    conformal_map: dict[str, Any] = holdout.get("conformal_by_model") or {}

    # High-level summary strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frozen Headline ML", str(holdout["headline_ml_model_family"]))
    k2.metric("Frozen Best Tree (SHAP)", str(holdout["best_tree_model_family"]))
    k3.metric("Best on Holdout", str(holdout["best_overall_on_holdout"]))
    k4.metric(
        "Sealed Holdout Reuse",
        "NO (single-pass)" if not holdout.get("holdout_reuse") else "YES (re-run)",
    )

    # Sealed fold_3_holdout table (always includes both baselines + empirical conformal coverage)
    st.subheader(
        f"Sealed Holdout Fold (`{holdout['fold_id']}`, Origin {holdout['eval_origin']} -> "
        f"{int(holdout['eval_origin']) + 5})"
    )
    holdout_rows: list[dict[str, str]] = []
    for row in list(holdout.get("holdout_results") or []):
        m = row["metrics"]
        boot = m.get("bootstrap") or {}
        fam = str(row["model_family"])
        cm = conformal_map.get(fam)
        sens = row.get("sensitivity_excluding_country_shocks")
        holdout_rows.append(
            {
                "Candidate / Baseline": fam,
                "N": str(m["n_evaluated"]),
                "MAE (pp)": format_number(m.get("mae_pp"), decimals=4),
                "RMSE (pp)": format_number(m.get("rmse_pp"), decimals=4),
                "Bias (pp)": f"{float(m['bias_pp']):+.4f}",
                "RelMAE (95% CI)": (
                    f"{float(m['rel_mae_vs_persistence']):.4f} "
                    f"{_format_ci(boot.get('rel_mae_ci_low'), boot.get('rel_mae_ci_high'))}"
                    if m.get("rel_mae_vs_persistence") is not None
                    else "n/a"
                ),
                "No-Shock MAE": (
                    format_number(sens.get("mae_pp"), decimals=4)
                    if isinstance(sens, dict)
                    else "n/a"
                ),
                "80% Cov (Width)": (
                    f"{float(cm['empirical_coverage_80']) * 100:.1f}% "
                    f"({float(cm['mean_width_80_pp']):.2f} pp)"
                    if isinstance(cm, dict)
                    else "—"
                ),
                "90% Cov (Width)": (
                    f"{float(cm['empirical_coverage_90']) * 100:.1f}% "
                    f"({float(cm['mean_width_90_pp']):.2f} pp)"
                    if isinstance(cm, dict)
                    else "—"
                ),
            }
        )
    st.dataframe(holdout_rows, use_container_width=True, hide_index=True)
    st.caption(
        "Conformal coverage badge: `empirical_not_guaranteed`. "
        f"Vintage note: {holdout.get('vintage_caveat', '')}"
    )

    # Tuning folds table (fold_1 + fold_2, both baselines always present)
    with st.expander("Tuning Folds Breakdown (fold_1 & fold_2 — used for model selection)"):
        tuning_rows: list[dict[str, str]] = []
        for row in list(tuning.get("tuning_fold_results") or []):
            m = row["metrics"]
            boot = m.get("bootstrap") or {}
            tuning_rows.append(
                {
                    "Fold": str(row["fold_id"]),
                    "Candidate / Baseline": str(row["model_family"]),
                    "MAE (pp)": format_number(m.get("mae_pp"), decimals=4),
                    "RMSE (pp)": format_number(m.get("rmse_pp"), decimals=4),
                    "RelMAE (95% CI)": (
                        f"{float(m['rel_mae_vs_persistence']):.4f} "
                        f"{_format_ci(boot.get('rel_mae_ci_low'), boot.get('rel_mae_ci_high'))}"
                        if m.get("rel_mae_vs_persistence") is not None
                        else "n/a"
                    ),
                }
            )
        st.dataframe(tuning_rows, use_container_width=True, hide_index=True)

    # Derived classification vs baselines
    derived_cls = holdout.get("derived_classification") or {}
    if derived_cls:
        st.subheader("Derived 4-Class Growth Classification (Holdout vs. Baselines)")
        cls_rows = []
        for key in ("derived_model", "persistence_class_baseline", "majority_baseline"):
            c_obj = derived_cls.get(key)
            if isinstance(c_obj, dict):
                cls_rows.append(
                    {
                        "Model": str(c_obj["model_name"]),
                        "Accuracy": f"{float(c_obj['accuracy']) * 100:.2f}%",
                        "Macro F1": format_number(c_obj.get("macro_f1"), decimals=4),
                        "Multiclass Brier": format_number(
                            c_obj.get("multiclass_brier_score"), decimals=4
                        ),
                    }
                )
        st.dataframe(cls_rows, use_container_width=True, hide_index=True)

    # Country-level conformal prediction + Grouped SHAP inspection
    st.divider()
    st.subheader("Country Prediction, Conformal Intervals & Grouped SHAP")
    if not countries:
        st.warning("No countries available in catalog.")
        render_provenance_strip(provenance)
        return

    c1, c2 = st.columns([2.0, 1.0])
    with c1:
        selected = st.selectbox(
            "Select Country",
            options=countries,
            index=_default_country_index(countries, "PAK"),
            format_func=country_option_label,
            key="ml_predict_country",
        )
    with c2:
        origin_year = int(
            st.number_input(
                "Origin Year (<= 2023)",
                min_value=1960,
                max_value=HISTORICAL_CUTOFF_YEAR,
                value=2018,
                step=1,
                key="ml_predict_origin",
            )
        )

    iso3 = str(selected["iso3"])
    try:
        with st.spinner(f"Fetching conformal ML prediction & grouped SHAP for {iso3}..."):
            pred_env = cached_ml_prediction(base_url, iso3, origin_year=origin_year)
    except ApiClientError as exc:
        render_api_error(exc)
        render_provenance_strip(provenance)
        return

    pred: dict[str, Any] = pred_env["data"]
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric(
        f"ML Point ({pred['origin_year']}->{pred['target_year']})",
        f"{float(pred['point_estimate_pct']):+.3f} pp/yr",
    )
    p2.metric(
        "80% Conformal PI",
        f"[{float(pred['pi80'][0]):+.2f}, {float(pred['pi80'][1]):+.2f}]",
        help="Empirical split-conformal interval (not guaranteed on temporal panels).",
    )
    p3.metric(
        "90% Conformal PI",
        f"[{float(pred['pi90'][0]):+.2f}, {float(pred['pi90'][1]):+.2f}]",
    )
    p4.metric(
        "Persistence Baseline",
        (
            f"{float(pred['persistence_baseline_pct']):+.3f} pp/yr"
            if pred.get("persistence_baseline_pct") is not None
            else "N/A"
        ),
    )
    p5.metric("Derived Growth Class", str(pred["growth_class"]).upper())

    st.warning(str(pred.get("non_causal_disclaimer", "")))

    hl_attr = pred.get("headline_attributions")
    tr_shap = pred.get("best_tree_shap")
    if isinstance(hl_attr, dict) and isinstance(tr_shap, dict):
        col_l, col_r = st.columns(2)
        with col_l:
            fig_hl = build_grouped_shap_figure(
                hl_attr["grouped_attributions"],
                base_value=float(hl_attr["base_value"]),
                predicted_value=float(hl_attr["predicted_value"]),
                title=f"Headline Model ({hl_attr['model_family']}) Grouped Attributions",
            )
            st.plotly_chart(fig_hl, use_container_width=True)
        with col_r:
            fig_tr = build_grouped_shap_figure(
                tr_shap["grouped_attributions"],
                base_value=float(tr_shap["base_value"]),
                predicted_value=float(tr_shap["predicted_value"]),
                title=f"Best Tree ({tr_shap['model_family']}) Grouped TreeSHAP",
            )
            st.plotly_chart(fig_tr, use_container_width=True)
    elif isinstance(hl_attr, dict):
        fig_hl = build_grouped_shap_figure(
            hl_attr["grouped_attributions"],
            base_value=float(hl_attr["base_value"]),
            predicted_value=float(hl_attr["predicted_value"]),
            title=f"Headline Model ({hl_attr['model_family']}) Grouped Attributions",
        )
        st.plotly_chart(fig_hl, use_container_width=True)

    raw_vals: dict[str, Any] = dict(pred.get("raw_feature_values") or {})
    if raw_vals:
        st.markdown("**Paired Raw Observed Feature Values (Origin Year)**")
        raw_rows = [
            {
                "Feature": k,
                "Observed Value": format_number(v, decimals=3) if v is not None else "N/A",
            }
            for k, v in sorted(raw_vals.items())
        ]
        st.dataframe(raw_rows, use_container_width=True, hide_index=True)

    render_provenance_strip(pred_env.get("provenance") or provenance)
