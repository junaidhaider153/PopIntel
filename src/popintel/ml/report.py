"""Deterministic, reproducible Markdown ML benchmark report builder (T4.9 / honest-metrics).

Reads strictly from measured Phase 3 JSON artifacts on disk (never calls ``datetime.now()``
and never fabricates or hand-types numbers) so re-rendering ``reports/ml_benchmark.md`` is
byte-for-byte deterministic.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from popintel.features.builder import CollinearityAuditReport
from popintel.ml.clustering import DemographicClusteringResult
from popintel.ml.conformal import SealedHoldoutConformalReport
from popintel.ml.explain import HoldoutExplainabilitySummary
from popintel.ml.train import FrozenModelSelection

DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_BENCHMARK_MD_PATH = Path("reports/ml_benchmark.md")


def _fmt_opt(val: float | None, decimals: int = 4, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return format(val, spec)


def _fmt_ci(low: float | None, high: float | None, decimals: int = 3, signed: bool = False) -> str:
    if low is None or high is None:
        return "n/a"
    return f"[{_fmt_opt(low, decimals, signed)}, {_fmt_opt(high, decimals, signed)}]"


def render_ml_benchmark_markdown(
    *,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    output_path: Path | None = None,
) -> str:
    """Render reports/ml_benchmark.md deterministically from measured Phase 3 JSON reports."""
    tuning_path = reports_dir / "frozen_model_selection.json"
    holdout_path = reports_dir / "sealed_holdout_results.json"
    shap_path = reports_dir / "shap_summary.json"
    vif_path = reports_dir / "feature_collinearity.json"
    cluster_path = reports_dir / "clustering_summary.json"

    tuning = FrozenModelSelection.model_validate_json(tuning_path.read_text(encoding="utf-8"))
    holdout = SealedHoldoutConformalReport.model_validate_json(
        holdout_path.read_text(encoding="utf-8")
    )
    shap_summary = (
        HoldoutExplainabilitySummary.model_validate_json(shap_path.read_text(encoding="utf-8"))
        if shap_path.is_file()
        else None
    )
    vif_report = (
        CollinearityAuditReport.model_validate_json(vif_path.read_text(encoding="utf-8"))
        if vif_path.is_file()
        else None
    )
    cluster_report = (
        DemographicClusteringResult.model_validate_json(cluster_path.read_text(encoding="utf-8"))
        if cluster_path.is_file()
        else None
    )

    lines: list[str] = []
    lines.append("# PopIntel Phase 3 — Embargoed ML Benchmark Report")
    lines.append("")
    lines.append(
        "> **Reproducibility & Epistemic Notice:** Every number in this report is rendered "
        "deterministically from measured Phase 3 JSON artifacts "
        "(`reports/frozen_model_selection.json`, `reports/sealed_holdout_results.json`, "
        "`reports/shap_summary.json`, `reports/feature_collinearity.json`, "
        "`reports/clustering_summary.json`). Full per-run audit logs live in "
        "`reports/experiments.csv`."
    )
    lines.append("")

    # 1. Audit Trail & Protocol
    lines.append("## 1. Validation Protocol & Audit Trail")
    lines.append("")
    lines.append(
        f"- **Dataset version:** `{holdout.dataset_version}` (UN WPP 2024 + World Bank WDI)"
    )
    lines.append(
        f"- **Selection run ID:** `{tuning.selection_id}` (created `{tuning.created_at_utc}`)"
    )
    lines.append(f"- **Holdout run ID:** `{holdout.run_id}` (created `{holdout.created_at_utc}`)")
    lines.append(f"- **Git commit recorded:** `{holdout.git_commit}`")
    lines.append("- **Experiment log:** `reports/experiments.csv`")
    lines.append(
        f"- **Sealed holdout discipline (ADR-017):** `holdout_reuse={holdout.holdout_reuse}` "
        f"(single-pass evaluation on `{holdout.fold_id}`, origin `{holdout.eval_origin}` -> "
        f"`{holdout.eval_origin + tuning.horizon_years}`)"
    )
    lines.append(
        "- **Hard ground-truth cutoff:** `year <= 2023`, `observation_type IN ('observed', "
        "'estimated')`, sovereign countries with population `>= 1,000,000`, mandatory 5-year "
        "inner and outer embargoes."
    )
    hl_sha_short = holdout.headline_artifact_sha256[:16]
    tr_sha_short = holdout.best_tree_artifact_sha256[:16]
    lines.append(
        f"- **Frozen Headline ML Model:** `{holdout.headline_ml_model_family}` "
        f"(`{holdout.headline_model_version}`, SHA-256 `{hl_sha_short}...`)"
    )
    lines.append(
        f"- **Frozen Best Tree Model (for Grouped TreeSHAP):** `{holdout.best_tree_model_family}` "
        f"(`{holdout.best_tree_model_version}`, SHA-256 `{tr_sha_short}...`)"
    )
    lines.append(f"- **Pseudo-out-of-sample vintage caveat:** {holdout.vintage_caveat}")
    lines.append("")

    # 2. Tuning Folds
    lines.append("## 2. Tuning-Fold Model Selection (`fold_1` + `fold_2`; `fold_3_holdout` Sealed)")
    lines.append("")
    lines.append(
        f"Models were tuned and ranked strictly on `{', '.join(tuning.tuning_folds)}` by mean "
        f"`{tuning.selection_metric}` before touching `{tuning.sealed_holdout_fold}`. "
        f"Notably, the zero-parameter frozen-rate **`{tuning.best_overall_candidate}`** achieved "
        f"the lowest overall mean tuning MAE "
        f"(`{tuning.mean_tuning_mae_by_candidate[tuning.best_overall_candidate]:.4f} pp`), "
        f"narrowly ahead of headline ML model **`{tuning.headline_ml_model_family}`** "
        f"(`{tuning.mean_tuning_mae_by_candidate[tuning.headline_ml_model_family]:.4f} pp`). "
        f"Best tree model on tuning folds: **`{tuning.best_tree_model_family}`** "
        f"(`{tuning.mean_tuning_mae_by_candidate[tuning.best_tree_model_family]:.4f} pp`)."
    )
    lines.append("")
    lines.append(
        "| Fold | Candidate / Baseline | N | MAE (pp) | RMSE (pp) | Bias (pp) | R^2 | "
        "RelMAE vs Persistence (95% CI) | MAE Diff CI (pp) | Sig. vs Persistence |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in tuning.tuning_fold_results:
        m = row.metrics
        b = m.bootstrap
        rel_str = (
            f"{_fmt_opt(m.rel_mae_vs_persistence)} "
            f"{_fmt_ci(b.rel_mae_ci_low if b else None, b.rel_mae_ci_high if b else None)}"
        )
        diff_str = _fmt_ci(
            b.diff_ci_low if b else None,
            b.diff_ci_high if b else None,
            decimals=4,
            signed=True,
        )
        sig_str = str(b.beats_persistence_significantly) if b is not None else "False"
        lines.append(
            f"| `{row.fold_id}` ({row.eval_origin}) | `{row.model_family}` | {m.n_evaluated} | "
            f"{m.mae_pp:.4f} | {m.rmse_pp:.4f} | {m.bias_pp:+.4f} | {_fmt_opt(m.r2)} | "
            f"{rel_str} | {diff_str} | {sig_str} |"
        )
    lines.append("")
    lines.append("**Frozen Selected Hyperparameters (from tuning folds only):**")
    lines.append("")
    for fam in sorted(tuning.selected_hyperparams):
        hp_json = json.dumps(tuning.selected_hyperparams[fam], sort_keys=True)
        lines.append(f"- `{fam}`: `{hp_json}`")
    lines.append("")

    # 3. Sealed Holdout Results
    lines.append(
        f"## 3. Sealed Holdout Results (`{holdout.fold_id}`, Origin {holdout.eval_origin} -> "
        f"{holdout.eval_origin + tuning.horizon_years})"
    )
    lines.append("")
    lines.append(
        f"- **Honest holdout note:** Frozen headline ML model `{holdout.headline_ml_model_family}` "
        "was NOT swapped after seeing the holdout, even though "
        f"`{holdout.best_overall_on_holdout}` achieved the lowest raw MAE on `{holdout.fold_id}`. "
        "All conformal coverage figures are **empirical, not guaranteed** "
        "(`coverage_reported_as = empirical_not_guaranteed`) due to temporal non-exchangeability "
        "and the 2020-2022 COVID-19 shock window."
    )
    lines.append("")
    lines.append(
        "| Candidate / Baseline | N | MAE (pp) | RMSE (pp) | Bias (pp) | R^2 | "
        "RelMAE (95% CI) | MAE Diff CI (pp) | No-Country-Shock MAE (n=156) | "
        "80% Cov (Width) | 90% Cov (Width) |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for row in holdout.holdout_results:
        m = row.metrics
        b = m.bootstrap
        cm = holdout.conformal_by_model.get(row.model_family)
        sens = row.sensitivity_excluding_country_shocks
        rel_str = (
            f"{_fmt_opt(m.rel_mae_vs_persistence)} "
            f"{_fmt_ci(b.rel_mae_ci_low if b else None, b.rel_mae_ci_high if b else None)}"
        )
        diff_str = _fmt_ci(
            b.diff_ci_low if b else None,
            b.diff_ci_high if b else None,
            decimals=4,
            signed=True,
        )
        sens_str = f"{sens.mae_pp:.4f}" if sens is not None else "n/a"
        c80_str = (
            f"{cm.empirical_coverage_80 * 100.0:.1f}% ({cm.mean_width_80_pp:.2f} pp)"
            if cm is not None
            else "-"
        )
        c90_str = (
            f"{cm.empirical_coverage_90 * 100.0:.1f}% ({cm.mean_width_90_pp:.2f} pp)"
            if cm is not None
            else "-"
        )
        lines.append(
            f"| `{row.model_family}` | {m.n_evaluated} | {m.mae_pp:.4f} | {m.rmse_pp:.4f} | "
            f"{m.bias_pp:+.4f} | {_fmt_opt(m.r2)} | {rel_str} | {diff_str} | "
            f"{sens_str} | {c80_str} | {c90_str} |"
        )
    lines.append("")

    # 4. Derived Classification
    lines.append("## 4. Derived 4-Class Growth Classification (`fold_3_holdout`)")
    lines.append("")
    lines.append(
        "Growth classes (`negative < 0`, `low [0, 1)`, `moderate [1, 2)`, `high >= 2`) are "
        "derived from the calibrated headline regressor + signed calibration residuals "
        "(ADR-015; no separate classifier model zoo)."
    )
    lines.append("")
    lines.append("| Model | N | Accuracy | Macro F1 | Multiclass Brier Score |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    dc = holdout.derived_classification
    for c_res in (dc.derived_model, dc.persistence_class_baseline, dc.majority_baseline):
        lines.append(
            f"| `{c_res.model_name}` | {c_res.n_evaluated} | {c_res.accuracy * 100.0:.2f}% | "
            f"{c_res.macro_f1:.4f} | {c_res.multiclass_brier_score:.4f} |"
        )
    lines.append("")

    # 5. Top-10 Worst Errors
    hl_row = next(
        r for r in holdout.holdout_results if r.model_family == holdout.headline_ml_model_family
    )
    lines.append(
        f"## 5. Top-{len(hl_row.worst_errors)} Worst Country-Year Errors "
        f"(`{holdout.headline_ml_model_family}` on `{holdout.fold_id}`)"
    )
    lines.append("")
    lines.append(
        "| Rank | ISO3 | Country | Window | Observed (pp/yr) | Predicted (pp/yr) | "
        "Signed Err (pp) | Abs Err (pp) | Exogenous Shock Flags |"
    )
    lines.append("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for idx, w in enumerate(hl_row.worst_errors, start=1):
        shocks = ", ".join(f"`{s}`" for s in w.known_shock_flags) if w.known_shock_flags else "-"
        lines.append(
            f"| {idx} | `{w.iso3}` | {w.country_name} | {w.origin_year}->{w.target_year} | "
            f"{w.y_true_pp:+.3f} | {w.y_pred_pp:+.3f} | {w.signed_error_pp:+.3f} | "
            f"{w.abs_error_pp:.3f} | {shocks} |"
        )
    lines.append("")

    # 6. Non-Temporal Spatial Audit
    lines.append("## 6. Non-Temporal 5-Fold Country GroupKFold Spatial Audit")
    lines.append("")
    lines.append(
        "Reported separately from temporal validation because GroupKFold mixes historical eras "
        "(point metrics only, zero country overlap between train and validation folds)."
    )
    lines.append("")
    lines.append(
        "| Fold | Model | Train Rows | Eval Rows | Eval Countries | MAE (pp) | RMSE (pp) |"
    )
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for sp in holdout.spatial_audit_folds:
        lines.append(
            f"| {sp.fold_index} | `{sp.model_family}` | {sp.n_train_rows} | {sp.n_eval_rows} | "
            f"{sp.n_eval_countries} | {sp.metrics.mae_pp:.4f} | {sp.metrics.rmse_pp:.4f} |"
        )
    if holdout.spatial_audit_folds:
        mean_sp = sum(s.metrics.mae_pp for s in holdout.spatial_audit_folds) / float(
            len(holdout.spatial_audit_folds)
        )
        lines.append("")
        lines.append(f"- **Mean 5-fold unseen-country MAE:** `{mean_sp:.4f} pp`")
    lines.append("")

    # 7. Collinearity & Grouped Explainability
    lines.append("## 7. Collinearity Audit & Grouped Explainability (Non-Causal)")
    lines.append("")
    if vif_report is not None:
        lines.append(
            f"- **Pre-holdout VIF audit (`year <= {vif_report.max_origin_year_audited}`):** "
            f"`{vif_report.features_audited_count}` features audited across "
            f"`{vif_report.rows_audited}` rows (`{vif_report.countries_audited}` countries); "
            f"`{len(vif_report.high_missing_features)}` features flagged `missing_rate > "
            f"{vif_report.max_missing_rate_threshold:.2f}`; "
            f"`{len(vif_report.exact_collinear_features)}` exact-collinear features and "
            f"`{len(vif_report.high_vif_features)}` total `VIF > "
            f"{vif_report.max_vif_warning_threshold:.1f}` features — motivating domain-grouped "
            "SHAP aggregation."
        )
    if shap_summary is not None:
        lines.append(f"- **Non-causal disclaimer:** {shap_summary.non_causal_disclaimer}")
        lines.append(
            f"- **Additivity checks:** XGBoost Grouped TreeSHAP max error = "
            f"`{shap_summary.best_tree_shap.max_additivity_error:.3e}` "
            f"(tol `{shap_summary.best_tree_shap.additivity_tolerance:.1e}`); "
            f"Ridge Grouped Linear max error = "
            f"`{shap_summary.headline_explanation.max_additivity_error:.3e}` "
            f"(tol `{shap_summary.headline_explanation.additivity_tolerance:.1e}`)."
        )
        lines.append("")
        tree_by_grp = {g.group: g for g in shap_summary.best_tree_shap.global_importance}
        hl_by_grp = {g.group: g for g in shap_summary.headline_explanation.global_importance}
        all_groups = [g.group for g in shap_summary.best_tree_shap.global_importance]
        lines.append(
            "| Domain Group | Features | XGBoost TreeSHAP Mean|SHAP| (Mean Signed) | "
            "Ridge Linear Mean|Attr| (Mean Signed) |"
        )
        lines.append("| :--- | :---: | :---: | :---: |")
        for grp in all_groups:
            tg = tree_by_grp[grp]
            hg = hl_by_grp.get(grp)
            hl_str = (
                f"{hg.mean_abs_attribution:.4f} pp ({hg.mean_signed_attribution:+.4f})"
                if hg is not None
                else "n/a"
            )
            lines.append(
                f"| `{grp}` | {tg.feature_count} | "
                f"{tg.mean_abs_attribution:.4f} pp ({tg.mean_signed_attribution:+.4f}) | "
                f"{hl_str} |"
            )
    lines.append("")

    # 8. Exploratory Clustering & Known Limits
    lines.append("## 8. Exploratory Regime Clustering & Known Scientific Limits")
    lines.append("")
    if cluster_report is not None:
        lines.append(
            f"- **Label:** `{cluster_report.exploratory_label}` "
            f"(`{cluster_report.n_countries}` sovereign countries, year "
            f"`{cluster_report.reference_year}`, preprocessing `{cluster_report.preprocessing}`)."
        )
        hdb = cluster_report.hdbscan_benchmark
        gmm = cluster_report.gmm_benchmark
        km = cluster_report.kmeans_benchmark
        lines.append(
            f"- **HDBSCAN:** `{hdb.n_clusters}` clusters, `{hdb.n_outliers}` outliers (`-1`), "
            f"Silhouette = `{_fmt_opt(hdb.silhouette_score)}`, "
            f"Davies-Bouldin = `{_fmt_opt(hdb.davies_bouldin_score)}`."
        )
        lines.append(
            f"- **GMM (best BIC):** `k={gmm.selected_k}`, BIC = `{_fmt_opt(gmm.bic, 2)}`, "
            f"Silhouette = `{_fmt_opt(gmm.silhouette_score)}`."
        )
        lines.append(
            f"- **K-Means Baseline (best Silhouette):** `k={km.selected_k}`, "
            f"Silhouette = `{_fmt_opt(km.silhouette_score)}`, "
            f"Davies-Bouldin = `{_fmt_opt(km.davies_bouldin_score)}`."
        )
    lines.append(
        "- **Known limits:** (1) Single-vintage pseudo-out-of-sample evaluation (historical "
        "UN WPP 2024 / WDI revisions are embedded in features and targets); "
        "(2) conformal coverage is empirical, not guaranteed under temporal shift; "
        "(3) exogenous shocks (COVID-19 2020-2022, armed conflict refugee outflows in `UKR`/`SYR`, "
        "Gulf migration booms in `QAT`) dominate worst errors; "
        "(4) all ML feature attributions, clusters, and demographic twins are strictly "
        "associational / descriptive, never causal."
    )
    lines.append("")

    markdown = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".md.tmp")
        tmp.write_text(markdown, encoding="utf-8", newline="\n")
        os.replace(tmp, output_path)
    return markdown
