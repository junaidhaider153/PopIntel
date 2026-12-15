"""Leakage-safe demographic feature engineering and collinearity auditing (T4.1 / FEAT-03)."""

from __future__ import annotations

from popintel.features.builder import (
    CollinearityAuditReport,
    FeaturePanelResult,
    VifFeatureReport,
    build_feature_matrix_from_frames,
    build_ml_feature_panel,
    run_vif_audit,
)

__all__ = [
    "CollinearityAuditReport",
    "FeaturePanelResult",
    "VifFeatureReport",
    "build_feature_matrix_from_frames",
    "build_ml_feature_panel",
    "run_vif_audit",
]
