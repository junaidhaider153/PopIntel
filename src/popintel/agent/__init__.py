"""Evidence-bound AI agent schemas, ledger, auditor, provider, and orchestrator (Phase 4).

Leaf schema and auditor types are exported directly here to avoid circular imports with
``popintel.models`` and ``popintel.services``. Import runtime components directly from
``popintel.agent.tools``, ``popintel.agent.provider``, ``popintel.agent.spike``, or
``popintel.agent.orchestrator``.
"""

from __future__ import annotations

from popintel.agent.auditor import (
    AuditReport,
    AuditViolation,
    audit_grounded_answer,
    build_abstained_answer,
)
from popintel.agent.schemas import (
    AuditStatus,
    EvidenceRef,
    GroundedAnswer,
    MethodologyCitation,
    ObservationType,
    PathContextMetadata,
    ResolvedEvidence,
    ToolEvidenceLedger,
    ToolTraceRecord,
    ToolTraceSummary,
    TraceStatus,
    VerifiedFigure,
)

__all__ = [
    "AuditReport",
    "AuditStatus",
    "AuditViolation",
    "EvidenceRef",
    "GroundedAnswer",
    "MethodologyCitation",
    "ObservationType",
    "PathContextMetadata",
    "ResolvedEvidence",
    "ToolEvidenceLedger",
    "ToolTraceRecord",
    "ToolTraceSummary",
    "TraceStatus",
    "VerifiedFigure",
    "audit_grounded_answer",
    "build_abstained_answer",
]
