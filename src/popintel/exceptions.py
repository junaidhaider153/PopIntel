"""Typed domain exceptions mapped to stable API and MCP error codes."""

from __future__ import annotations


class PopIntelError(Exception):
    """Base exception for all PopIntel domain errors."""

    error_code: str = "popintel_error"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InputOutOfBoundsError(PopIntelError):
    error_code = "input_out_of_bounds"


class NotReadyError(PopIntelError):
    error_code = "not_ready"


class UnknownCountryCodeError(PopIntelError):
    error_code = "unknown_country_code"


class UnknownIndicatorError(PopIntelError):
    error_code = "unknown_indicator"


class InvalidYearRangeError(PopIntelError):
    error_code = "invalid_year_range"


class ProjectedDataForbiddenError(PopIntelError):
    error_code = "projected_data_forbidden"


class LeakageViolationError(PopIntelError):
    error_code = "leakage_violation"


class InsufficientDataError(PopIntelError):
    error_code = "insufficient_data"


class ClaimAuditFailedError(PopIntelError):
    error_code = "claim_audit_failed"


class LLMUnavailableError(PopIntelError):
    error_code = "llm_unavailable"


class ReadOnlyStoreError(PopIntelError):
    error_code = "read_only_store"


class ModelArtifactInvalidError(PopIntelError, ValueError):
    error_code = "model_artifact_invalid"
