"""Strict Pydantic v2 agent output schemas and immutable ToolEvidenceLedger (T5.1 / ADR-020).

Matches ``docs/AI_AGENT_ARCHITECTURE.md`` §4–§5:
- ``EvidenceRef``, ``VerifiedFigure``, ``MethodologyCitation``, ``GroundedAnswer``.
- ``ToolEvidenceLedger`` stores deep-copied canonical Envelope payloads
  (``{"data": ..., "provenance": ...}``) or typed error records (``status="error"``) under
  sequential ``tool_trace_id``s.
- ``resolve_json_path()`` forbids negative list indices, rejects ``bool`` as numeric, refuses to
  resolve figures from error traces, and extracts enclosing country/year context metadata so
  Stage A of the Numeric Claim Auditor (T5.2) catches right-number/wrong-entity hallucinations.
"""

from __future__ import annotations

import copy
import math
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ObservationType = Literal["observed", "estimated", "projected", "derived", "simulated"]
AuditStatus = Literal["verified", "repaired_verified", "abstained"]
TraceStatus = Literal["ok", "error"]

_SEGMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(-?\d+)\])?$")


class _FrozenAgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceRef(_FrozenAgentModel):
    """Exact pointer binding a VerifiedFigure to one value in the current turn's ledger."""

    tool_trace_id: str = Field(min_length=1)
    json_path: str = Field(min_length=1)


class VerifiedFigure(_FrozenAgentModel):
    """Single evidence-bound numeric claim exposed in GroundedAnswer.key_figures."""

    label: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    country_iso3: str | None = None
    year_or_range: str = Field(min_length=1)
    observation_type: ObservationType
    source_id: str = Field(min_length=1)
    evidence_ref: EvidenceRef


class MethodologyCitation(_FrozenAgentModel):
    """Source citation returned by hybrid methodology RAG (never a source of numbers)."""

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    page_number: int | None = None
    excerpt: str = Field(min_length=1)


class GroundedAnswer(_FrozenAgentModel):
    """Canonical structured output contract for PydanticAI 2.x (Agent(..., output_type=...))."""

    direct_answer: str
    key_figures: tuple[VerifiedFigure, ...] = ()
    methodology_citations: tuple[MethodologyCitation, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    audit_status: AuditStatus = "verified"
    audit_notes: tuple[str, ...] = ()
    tool_trace_ids: tuple[str, ...] = ()


class PathContextMetadata(_FrozenAgentModel):
    """Enclosing entity/temporal/provenance context discovered along a resolved JSON path."""

    tool_trace_id: str
    tool_name: str
    json_path: str
    iso3_codes: tuple[str, ...] = ()
    years: tuple[int, ...] = ()
    observation_types: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()


class ResolvedEvidence(_FrozenAgentModel):
    """Result of resolving an EvidenceRef against ToolEvidenceLedger."""

    value: float
    context: PathContextMetadata


class ToolTraceRecord(_FrozenAgentModel):
    """Single immutable tool execution entry inside ToolEvidenceLedger."""

    tool_trace_id: str
    tool_name: str
    status: TraceStatus
    arguments: dict[str, Any]
    payload: dict[str, Any]
    error_code: str | None = None
    error_message: str | None = None
    recorded_at_utc: str


class ToolTraceSummary(_FrozenAgentModel):
    """Sanitized summary of one tool call recorded in the turn ledger."""

    tool_trace_id: str
    tool_name: str
    status: TraceStatus
    arguments: dict[str, Any]
    error_code: str | None = None


def _parse_path_tokens(json_path: str) -> list[tuple[str, int | None]]:
    """Parse dotted/indexed JSON path (e.g. 'data.entries[0].pop_end') disallowing negative idx."""
    cleaned = json_path.strip()
    if cleaned.startswith("$."):
        cleaned = cleaned[2:]
    if not cleaned:
        raise ValueError("json_path must be non-empty.")

    tokens: list[tuple[str, int | None]] = []
    for part in cleaned.split("."):
        match = _SEGMENT_RE.match(part)
        if match is None:
            raise ValueError(f"Invalid JSON path segment {part!r} in {json_path!r}.")
        field_name = match.group(1)
        idx_raw = match.group(2)
        idx_val: int | None = None
        if idx_raw is not None:
            idx_val = int(idx_raw)
            if idx_val < 0:
                raise ValueError(
                    f"Negative list index [{idx_val}] is forbidden in evidence json_path "
                    f"{json_path!r}."
                )
        tokens.append((field_name, idx_val))
    return tokens


def _collect_dict_context(
    obj: dict[str, Any],
    *,
    iso3_out: list[str],
    years_out: list[int],
    obs_out: list[str],
    sources_out: list[str],
) -> None:
    """Extract ISO-3, year, observation_type, and source metadata from a dict node."""
    for key in ("iso3", "target_iso3", "twin_iso3", "left_iso3", "right_iso3"):
        val = obj.get(key)
        if isinstance(val, str) and len(val.strip()) == 3:
            code = val.strip().upper()
            if code not in iso3_out:
                iso3_out.append(code)

    for key in (
        "year",
        "origin_year",
        "target_year",
        "start_year",
        "end_year",
        "min_year",
        "max_year",
        "reference_year",
        "window_start",
        "window_end",
        "outcome_start_year",
        "outcome_end_year",
        "eval_origin",
        "train_origin_end",
    ):
        val = obj.get(key)
        if (
            isinstance(val, int)
            and not isinstance(val, bool)
            and 1900 <= val <= 2150
            and val not in years_out
        ):
            years_out.append(val)

    for range_key in ("year_range", "target_window"):
        rng = obj.get(range_key)
        if isinstance(rng, (list, tuple)):
            for item in rng:
                if (
                    isinstance(item, int)
                    and not isinstance(item, bool)
                    and 1900 <= item <= 2150
                    and item not in years_out
                ):
                    years_out.append(item)

    for obs_key in ("observation_type", "start_observation_type", "end_observation_type"):
        val = obj.get(obs_key)
        if isinstance(val, str) and val and val not in obs_out:
            obs_out.append(val)
    obs_list = obj.get("observation_types")
    if isinstance(obs_list, (list, tuple)):
        for item in obs_list:
            if isinstance(item, str) and item and item not in obs_out:
                obs_out.append(item)

    src_single = obj.get("source_id")
    if isinstance(src_single, str) and src_single and src_single not in sources_out:
        sources_out.append(src_single)
    src_list = obj.get("source_ids")
    if isinstance(src_list, (list, tuple)):
        for item in src_list:
            if isinstance(item, str) and item and item not in sources_out:
                sources_out.append(item)


class ToolEvidenceLedger:
    """Append-only, mutation-safe per-turn evidence ledger for Numeric Claim Auditing."""

    def __init__(self) -> None:
        self._records: list[ToolTraceRecord] = []
        self._by_id: dict[str, ToolTraceRecord] = {}

    def _next_trace_id(self, tool_name: str) -> str:
        seq = len(self._records) + 1
        return f"t{seq:02d}_{tool_name}"

    def record_success(
        self,
        tool_name: str,
        *,
        arguments: dict[str, Any],
        payload: dict[str, Any],
    ) -> str:
        """Record a successful canonical Envelope payload ({data, provenance}) immutably."""
        if "data" not in payload or "provenance" not in payload:
            raise ValueError(
                f"Successful ledger payload for {tool_name!r} must contain canonical "
                "'data' and 'provenance' keys."
            )
        trace_id = self._next_trace_id(tool_name)
        rec = ToolTraceRecord(
            tool_trace_id=trace_id,
            tool_name=tool_name,
            status="ok",
            arguments=copy.deepcopy(arguments),
            payload=copy.deepcopy(payload),
            recorded_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        self._records.append(rec)
        self._by_id[trace_id] = rec
        return trace_id

    def record_error(
        self,
        tool_name: str,
        *,
        arguments: dict[str, Any],
        error_code: str,
        error_message: str,
        details: dict[str, Any] | None = None,
    ) -> str:
        """Record a typed domain error without corrupting prior valid evidence traces."""
        trace_id = self._next_trace_id(tool_name)
        err_payload: dict[str, Any] = {
            "error": {
                "code": error_code,
                "message": error_message,
                "details": copy.deepcopy(details) if details is not None else {},
            }
        }
        rec = ToolTraceRecord(
            tool_trace_id=trace_id,
            tool_name=tool_name,
            status="error",
            arguments=copy.deepcopy(arguments),
            payload=err_payload,
            error_code=error_code,
            error_message=error_message,
            recorded_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        self._records.append(rec)
        self._by_id[trace_id] = rec
        return trace_id

    @property
    def trace_ids(self) -> tuple[str, ...]:
        return tuple(r.tool_trace_id for r in self._records)

    @property
    def records(self) -> tuple[ToolTraceRecord, ...]:
        """Return deep-copied immutable snapshots so callers cannot mutate ledger payloads."""
        return tuple(copy.deepcopy(r) for r in self._records)

    def get_record(self, tool_trace_id: str) -> ToolTraceRecord:
        rec = self._by_id.get(tool_trace_id)
        if rec is None:
            raise KeyError(f"Unknown tool_trace_id: {tool_trace_id!r}")
        return copy.deepcopy(rec)

    def resolve_raw_path(
        self, tool_trace_id: str, json_path: str
    ) -> tuple[Any, PathContextMetadata]:
        """Traverse a canonical path inside a successful trace and return (value, context)."""
        rec = self._by_id.get(tool_trace_id)
        if rec is None:
            raise KeyError(f"Unknown tool_trace_id: {tool_trace_id!r}")
        if rec.status != "ok":
            raise ValueError(
                f"Cannot resolve evidence from error trace {tool_trace_id!r} "
                f"(error_code={rec.error_code!r})."
            )

        tokens = _parse_path_tokens(json_path)
        current: Any = rec.payload

        iso3_stack: list[str] = []
        years_stack: list[int] = []
        obs_stack: list[str] = []
        sources_stack: list[str] = []

        # Always capture top-level provenance metadata first
        prov = rec.payload.get("provenance")
        if isinstance(prov, dict):
            _collect_dict_context(
                prov,
                iso3_out=iso3_stack,
                years_out=years_stack,
                obs_out=obs_stack,
                sources_out=sources_stack,
            )

        # Track most specific enclosing row metadata as we descend
        inner_iso3: list[str] = []
        inner_years: list[int] = []
        inner_obs: list[str] = []
        inner_sources: list[str] = []

        for field_name, list_idx in tokens:
            if not isinstance(current, dict) or field_name not in current:
                raise KeyError(
                    f"Path segment {field_name!r} not found in {tool_trace_id!r} "
                    f"(json_path={json_path!r})."
                )
            current = current[field_name]
            if isinstance(current, dict):
                row_iso: list[str] = []
                row_yr: list[int] = []
                row_obs: list[str] = []
                row_src: list[str] = []
                _collect_dict_context(
                    current,
                    iso3_out=row_iso,
                    years_out=row_yr,
                    obs_out=row_obs,
                    sources_out=row_src,
                )
                if row_iso:
                    inner_iso3 = row_iso
                if row_yr:
                    inner_years = row_yr
                if row_obs:
                    inner_obs = row_obs
                if row_src:
                    inner_sources = row_src

            if list_idx is not None:
                if not isinstance(current, (list, tuple)):
                    raise KeyError(
                        f"Expected list at {field_name!r} for index [{list_idx}] in {json_path!r}."
                    )
                if list_idx >= len(current):
                    raise IndexError(
                        f"List index [{list_idx}] out of range (len={len(current)}) "
                        f"for {field_name!r} in {json_path!r}."
                    )
                current = current[list_idx]
                if isinstance(current, dict):
                    row_iso = []
                    row_yr = []
                    row_obs = []
                    row_src = []
                    _collect_dict_context(
                        current,
                        iso3_out=row_iso,
                        years_out=row_yr,
                        obs_out=row_obs,
                        sources_out=row_src,
                    )
                    if row_iso:
                        inner_iso3 = row_iso
                    if row_yr:
                        inner_years = row_yr
                    if row_obs:
                        inner_obs = row_obs
                    if row_src:
                        inner_sources = row_src

        ctx = PathContextMetadata(
            tool_trace_id=rec.tool_trace_id,
            tool_name=rec.tool_name,
            json_path=json_path,
            iso3_codes=tuple(inner_iso3 or iso3_stack),
            years=tuple(inner_years or years_stack),
            observation_types=tuple(inner_obs or obs_stack),
            source_ids=tuple(inner_sources or sources_stack),
        )
        return copy.deepcopy(current), ctx

    def resolve_json_path(self, tool_trace_id: str, json_path: str) -> ResolvedEvidence:
        """Resolve a strictly numeric (finite, non-bool) value + context for Stage A auditing."""
        raw_val, ctx = self.resolve_raw_path(tool_trace_id, json_path)
        if isinstance(raw_val, bool):
            raise TypeError(
                f"Resolved value at {tool_trace_id}:{json_path} is a bool ({raw_val!r}), "
                "which is forbidden as a numeric evidence value."
            )
        if not isinstance(raw_val, (int, float)):
            raise TypeError(
                f"Resolved value at {tool_trace_id}:{json_path} has non-numeric type "
                f"{type(raw_val).__name__}."
            )
        fval = float(raw_val)
        if not math.isfinite(fval):
            raise ValueError(
                f"Resolved numeric value at {tool_trace_id}:{json_path} is non-finite."
            )
        return ResolvedEvidence(value=fval, context=ctx)

    def collect_all_input_numbers(self) -> tuple[float, ...]:
        """Collect numeric tool-call input arguments (allowed in Stage B prose matching)."""
        nums: list[float] = []
        for rec in self._records:
            for val in rec.arguments.values():
                if isinstance(val, bool):
                    continue
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    nums.append(float(val))
        return tuple(nums)

    def collect_all_years(self) -> frozenset[int]:
        """Collect all 4-digit calendar years present in recorded tool arguments and payloads."""
        years: set[int] = set()

        def _walk(obj: Any) -> None:
            if isinstance(obj, bool):
                return
            if isinstance(obj, int) and 1900 <= obj <= 2150:
                years.add(obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _walk(item)

        for rec in self._records:
            _walk(rec.arguments)
            if rec.status == "ok":
                _walk(rec.payload)
        return frozenset(years)
