"""Deterministic two-stage Numeric Claim Auditor (T5.2 / ADR-020 / AGENT-03 / NFR-03).

Runs unconditionally on every agent output before returning to FastAPI, FastMCP, or UI:
- Stage A (Evidence-bound ``key_figures``): every ``VerifiedFigure`` must resolve via its
  ``EvidenceRef`` (``tool_trace_id`` + ``json_path``) in ``ToolEvidenceLedger`` to the exact
  numeric value (relative tolerance <= 1e-9), with consistent country ISO-3, calendar year(s),
  and ``observation_type`` (hard 2023 cutoff: ``year >= 2024`` can never be observed/estimated).
- Stage B (Precision-aware prose number & year audit): extracts signed/unsigned numbers,
  percentages, magnitude shorthands (K/M/B/T), hyphenated ranges, and 4-digit years from
  ``direct_answer``. Requires exact dual-rounding match (``ROUND_HALF_UP`` or ``ROUND_HALF_EVEN``)
  to the token's printed precision, unless preceded by a configured approximate qualifier.
- Causal phrasing guard: rejects forbidden causal phrases across ``direct_answer``,
  ``assumptions``, and ``limitations``.
- Provenance & projection disclosure check + fail-closed ``build_abstained_answer()`` sanitizer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict

from popintel.agent.schemas import (
    GroundedAnswer,
    ResolvedEvidence,
    ToolEvidenceLedger,
    VerifiedFigure,
)
from popintel.config import AgentConfig, ClaimAuditorConfig, load_agent_config, load_modeling_config

AuditStage = Literal["stage_a", "stage_b", "causal", "provenance"]

_STAGE_A_REL_TOL = 1e-9
_STAGE_A_ABS_TOL = 1e-9

# Fixed, tested dataset/identifier & demographic-unit patterns whose digits are labels, not claims.
_NON_CLAIM_IDENTIFIER_RE = re.compile(
    r"(?:\b(?:"
    r"(?:UN\s+)?WPP\s*2024"
    r"|ISO[\s-]?[23]"
    r"|v\d+(?:\.\d+)*"
    r"|t\d{2}_[a-z0-9_]+"
    r"|PI(?:80|90)"
    r"|API\s*v\d+"
    r"|HDBSCAN|SHAP"
    r"|per\s+(?:100,000|100000|1,000|1000|100)"
    r"|(?:ages?|aged)\s+(?:0[-–]14|15[-–]64)"
    r"|under[\s-]15"
    r"|(?:aged?|ages?|over|older\s+than)\s+65"
    r"|65\s+(?:years?\s+)?and\s+older"
    r")\b"
    r"|\b(?:(?:ages?|aged)\s+)?65\+(?!\d)"
    r"|(?<=\()(?:0[-–]14|15[-–]64)(?=\))"
    r")",
    re.IGNORECASE,
)

# Line-start list enumeration markers such as "1. " or "2) " (tested allow-list).
_LIST_ORDINAL_RE = re.compile(r"(?:^|\n)[ \t]*(\d{1,2})[.)](?=\s)")

# 4-digit year extraction for year_or_range strings and prompt text.
_YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2}|2100)(?!\d)")

# Numeric token pattern in prose. Sign is handled explicitly by inspecting the character before
# the match so hyphenated ranges like "2000-2023" or "15-64" parse as two positive numbers.
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?P<sign>[+-])?"
    r"(?P<digits>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:"
    r"\s*(?P<mag_word>thousand|million|billion|trillion)\b"
    r"|(?P<mag_short>[KMBT])(?![A-Za-z0-9_])"
    r")?"
    r"(?:\s*(?P<pct>%|percent\b|percentage\s+points?\b|pp\b))?",
    re.IGNORECASE,
)

_MAGNITUDE_MULTIPLIERS: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "m": Decimal("1000000"),
    "million": Decimal("1000000"),
    "b": Decimal("1000000000"),
    "billion": Decimal("1000000000"),
    "t": Decimal("1000000000000"),
    "trillion": Decimal("1000000000000"),
}

_PROJECTION_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"project(?:ed|ion|ions)?"
    r"|simulat(?:ed|ion|ions)?"
    r"|scenario(?:s)?"
    r"|forecast(?:ed|s)?"
    r"|un\s+medium"
    r"|counterfactual"
    r")\b",
    re.IGNORECASE,
)

_NON_YEAR_FOLLOWING_UNIT_RE = re.compile(
    r"^\s*(?:persons?|people|births?|deaths?|migrants?|usd|dollars?|km|years?\s+old|million|billion|thousand|%)\b",
    re.IGNORECASE,
)

# Sentence/clause boundary splitter for directional decrease cues (splits on non-decimal '.',
# ';', or '\n' so a decrease verb in an earlier sentence cannot excuse a positive claim later).
_CLAUSE_BOUNDARY_RE = re.compile(r"(?:\.(?!\d)|[;\n])")

_DECREASE_PREFIX_RE = re.compile(
    r"\b(?:"
    r"decreas(?:ed|ing|es|e)?"
    r"|declin(?:ed|ing|es|e)?"
    r"|shrank|shrink(?:ing|s)?"
    r"|fell|fall(?:ing|s)?"
    r"|drop(?:ped|ping|s)?"
    r"|contract(?:ed|ing|ion|s)?"
    r"|reduc(?:ed|ing|tion|es|e)?"
    r"|loss(?:es)?"
    r"|deficit"
    r"|out[\s-]?migration"
    r"|negative(?:\s+(?:change|growth|rate))?"
    r"|down|fewer|less"
    r")\b",
    re.IGNORECASE,
)

_DECREASE_SUFFIX_RE = re.compile(
    r"\b(?:"
    r"decrease|decline|drop|fall|contraction|reduction|loss|deficit"
    r"|below|lower|less|fewer|out[\s-]?migration"
    r")\b",
    re.IGNORECASE,
)

# Fraction/ratio/probability units eligible for % <-> fraction (x100) matching.
_FRACTION_EXACT_UNITS: frozenset[str] = frozenset(
    {
        "fraction",
        "ratio",
        "proportion",
        "probability",
        "prob",
        "share",
        "share_0_1",
        "unitless",
        "unitless_ratio",
        "0-1",
        "0..1",
    }
)
_PERCENT_UNIT_MARKERS: tuple[str, ...] = (
    "%",
    "pct",
    "percent",
    "pp",
    "per_100",
    "per_1000",
    "persons",
    "births",
    "years",
)


class _FrozenAuditorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AuditViolation(_FrozenAuditorModel):
    """Single deterministic violation emitted by the Numeric Claim Auditor."""

    code: str
    stage: AuditStage
    message: str
    offending_token: str | None = None
    expected_value: float | None = None
    trace_id: str | None = None
    json_path: str | None = None


class AuditReport(_FrozenAuditorModel):
    """Structured outcome of running the two-stage Numeric Claim Auditor."""

    passed: bool
    violations: tuple[AuditViolation, ...] = ()
    verified_figures: tuple[VerifiedFigure, ...] = ()
    checked_prose_tokens: int = 0
    unverified_numeric_count: int = 0
    causal_violations: tuple[str, ...] = ()
    provenance_violations: tuple[str, ...] = ()
    summary_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ProseNumericToken:
    raw_text: str
    digits_clean: str
    is_negative: bool
    decimals: int
    multiplier: Decimal
    is_percent: bool
    is_pp: bool
    is_year: bool
    is_approximate: bool
    has_decrease_cue: bool
    start: int
    end: int

    @property
    def printed_decimal(self) -> Decimal:
        sign = "-" if self.is_negative else ""
        return Decimal(f"{sign}{self.digits_clean}")

    @property
    def scaled_float(self) -> float:
        return float(self.printed_decimal * self.multiplier)


def _is_fraction_unit(unit: str) -> bool:
    """Return True iff unit represents a [0, 1] fraction/ratio/probability (never pct/persons)."""
    norm = unit.strip().lower().replace(" ", "_")
    if any(marker in norm for marker in _PERCENT_UNIT_MARKERS):
        return False
    if norm in _FRACTION_EXACT_UNITS:
        return True
    return any(
        kw in norm for kw in ("fraction", "proportion", "probability", "prob_", "_prob", "ratio")
    )


def _extract_years_from_text(text: str) -> tuple[int, ...]:
    """Extract distinct 4-digit calendar years (1900..2100) from text, ignoring dataset names."""
    scrubbed = _NON_CLAIM_IDENTIFIER_RE.sub(lambda m: " " * len(m.group(0)), text)
    years: list[int] = []
    for match in _YEAR_RE.finditer(scrubbed):
        yr = int(match.group(1))
        if yr not in years:
            years.append(yr)
    return tuple(years)


def _is_range_hyphen(text: str, sign_pos: int) -> bool:
    """Return True when a '-' at sign_pos acts as a range separator (e.g., 2000-2023, 15-64)."""
    if sign_pos <= 0 or text[sign_pos] != "-":
        return False
    # Inspect immediately preceding non-space character.
    # For "2000-2023" or "240.5M-250.0M" or "1.2%-2.4%", the preceding char is digit/%/K/M/B/T.
    prev_char = text[sign_pos - 1]
    if prev_char.isdigit() or prev_char == "%":
        return True
    return prev_char in "KMBTkmbt" and sign_pos >= 2 and text[sign_pos - 2].isdigit()


def _has_approximate_qualifier(
    text: str,
    token_start: int,
    qualifiers: tuple[str, ...],
) -> bool:
    """Return True iff a configured approximate qualifier immediately precedes token_start."""
    prefix = text[max(0, token_start - 32) : token_start]
    stripped = prefix.rstrip()
    if not stripped:
        return False
    # Check symbolic qualifiers (e.g. "~" or "≈") immediately before token
    for qual in qualifiers:
        q = qual.strip().lower()
        if not q:
            continue
        if not q.isalpha():
            if stripped.endswith(q):
                return True
            continue
        # Word qualifier: must end at word boundary directly before optional whitespace/currency
        pattern = rf"(?:^|[^A-Za-z0-9_]){re.escape(q)}$"
        if re.search(pattern, stripped.lower()) is not None:
            return True
    return False


def _has_clause_bounded_decrease_cue(text: str, token_start: int, token_end: int) -> bool:
    """Return True iff a negative-direction cue appears in the same clause within [-40, +24]."""
    left_raw = text[max(0, token_start - 40) : token_start]
    right_raw = text[token_end : min(len(text), token_end + 24)]
    left_clause = _CLAUSE_BOUNDARY_RE.split(left_raw)[-1]
    right_clause = _CLAUSE_BOUNDARY_RE.split(right_raw)[0]
    return (
        _DECREASE_PREFIX_RE.search(left_clause) is not None
        or _DECREASE_SUFFIX_RE.search(right_clause) is not None
    )


def _extract_prose_tokens(
    text: str,
    qualifiers: tuple[str, ...],
) -> list[_ProseNumericToken]:
    """Parse numeric tokens and 4-digit years from prose with range- and identifier-safety."""
    # Replace fixed identifier spans (e.g. "UN WPP 2024", "ISO-3") with spaces to preserve offsets.
    scrubbed = _NON_CLAIM_IDENTIFIER_RE.sub(lambda m: " " * len(m.group(0)), text)

    # Identify line-start enumeration ordinals (e.g. "1. ", "2) ") to exclude as structural markers.
    ordinal_spans: set[tuple[int, int]] = set()
    for om in _LIST_ORDINAL_RE.finditer(scrubbed):
        ordinal_spans.add((om.start(1), om.end(1)))

    # Normalize Unicode en-dash / em-dash ranges between numbers to space so second number is +.
    normalized_chars = list(scrubbed)
    for idx, ch in enumerate(normalized_chars):
        if ch in ("\u2013", "\u2014"):  # en-dash, em-dash
            normalized_chars[idx] = " "
    scrubbed = "".join(normalized_chars)

    tokens: list[_ProseNumericToken] = []
    for match in _NUMBER_TOKEN_RE.finditer(scrubbed):
        d_start = match.start("digits")
        d_end = match.end("digits")
        if (d_start, d_end) in ordinal_spans and match.group("sign") is None:
            continue

        raw_sign = match.group("sign")
        token_start = match.start()
        is_negative = False
        if raw_sign == "-":
            if _is_range_hyphen(scrubbed, match.start("sign")):
                # Hyphen is a range delimiter (e.g., 2000-2023), not a negative sign.
                is_negative = False
                token_start = d_start
            else:
                is_negative = True
        elif raw_sign == "+":
            is_negative = False

        digits_raw = match.group("digits")
        digits_clean = digits_raw.replace(",", "")
        decimals = len(digits_clean.split(".", 1)[1]) if "." in digits_clean else 0

        mag_raw = match.group("mag_word") or match.group("mag_short")
        multiplier = _MAGNITUDE_MULTIPLIERS[mag_raw.lower()] if mag_raw else Decimal("1")

        pct_raw = (match.group("pct") or "").strip().lower()
        is_pp = pct_raw in ("pp",) or pct_raw.startswith("percentage point")
        is_percent = pct_raw in ("%", "percent")

        # Determine whether this is a 4-digit calendar year.
        has_commas = "," in digits_raw
        is_year = False
        if (
            not is_negative
            and not has_commas
            and decimals == 0
            and mag_raw is None
            and not is_percent
            and not is_pp
            and len(digits_clean) == 4
        ):
            int_val = int(digits_clean)
            if 1900 <= int_val <= 2100:
                tail = scrubbed[match.end() : match.end() + 24]
                if _NON_YEAR_FOLLOWING_UNIT_RE.match(tail) is None:
                    is_year = True

        is_approx = _has_approximate_qualifier(scrubbed, token_start, qualifiers)
        has_decrease = (
            False
            if (is_negative or is_year)
            else _has_clause_bounded_decrease_cue(scrubbed, token_start, match.end())
        )

        raw_text = scrubbed[token_start : match.end()].strip()
        tokens.append(
            _ProseNumericToken(
                raw_text=raw_text,
                digits_clean=digits_clean,
                is_negative=is_negative,
                decimals=decimals,
                multiplier=multiplier,
                is_percent=is_percent,
                is_pp=is_pp,
                is_year=is_year,
                is_approximate=is_approx,
                has_decrease_cue=has_decrease,
                start=token_start,
                end=match.end(),
            )
        )
    return tokens


def _matches_exact_dual_rounding(token: _ProseNumericToken, ref_value: float) -> bool:
    """Match printed token to ref_value using strict sign + dual ROUND_HALF_UP / ROUND_HALF_EVEN.

    A negative printed token never matches a positive ref_value. An unsigned positive token may
    match ``abs(ref_value)`` for a negative ref_value ONLY when accompanied by a clause-bounded
    negative-direction lexical cue (e.g., "declined by 1.77%").
    """
    if not math.isfinite(ref_value):
        return False

    printed = token.printed_decimal
    if token.is_negative and ref_value > 0.0:
        return False
    effective_ref = ref_value
    if not token.is_negative and printed > Decimal("0") and ref_value < 0.0:
        if not token.has_decrease_cue:
            return False
        effective_ref = abs(ref_value)

    try:
        ref_dec = Decimal(str(effective_ref))
    except InvalidOperation:
        return False

    scaled_ref = ref_dec / token.multiplier
    quant = Decimal("1") if token.decimals == 0 else Decimal(f"1e-{token.decimals}")

    rounded_up = scaled_ref.quantize(quant, rounding=ROUND_HALF_UP)
    rounded_even = scaled_ref.quantize(quant, rounding=ROUND_HALF_EVEN)
    return printed in (rounded_up, rounded_even)


def _matches_approximate(
    token: _ProseNumericToken,
    ref_value: float,
    *,
    tol_rel: float,
    tol_abs: float,
) -> bool:
    """Match an approximately-qualified token with strict sign + configured rel/abs tolerance."""
    if not math.isfinite(ref_value):
        return False
    printed = token.printed_decimal
    if token.is_negative and ref_value > 0.0:
        return False
    effective_ref = ref_value
    if not token.is_negative and printed > Decimal("0") and ref_value < 0.0:
        if not token.has_decrease_cue:
            return False
        effective_ref = abs(ref_value)

    token_val = token.scaled_float
    allowed_err = max(tol_abs, tol_rel * abs(effective_ref))
    return abs(token_val - effective_ref) <= allowed_err


def _match_token_against_candidates(
    token: _ProseNumericToken,
    candidates: list[tuple[float, bool]],
    *,
    cfg: ClaimAuditorConfig,
) -> bool:
    """Check whether token matches any (value, allow_fraction_to_pct) reference candidate."""
    for ref_val, allow_frac_pct in candidates:
        candidate_vals = [ref_val]
        if token.is_percent and allow_frac_pct:
            candidate_vals.append(ref_val * 100.0)

        for val in candidate_vals:
            if cfg.precision_aware_matching:
                if _matches_exact_dual_rounding(token, val):
                    return True
                if token.is_approximate and _matches_approximate(
                    token,
                    val,
                    tol_rel=cfg.numeric_tolerance_rel,
                    tol_abs=cfg.numeric_tolerance_abs,
                ):
                    return True
            else:
                if _matches_approximate(
                    token,
                    val,
                    tol_rel=cfg.numeric_tolerance_rel,
                    tol_abs=cfg.numeric_tolerance_abs,
                ):
                    return True
    return False


def _compile_causal_patterns(phrases: tuple[str, ...]) -> list[tuple[str, re.Pattern[str]]]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for phrase in phrases:
        words = [re.escape(w) for w in phrase.strip().split()]
        if not words:
            continue
        pat = re.compile(r"\b" + r"\s+".join(words) + r"\b", re.IGNORECASE)
        patterns.append((phrase, pat))
    return patterns


def _find_causal_hits(
    text: str,
    compiled: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    hits: list[str] = []
    for phrase, pat in compiled:
        if pat.search(text) is not None and phrase not in hits:
            hits.append(phrase)
    return hits


def _audit_stage_a(
    answer: GroundedAnswer,
    ledger: ToolEvidenceLedger,
    *,
    cutoff_year: int,
    cfg: ClaimAuditorConfig,
) -> tuple[list[VerifiedFigure], list[AuditViolation]]:
    """Stage A (ADR-020): verify every VerifiedFigure against ToolEvidenceLedger."""
    verified: list[VerifiedFigure] = []
    violations: list[AuditViolation] = []

    ledger_trace_ids = set(ledger.trace_ids)
    declared_trace_ids = set(answer.tool_trace_ids)

    # Reject fabricated tool_trace_ids declared on the answer envelope.
    for tid in answer.tool_trace_ids:
        if tid not in ledger_trace_ids:
            violations.append(
                AuditViolation(
                    code="stage_a_trace_id_mismatch",
                    stage="stage_a",
                    message=f"Declared tool_trace_id {tid!r} does not exist in turn ledger.",
                    offending_token=tid,
                    trace_id=tid,
                )
            )

    for fig in answer.key_figures:
        tid = fig.evidence_ref.tool_trace_id
        jpath = fig.evidence_ref.json_path
        fig_failed = False

        if tid not in ledger_trace_ids:
            violations.append(
                AuditViolation(
                    code="stage_a_missing_trace",
                    stage="stage_a",
                    message=(
                        f"Figure {fig.label!r} cites unknown tool_trace_id {tid!r} "
                        f"(path={jpath!r})."
                    ),
                    offending_token=tid,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            continue

        if answer.tool_trace_ids and tid not in declared_trace_ids:
            violations.append(
                AuditViolation(
                    code="stage_a_trace_id_mismatch",
                    stage="stage_a",
                    message=(
                        f"Figure {fig.label!r} references {tid!r}, which is missing from "
                        "answer.tool_trace_ids."
                    ),
                    offending_token=tid,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            fig_failed = True

        try:
            resolved: ResolvedEvidence = ledger.resolve_json_path(tid, jpath)
        except ValueError as exc:
            code = "stage_a_error_trace" if "error trace" in str(exc) else "stage_a_path_error"
            violations.append(
                AuditViolation(
                    code=code,
                    stage="stage_a",
                    message=f"Figure {fig.label!r} failed evidence resolution: {exc}",
                    offending_token=jpath,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            continue
        except (KeyError, IndexError, TypeError) as exc:
            violations.append(
                AuditViolation(
                    code="stage_a_path_error",
                    stage="stage_a",
                    message=f"Figure {fig.label!r} failed evidence resolution: {exc}",
                    offending_token=jpath,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            continue

        # 1. Exact numeric match (<= 1e-9 relative/absolute + strict sign).
        actual = resolved.value
        tol = max(_STAGE_A_ABS_TOL, _STAGE_A_REL_TOL * abs(actual))
        sign_mismatch = (
            (actual > 0.0 and fig.value < 0.0) or (actual < 0.0 and fig.value > 0.0)
        ) and abs(actual) > _STAGE_A_ABS_TOL
        if not math.isfinite(fig.value) or sign_mismatch or abs(fig.value - actual) > tol:
            violations.append(
                AuditViolation(
                    code="stage_a_value_mismatch",
                    stage="stage_a",
                    message=(
                        f"Figure {fig.label!r} claims value={fig.value}, but ledger at "
                        f"{tid}:{jpath} holds {actual}."
                    ),
                    offending_token=str(fig.value),
                    expected_value=actual,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            fig_failed = True

        # 2. Entity binding: ISO-3 country check.
        ctx = resolved.context
        if fig.country_iso3 is not None and ctx.iso3_codes:
            claimed_iso3 = fig.country_iso3.strip().upper()
            if claimed_iso3 not in ctx.iso3_codes:
                violations.append(
                    AuditViolation(
                        code="stage_a_country_mismatch",
                        stage="stage_a",
                        message=(
                            f"Figure {fig.label!r} claims country_iso3={claimed_iso3!r}, "
                            f"but ledger row at {tid}:{jpath} belongs to {ctx.iso3_codes}."
                        ),
                        offending_token=claimed_iso3,
                        trace_id=tid,
                        json_path=jpath,
                    )
                )
                fig_failed = True

        # 3. Entity binding: year / year_range check.
        claimed_years = _extract_years_from_text(fig.year_or_range)
        if cfg.require_year_range_disclosure and ctx.years and not claimed_years:
            violations.append(
                AuditViolation(
                    code="stage_a_year_mismatch",
                    stage="stage_a",
                    message=(
                        f"Figure {fig.label!r} year_or_range={fig.year_or_range!r} contains no "
                        f"parseable 4-digit year (ledger context years={ctx.years})."
                    ),
                    offending_token=fig.year_or_range,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            fig_failed = True
        elif ctx.years and claimed_years:
            ctx_year_set = set(ctx.years)
            if not all(y in ctx_year_set for y in claimed_years):
                violations.append(
                    AuditViolation(
                        code="stage_a_year_mismatch",
                        stage="stage_a",
                        message=(
                            f"Figure {fig.label!r} claims year_or_range={fig.year_or_range!r} "
                            f"({claimed_years}), which disagrees with ledger context years "
                            f"{ctx.years} at {tid}:{jpath}."
                        ),
                        offending_token=fig.year_or_range,
                        trace_id=tid,
                        json_path=jpath,
                    )
                )
                fig_failed = True

        # 4. Epistemic observation_type & hard 2023 cutoff check.
        if any(y > cutoff_year for y in claimed_years) and fig.observation_type in (
            "observed",
            "estimated",
        ):
            violations.append(
                AuditViolation(
                    code="stage_a_projected_mislabeled",
                    stage="stage_a",
                    message=(
                        f"Figure {fig.label!r} covers year > {cutoff_year} ({claimed_years}) "
                        f"but is mislabeled as observation_type={fig.observation_type!r}."
                    ),
                    offending_token=fig.observation_type,
                    trace_id=tid,
                    json_path=jpath,
                )
            )
            fig_failed = True
        elif ctx.observation_types:
            obs_set = set(ctx.observation_types)
            if obs_set <= {"projected", "simulated"} and fig.observation_type in (
                "observed",
                "estimated",
            ):
                violations.append(
                    AuditViolation(
                        code="stage_a_observation_type_mismatch",
                        stage="stage_a",
                        message=(
                            f"Figure {fig.label!r} claims observation_type={fig.observation_type!r}"
                            f" but ledger context is {ctx.observation_types}."
                        ),
                        offending_token=fig.observation_type,
                        trace_id=tid,
                        json_path=jpath,
                    )
                )
                fig_failed = True
            elif obs_set <= {"observed", "estimated"} and fig.observation_type in (
                "projected",
                "simulated",
            ):
                violations.append(
                    AuditViolation(
                        code="stage_a_observation_type_mismatch",
                        stage="stage_a",
                        message=(
                            f"Figure {fig.label!r} claims observation_type={fig.observation_type!r}"
                            f" but ledger context is historical {ctx.observation_types}."
                        ),
                        offending_token=fig.observation_type,
                        trace_id=tid,
                        json_path=jpath,
                    )
                )
                fig_failed = True

        if not fig_failed:
            verified.append(fig)

    return verified, violations


def audit_grounded_answer(
    answer: GroundedAnswer,
    ledger: ToolEvidenceLedger,
    user_question: str,
    *,
    agent_cfg: AgentConfig | None = None,
    hard_observed_cutoff_year: int | None = None,
) -> AuditReport:
    """Run the deterministic two-stage Numeric Claim Auditor on a GroundedAnswer."""
    cfg = (agent_cfg or load_agent_config()).claim_auditor
    cutoff_year = (
        hard_observed_cutoff_year
        if hard_observed_cutoff_year is not None
        else load_modeling_config().temporal_protocol.hard_observed_cutoff_year
    )

    if not cfg.enabled:
        return AuditReport(
            passed=True,
            verified_figures=answer.key_figures,
            summary_notes=("Claim auditor disabled in config.",),
        )

    violations: list[AuditViolation] = []

    # ------------------------------------------------------------------
    # Stage A: Evidence-bound key_figures
    # ------------------------------------------------------------------
    if cfg.evidence_bound_key_figures:
        verified_figures, stage_a_violations = _audit_stage_a(
            answer,
            ledger,
            cutoff_year=cutoff_year,
            cfg=cfg,
        )
        violations.extend(stage_a_violations)
    else:
        verified_figures = list(answer.key_figures)

    # ------------------------------------------------------------------
    # Stage B: Precision-aware prose number & year audit
    # ------------------------------------------------------------------
    prose_tokens = _extract_prose_tokens(answer.direct_answer, cfg.approximate_qualifiers)
    prompt_tokens = _extract_prose_tokens(user_question, cfg.approximate_qualifiers)

    prompt_years: set[int] = {int(t.digits_clean) for t in prompt_tokens if t.is_year}
    ledger_years: frozenset[int] = ledger.collect_all_years()
    allowed_years: frozenset[int] = ledger_years | frozenset(prompt_years)

    # Build candidate numeric pools:
    # 1. Verified figures (eligible for unit-gated fraction <-> % conversion)
    verified_candidates: list[tuple[float, bool]] = [
        (fig.value, _is_fraction_unit(fig.unit)) for fig in verified_figures
    ]
    # 2. Prompt & tool-input numeric echoes (no implicit fraction <-> % scaling)
    echo_candidates: list[tuple[float, bool]] = [
        (val, False) for val in ledger.collect_all_input_numbers()
    ]
    for pt in prompt_tokens:
        if not pt.is_year:
            echo_candidates.append((pt.scaled_float, False))

    all_candidates = verified_candidates + echo_candidates

    unverified_numeric_count = 0
    has_non_echo_numeric_claim = False
    prose_future_years: list[int] = []

    for tok in prose_tokens:
        if tok.is_year:
            yr = int(tok.digits_clean)
            if yr > cutoff_year:
                prose_future_years.append(yr)
            if cfg.year_must_appear_in_ledger_or_prompt and yr not in allowed_years:
                unverified_numeric_count += 1
                violations.append(
                    AuditViolation(
                        code="stage_b_ungrounded_year",
                        stage="stage_b",
                        message=(
                            f"Calendar year {yr} in direct_answer does not appear in turn "
                            "ledger or user question."
                        ),
                        offending_token=tok.raw_text,
                    )
                )
            continue

        # Non-year numeric token: check against verified figures + tool inputs + prompt echoes.
        matched_echo = _match_token_against_candidates(tok, echo_candidates, cfg=cfg)
        matched_verified = _match_token_against_candidates(tok, verified_candidates, cfg=cfg)

        if not (matched_verified or matched_echo):
            # Fallback check against combined list is identical, record violation.
            unverified_numeric_count += 1
            violations.append(
                AuditViolation(
                    code="stage_b_unverified_number",
                    stage="stage_b",
                    message=(
                        f"Numeric token {tok.raw_text!r} in direct_answer does not match any "
                        "verified key_figure, tool input, or prompt number at its printed "
                        "precision."
                    ),
                    offending_token=tok.raw_text,
                )
            )
            has_non_echo_numeric_claim = True
        elif not matched_echo and (
            matched_verified or _match_token_against_candidates(tok, all_candidates, cfg=cfg)
        ):
            has_non_echo_numeric_claim = True

    # ------------------------------------------------------------------
    # Causal phrasing guard (direct_answer + assumptions + limitations)
    # ------------------------------------------------------------------
    compiled_causal = _compile_causal_patterns(cfg.forbid_causal_phrases_without_design)
    causal_violations: list[str] = []

    for field_name, text_val in (
        ("direct_answer", answer.direct_answer),
        *[(f"assumptions[{i}]", a) for i, a in enumerate(answer.assumptions)],
        *[(f"limitations[{i}]", lim) for i, lim in enumerate(answer.limitations)],
    ):
        for phrase in _find_causal_hits(text_val, compiled_causal):
            causal_violations.append(f"{field_name}: {phrase}")
            violations.append(
                AuditViolation(
                    code="causal_phrase_forbidden",
                    stage="causal",
                    message=(
                        f"Forbidden causal phrasing {phrase!r} detected in {field_name}; "
                        "PopIntel reports statistical associations and scenario math, never causal "
                        "proof."
                    ),
                    offending_token=phrase,
                )
            )

    # ------------------------------------------------------------------
    # Provenance & observation_type disclosure checks
    # ------------------------------------------------------------------
    provenance_violations: list[str] = []

    if cfg.require_source_citation and has_non_echo_numeric_claim and not verified_figures:
        msg = (
            "direct_answer states numeric claims without any Stage-A-verified key_figures "
            "citations."
        )
        provenance_violations.append(msg)
        violations.append(
            AuditViolation(
                code="provenance_missing_key_figures",
                stage="provenance",
                message=msg,
            )
        )

    if (
        cfg.require_observation_type_disclosure
        and prose_future_years
        and _PROJECTION_DISCLOSURE_RE.search(answer.direct_answer) is None
    ):
        yrs_str = ", ".join(str(y) for y in sorted(set(prose_future_years)))
        msg = (
            f"direct_answer references post-{cutoff_year} year(s) ({yrs_str}) without "
            "explicitly labeling them as projected or simulated."
        )
        provenance_violations.append(msg)
        violations.append(
            AuditViolation(
                code="provenance_missing_projection_disclosure",
                stage="provenance",
                message=msg,
                offending_token=yrs_str,
            )
        )

    passed = len(violations) == 0 and unverified_numeric_count <= cfg.max_unverified_numeric_claims
    summary_notes = (
        ("All Stage A, Stage B, causal, and provenance checks passed.",)
        if passed
        else tuple(v.message for v in violations)
    )
    return AuditReport(
        passed=passed,
        violations=tuple(violations),
        verified_figures=tuple(verified_figures),
        checked_prose_tokens=len(prose_tokens),
        unverified_numeric_count=unverified_numeric_count,
        causal_violations=tuple(causal_violations),
        provenance_violations=tuple(provenance_violations),
        summary_notes=summary_notes,
    )


def build_abstained_answer(
    ledger: ToolEvidenceLedger,
    report: AuditReport,
    original_answer: GroundedAnswer | None = None,
    *,
    agent_cfg: AgentConfig | None = None,
) -> GroundedAnswer:
    """Fail-closed abstention: strip unverified prose and causal text, keep verified figures."""
    cfg = (agent_cfg or load_agent_config()).claim_auditor
    compiled_causal = _compile_causal_patterns(cfg.forbid_causal_phrases_without_design)

    # Filter out any assumptions or limitations containing forbidden causal phrases so the
    # abstained payload itself passes the causal guard cleanly.
    safe_assumptions: list[str] = []
    safe_limitations: list[str] = []
    extra_notes: list[str] = []

    if original_answer is not None:
        for item in original_answer.assumptions:
            if _find_causal_hits(item, compiled_causal):
                extra_notes.append("Sanitized assumption containing forbidden causal phrasing.")
            else:
                safe_assumptions.append(item)
        for item in original_answer.limitations:
            if _find_causal_hits(item, compiled_causal):
                extra_notes.append("Sanitized limitation containing forbidden causal phrasing.")
            else:
                safe_limitations.append(item)

    if report.verified_figures:
        abstention_prose = (
            "Abstained from free-text synthesis because the draft response failed deterministic "
            "numeric or epistemic verification. Only ledger-verified figures are returned below."
        )
    else:
        abstention_prose = (
            "Abstained from answering because no verified demographic evidence could be confirmed "
            "for the draft claims in the current turn ledger."
        )

    audit_notes = tuple(v.message for v in report.violations) + tuple(extra_notes)
    if not audit_notes:
        audit_notes = ("Abstained by fail-closed policy.",)

    citations = original_answer.methodology_citations if original_answer is not None else ()
    return GroundedAnswer(
        direct_answer=abstention_prose,
        key_figures=report.verified_figures,
        methodology_citations=citations,
        assumptions=tuple(safe_assumptions),
        limitations=tuple(safe_limitations),
        audit_status="abstained",
        audit_notes=audit_notes,
        tool_trace_ids=ledger.trace_ids,
    )
