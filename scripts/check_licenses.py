"""PEP 639 + legacy dependency licence auditor for PopIntel (NFR-09).

Inspects ``License-Expression`` (PEP 639 / Core Metadata 2.4), legacy ``License`` headers,
and ``License ::`` Trove classifiers across all installed distributions. Distinguishes
permissive SPDX ``OR`` dual-licenses (e.g., ``Apache-2.0 OR GPL-2.0-only``) from mandatory
copyleft (``AGPL``, ``GPL``, ``SSPL``) or non-commercial/proprietary terms.

Run: python scripts/check_licenses.py
"""

from __future__ import annotations

import importlib.metadata as im
import re
import sys

BANNED_DISTRIBUTIONS: frozenset[str] = frozenset({"pymupdf", "fitz", "mlflow"})

_RESTRICTIVE_SPDX_RE = re.compile(
    r"\b(?:agpl|gpl|sspl|eupl|cc-by-nc|non-commercial|noncommercial|proprietary)\b"
    r"|gnu\s+(?:affero\s+)?general\s+public\s+license",
    re.IGNORECASE,
)
_PERMISSIVE_MARKER_RE = re.compile(
    r"\b(?:mit|bsd|apache|isc|mpl|psf|python|unlicense|0bsd|cc0|zlib|artistic|public\s+domain)\b",
    re.IGNORECASE,
)


def _split_top_level_or(expr: str) -> list[str]:
    """Split an SPDX License-Expression on top-level ``OR`` operators (respecting parentheses)."""
    cleaned = expr.strip()
    while cleaned.startswith("(") and cleaned.endswith(")"):
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(cleaned):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(cleaned) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            cleaned = cleaned[1:-1].strip()
        else:
            break

    branches: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and cleaned[i : i + 4].upper() == " OR ":
            branches.append(cleaned[start:i].strip())
            i += 4
            start = i
            continue
        i += 1
    branches.append(cleaned[start:].strip())
    return [b for b in branches if b]


def _is_restrictive_spdx_expression(expr: str) -> bool:
    """Return True iff EVERY disjunctive branch of an SPDX expression requires restrictive terms."""
    branches = _split_top_level_or(expr)
    if not branches:
        return False
    # In an SPDX `A OR B` expression, the user may elect any single branch.
    # It is acceptable if at least one branch has ZERO restrictive terms.
    return all(_RESTRICTIVE_SPDX_RE.search(branch) is not None for branch in branches)


def evaluate_distribution_license(
    name: str,
    *,
    license_expression: str | None,
    legacy_license: str | None,
    classifiers: list[str],
) -> str | None:
    """Return a violation reason string if the distribution violates NFR-09, else None."""
    norm_name = name.strip().lower().replace("_", "-")
    if norm_name in BANNED_DISTRIBUTIONS:
        return f"banned distribution {name!r} (NFR-09 / ADR-021)"

    expr = (license_expression or "").strip()
    if expr:
        if _is_restrictive_spdx_expression(expr):
            return f"restrictive PEP 639 License-Expression: {expr!r}"
        return None

    lic_classifiers = [c for c in classifiers if c.startswith("License ::")]
    if lic_classifiers:
        restrictive_cls = [c for c in lic_classifiers if _RESTRICTIVE_SPDX_RE.search(c)]
        permissive_cls = [
            c
            for c in lic_classifiers
            if _PERMISSIVE_MARKER_RE.search(c) and not _RESTRICTIVE_SPDX_RE.search(c)
        ]
        if restrictive_cls and not permissive_cls:
            return f"restrictive Trove license classifiers: {restrictive_cls}"
        if permissive_cls:
            return None

    raw_lic = (legacy_license or "").strip()
    if raw_lic:
        first_line = raw_lic.splitlines()[0].strip()
        if _RESTRICTIVE_SPDX_RE.search(first_line):
            has_permissive_or = bool(
                _PERMISSIVE_MARKER_RE.search(first_line)
                and re.search(r"\b(?:or|dual)\b|/", first_line, re.IGNORECASE)
            )
            if not has_permissive_or:
                return f"restrictive legacy License metadata: {first_line[:120]!r}"

    return None


def audit_installed_distributions() -> tuple[int, list[str]]:
    """Scan all installed Python distributions and return ``(total_count, violations)``."""
    violations: list[str] = []
    total = 0
    seen: set[tuple[str, str]] = set()
    for dist in sorted(im.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        meta = dist.metadata
        name = str(meta.get("Name") or "unknown")
        version = str(dist.version or "unknown")
        key = (name.lower(), version)
        if key in seen:
            continue
        seen.add(key)
        total += 1
        reason = evaluate_distribution_license(
            name,
            license_expression=meta.get("License-Expression"),
            legacy_license=meta.get("License"),
            classifiers=list(meta.get_all("Classifier") or []),
        )
        if reason is not None:
            violations.append(f"{name}=={version}: {reason}")
    return total, violations


def main() -> int:
    total, violations = audit_installed_distributions()
    if violations:
        print("LICENSE AUDIT FAILED (NFR-09):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(f"LICENSE AUDIT PASSED (NFR-09): {total} installed distributions checked, 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
