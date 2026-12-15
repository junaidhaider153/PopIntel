"""AST decoupling guard for src/popintel/ui/ (T3.4 / .agents/rules/ui-and-deploy.md).

Fails CI if any Streamlit UI file imports DuckDB, ML libraries, raw CSV/tabular readers,
or backend PopIntel packages (db, data, simulation, services, analytics, ml, config, api).
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UI_ROOT = _REPO_ROOT / "src" / "popintel" / "ui"

_FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    # Storage & raw file / tabular readers
    "duckdb",
    "sqlite3",
    "csv",
    "pandas",
    "pyarrow",
    "polars",
    # ML & modeling libraries
    "sklearn",
    "xgboost",
    "lightgbm",
    "mapie",
    "shap",
    "scipy",
    "statsmodels",
    "hdbscan",
    "torch",
    # Internal PopIntel backend packages (UI must talk via httpx only)
    "popintel.db",
    "popintel.data",
    "popintel.simulation",
    "popintel.services",
    "popintel.analytics",
    "popintel.ml",
    "popintel.config",
    "popintel.agent",
    "popintel.mcp",
    "popintel.api",
)

_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset({"open"})
_FORBIDDEN_METHOD_NAMES: frozenset[str] = frozenset({"read_text", "read_bytes", "read_csv"})


def _matches_forbidden(module_name: str) -> str | None:
    for prefix in _FORBIDDEN_IMPORT_PREFIXES:
        if module_name == prefix or module_name.startswith(f"{prefix}."):
            return prefix
    return None


def _collect_ui_py_files() -> list[Path]:
    return sorted(_UI_ROOT.rglob("*.py"))


def test_ui_directory_layout_has_expected_modules_and_no_pages_collision() -> None:
    assert _UI_ROOT.is_dir(), f"Expected UI package at {_UI_ROOT}"
    assert not (_UI_ROOT / "pages").exists(), (
        "Do not place custom-navigated views in src/popintel/ui/pages/; "
        "Streamlit auto-registers pages/*.py as duplicate sidebar routes."
    )

    rel_paths = {p.relative_to(_UI_ROOT).as_posix() for p in _collect_ui_py_files()}
    expected = {
        "__init__.py",
        "api_client.py",
        "app.py",
        "components.py",
        "views/__init__.py",
        "views/compare.py",
        "views/deep_dive.py",
        "views/global_overview.py",
        "views/ml_benchmarks.py",
        "views/qa.py",
        "views/simulator.py",
        "views/twins.py",
    }
    assert expected.issubset(rel_paths), f"Missing UI modules: {expected - rel_paths}"


def test_ui_has_zero_forbidden_backend_or_ml_imports() -> None:
    violations: list[str] = []

    for py_file in _collect_ui_py_files():
        rel = py_file.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    hit = _matches_forbidden(alias.name)
                    if hit is not None:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden `import {alias.name}` (matches {hit})"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    hit = _matches_forbidden(node.module)
                    if hit is not None:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden `from {node.module} import ...` "
                            f"(matches {hit})"
                        )
                    for alias in node.names:
                        combined = f"{node.module}.{alias.name}"
                        sub_hit = _matches_forbidden(combined)
                        if sub_hit is not None:
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden import `{combined}` "
                                f"(matches {sub_hit})"
                            )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALL_NAMES:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden direct file call `{node.func.id}(...)`"
                    )
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in _FORBIDDEN_METHOD_NAMES
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden file read method `.{node.func.attr}(...)`"
                    )

    assert not violations, "UI decoupling violations detected:\n" + "\n".join(violations)
