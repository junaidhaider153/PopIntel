"""Screen view renderers for the PopIntel Streamlit MVP (Slice 2).

Kept in ``views/`` (not ``pages/``) so Streamlit does not auto-register duplicate
sidebar routes alongside ``src/popintel/ui/app.py``.
"""

from __future__ import annotations

from popintel.ui.views.compare import render_compare
from popintel.ui.views.deep_dive import render_deep_dive
from popintel.ui.views.global_overview import render_global_overview
from popintel.ui.views.ml_benchmarks import render_ml_benchmarks
from popintel.ui.views.qa import render_qa
from popintel.ui.views.simulator import render_simulator
from popintel.ui.views.twins import render_twins

__all__ = [
    "render_compare",
    "render_deep_dive",
    "render_global_overview",
    "render_ml_benchmarks",
    "render_qa",
    "render_simulator",
    "render_twins",
]
