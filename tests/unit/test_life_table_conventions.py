"""Executable spec for the Jan-1 stock survival convention (ADR-023).

The real engine (`popintel.simulation.leslie`) must reproduce `step_stock_ratio` exactly; a
stationary population must stay stationary. The exact-age `l`-ratio variant is asserted to drift
so nobody "fixes" it back.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from tests.fixtures.life_table import LifeTable, gompertz_makeham_table

Array = NDArray[np.float64]


def step_stock_ratio(n: Array, births: float, lt: LifeTable) -> Array:
    """Reference step: S(x)=L(x+1)/L(x) (x<=98), closure (N99+N100+)*T100/T99, births*L0/l0."""
    out = np.zeros(101)
    out[0] = births * lt.s_birth
    out[1:99] = n[:98] * lt.big_l[1:99] / lt.big_l[:98]
    out[99] = n[98] * lt.big_l[99] / lt.big_l[98]
    out[100] = (n[99] + n[100]) * lt.t[100] / lt.t[99]
    return out


def step_l_ratio(n: Array, births: float, lt: LifeTable) -> Array:
    """v1.3.0 convention (rejected): exact-age survival l(x+1)/l(x) applied to stocks."""
    out = np.zeros(101)
    out[0] = births * lt.s_birth
    out[1:100] = n[:99] * lt.l[1:100] / lt.l[:99]
    m = lt.l[100] / lt.t[100]
    out[100] += n[99] * lt.l[100] / lt.l[99] + n[100] * (2 - m) / (2 + m)
    return out


def _run(step: object, steps: int = 30) -> tuple[Array, Array]:
    lt = gompertz_makeham_table()
    stock = lt.big_l.copy()
    n = stock.copy()
    for _ in range(steps):
        n = step(n, 1.0, lt)  # type: ignore[operator]
    return n, stock


def _share_65_plus(v: Array) -> float:
    return float(v[65:].sum() / v.sum())


def test_stock_ratio_keeps_a_stationary_population_stationary() -> None:
    n, stock = _run(step_stock_ratio)
    np.testing.assert_allclose(n, stock, rtol=1e-9, atol=1e-12)
    assert abs(_share_65_plus(n) - _share_65_plus(stock)) < 1e-12


def test_l_ratio_convention_drifts_and_is_rejected() -> None:
    n, stock = _run(step_l_ratio)
    assert abs(_share_65_plus(n) - _share_65_plus(stock)) > 1e-3  # > 0.1 pp: unacceptable
    assert np.abs(n[80] / stock[80] - 1) > 1e-3


def test_life_table_identities_hold_for_the_fixture() -> None:
    lt = gompertz_makeham_table()
    np.testing.assert_allclose(lt.t[:100] - lt.t[1:101], lt.big_l[:100], rtol=1e-12)
    np.testing.assert_allclose(lt.t[0] / lt.l[0], lt.big_l.sum(), rtol=1e-12)
