"""Deterministic synthetic life table (Gompertz-Makeham + infant excess).

Radix l0 = 1, ages 0..100+. Executable specification of the stock-to-stock survival
convention (ADR-023).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LifeTable:
    l: Array  # noqa: E741  survivors at exact age x, length 102 (index 101 unused beyond 100+)
    big_l: Array  # person-years lived in [x, x+1); big_l[100] is the open interval T100
    t: Array  # T_x = sum_{a>=x} L_a
    s_birth: float  # L0 / l0


def gompertz_makeham_table() -> LifeTable:
    ages = np.arange(101)
    mu = 0.0005 + 0.00002 * np.exp(0.095 * ages)
    mu[0] += 0.01
    l = np.ones(102)  # noqa: E741
    for a in range(101):
        l[a + 1] = l[a] * np.exp(-mu[a])
    big_l = np.zeros(101)
    for a in range(100):
        big_l[a] = (l[a] - l[a + 1]) / mu[a]
    big_l[100] = l[100] / mu[100]
    t = np.cumsum(big_l[::-1])[::-1].copy()
    return LifeTable(l=l, big_l=big_l, t=t, s_birth=float(big_l[0] / l[0]))
