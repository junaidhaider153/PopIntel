---
name: phase-2-simulator
description: "Phase 2 of PopIntel: vectorized Leslie cohort-component simulator, exact demographic momentum decomposition, dividend window and historical backtest. Use for tickets T2.1 to T2.6."
---
# /phase-2-simulator — Leslie Engine & Momentum (tickets T2.1–T2.6, 14–18 h)

Read: `docs/TRD.md` (§4 is the full specification), `docs/TDD.md` (§3.3), `docs/SRS.md` (`FORE-*`), `configs/modeling.yaml` (`cohort_simulator`), `docs/TESTING_STRATEGY.md` (simulator invariants).

Write the tests FIRST for every pure function.

1. `simulation/leslie.py` (T2.1): Jan-1 stock convention (ADR-023): ageing with `S(x)=Lx(x+1)/Lx(x)` and the `(N99+N100+)·Tx(100)/Tx(99)` closure, births from mid-year exposure with country-year SRB, migrants added after survival. Make `tests/unit/test_life_table_conventions.py` pass against the engine (stationary population stays stationary to 1e-9) plus a toy 3-age hand-computed golden test.
2. Scenario mechanics (T2.2): linear TFR path, frozen ASFR shape, hazard-scale mortality shift by bisection, migration baseline = trailing 5-year mean, piecewise migration age schedule from config, all input bounds from config, `assumptions[]` echoed.
3. `simulation/momentum.py` (T2.3): replacement TFR = `TFR0/NRR0`, three runs (B, B0, M), terms sum to `P_B - P0` within 1e-6, dividend window per config.
4. `simulation/backtest.py` (T2.4): origins 2000/2005/2010/2013, horizon 10, modes `oracle_rates` and `frozen_rates`; assert `origin + horizon <= 2023`; write `reports/simulator_backtest.json`; evaluate (do not tune to) the provisional oracle tripwire.
5. Latency benchmark p95 < 20 ms, CI guard 50 ms (T2.5); CLI `simulate`, `backtest-sim`.
6. Optional stretch (T2.6): cross-check against the UN `Instant replacement zero migration` and `Momentum` variants (reference only).

Do not add API or UI yet. Exit gate: `make gate` green, backtest report saved, latency recorded.
