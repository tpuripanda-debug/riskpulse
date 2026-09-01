"""Historical simulation VaR and Expected Shortfall.

Applies each day of realised historical returns as a shock to the current
spot prices, fully revalues every position (linear for equities, full
Black-Scholes reprice for options -- no delta approximation), and reads
VaR/ES off the empirical P&L distribution's left tail. Fully vectorised:
one (n_scenarios, n_positions) array revaluation, no per-position or
per-scenario Python loop.
"""
from __future__ import annotations

import time

import numpy as np

from riskpulse.portfolio import PortfolioArrays
from riskpulse.var.result import VaRResult


def historical_var_es(
    positions: PortfolioArrays,
    spot: np.ndarray,
    historical_returns: np.ndarray,   # (n_days, n_underlyings)
    confidence: float = 0.99,
    horizon_days: int = 1,
) -> VaRResult:
    t0 = time.perf_counter()

    scaled_returns = historical_returns * np.sqrt(horizon_days)
    spot_scenarios = spot[None, :] * (1.0 + scaled_returns)   # (n_scen, n_underlyings)

    base_value = float(np.sum(positions.base_value(spot)))
    scenario_values = positions.revalue(spot_scenarios)        # (n_scen, n_positions)
    scenario_pnl = scenario_values.sum(axis=1) - base_value    # (n_scen,)

    alpha = 1.0 - confidence
    var = -np.quantile(scenario_pnl, alpha)
    tail_mask = scenario_pnl <= np.quantile(scenario_pnl, alpha)
    es = -scenario_pnl[tail_mask].mean() if tail_mask.any() else var

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return VaRResult(
        method="historical_simulation",
        confidence=confidence,
        horizon_days=horizon_days,
        var=float(var),
        es=float(es),
        portfolio_value=base_value,
        n_positions=positions.n_positions,
        elapsed_ms=elapsed_ms,
    )
