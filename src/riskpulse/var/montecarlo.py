"""Monte Carlo VaR and Expected Shortfall.

Draws n_paths independent standard-normal shocks per underlying, correlates
them via the Cholesky factor of the return covariance matrix (Sigma = L
L^T, shocks = Z @ L^T), scales to the risk horizon, applies them to current
spot, and fully revalues the book per scenario. Vectorised end to end: the
random draw, the Cholesky correlation, and the revaluation are each a
single NumPy array operation over all paths x positions at once.
"""
from __future__ import annotations

import time

import numpy as np

from riskpulse.portfolio import PortfolioArrays
from riskpulse.var.result import VaRResult


def monte_carlo_var_es(
    positions: PortfolioArrays,
    spot: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.99,
    horizon_days: int = 1,
    n_paths: int = 10_000,
    seed: int | None = None,
) -> VaRResult:
    t0 = time.perf_counter()

    rng = np.random.default_rng(seed)
    n_underlyings = cov_matrix.shape[0]

    L = np.linalg.cholesky(cov_matrix)              # Sigma = L L^T
    z = rng.standard_normal(size=(n_paths, n_underlyings))
    correlated_daily_returns = z @ L.T                # (n_paths, n_underlyings)
    scaled_returns = correlated_daily_returns * np.sqrt(horizon_days)

    spot_scenarios = spot[None, :] * (1.0 + scaled_returns)

    base_value = float(np.sum(positions.base_value(spot)))
    scenario_values = positions.revalue(spot_scenarios)         # (n_paths, n_positions)
    scenario_pnl = scenario_values.sum(axis=1) - base_value      # (n_paths,)

    alpha = 1.0 - confidence
    var = -np.quantile(scenario_pnl, alpha)
    tail_mask = scenario_pnl <= np.quantile(scenario_pnl, alpha)
    es = -scenario_pnl[tail_mask].mean() if tail_mask.any() else var

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return VaRResult(
        method="monte_carlo",
        confidence=confidence,
        horizon_days=horizon_days,
        var=float(var),
        es=float(es),
        portfolio_value=base_value,
        n_positions=positions.n_positions,
        elapsed_ms=elapsed_ms,
    )
