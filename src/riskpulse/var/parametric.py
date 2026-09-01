"""Parametric (delta-normal) VaR and Expected Shortfall.

Aggregates dollar deltas per underlying risk factor, then uses the
analytic normal-distribution formulas for VaR and ES on the resulting
portfolio P&L variance w^T * Sigma * w. This is a linear approximation:
for options it uses first-order delta only (no gamma/vega term), which is
exactly why it is expected to diverge from full-revaluation (historical /
Monte Carlo) VaR on a book with non-linear payoffs -- that divergence is
demonstrated and asserted on in the test suite.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm

from riskpulse.portfolio import PortfolioArrays
from riskpulse.var.result import VaRResult


def parametric_var_es(
    positions: PortfolioArrays,
    spot: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.99,
    horizon_days: int = 1,
) -> VaRResult:
    t0 = time.perf_counter()

    dollar_delta = positions.delta_dollar(spot)  # (n_positions,)
    n_underlyings = cov_matrix.shape[0]

    # Aggregate dollar delta by underlying (vectorised scatter-add).
    factor_exposure = np.zeros(n_underlyings, dtype=np.float64)
    np.add.at(factor_exposure, positions.underlying_idx, dollar_delta)

    variance_1d = factor_exposure @ cov_matrix @ factor_exposure
    variance_1d = max(variance_1d, 0.0)
    sigma_1d = np.sqrt(variance_1d)
    sigma_h = sigma_1d * np.sqrt(horizon_days)  # sqrt-time scaling

    z = norm.ppf(confidence)
    var = z * sigma_h
    es = sigma_h * norm.pdf(z) / (1.0 - confidence)

    portfolio_value = float(np.sum(positions.base_value(spot)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return VaRResult(
        method="parametric_delta_normal",
        confidence=confidence,
        horizon_days=horizon_days,
        var=float(var),
        es=float(es),
        portfolio_value=portfolio_value,
        n_positions=positions.n_positions,
        elapsed_ms=elapsed_ms,
    )
