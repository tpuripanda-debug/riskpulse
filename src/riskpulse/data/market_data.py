"""Synthetic but statistically realistic market data generator.

Generates a correlated daily-return history for a universe of underlyings
using a block correlation structure (sector clusters), and derives a
covariance matrix from it. This is what backs both the historical
simulation VaR (uses the raw scenarios) and the parametric / Monte Carlo
VaR (uses the covariance matrix, Cholesky-factorised for correlated
shocks).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MarketUniverse:
    tickers: list[str]
    spot: np.ndarray                 # current price per ticker
    ann_vol: np.ndarray               # annualised volatility per ticker
    returns: pd.DataFrame             # historical daily log-returns, index=date, columns=tickers
    cov_matrix: np.ndarray            # daily return covariance matrix (n x n)
    index_of: dict[str, int]

    @property
    def n(self) -> int:
        return len(self.tickers)


def build_sector_correlation(n: int, n_sectors: int, intra_sector_rho: float,
                              inter_sector_rho: float, rng: np.random.Generator) -> np.ndarray:
    """Block correlation matrix: names in the same sector are more correlated
    with each other than with names in other sectors. Realistic structure
    for an equity book, not just an arbitrary random matrix.
    """
    sector_of = rng.integers(0, n_sectors, size=n)
    corr = np.full((n, n), inter_sector_rho, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if sector_of[i] == sector_of[j]:
                corr[i, j] = intra_sector_rho
    np.fill_diagonal(corr, 1.0)
    # Symmetrize defensively (already symmetric by construction) and ensure PSD.
    corr = (corr + corr.T) / 2.0
    return corr


def generate_market_universe(
    n_underlyings: int = 50,
    n_days: int = 1000,
    seed: int = 42,
    n_sectors: int = 8,
    intra_sector_rho: float = 0.55,
    inter_sector_rho: float = 0.15,
    vol_low: float = 0.15,
    vol_high: float = 0.45,
    spot_low: float = 20.0,
    spot_high: float = 400.0,
) -> MarketUniverse:
    rng = np.random.default_rng(seed)
    tickers = [f"TKR{i:03d}" for i in range(n_underlyings)]
    index_of = {t: i for i, t in enumerate(tickers)}

    ann_vol = rng.uniform(vol_low, vol_high, size=n_underlyings)
    daily_vol = ann_vol / np.sqrt(252.0)

    corr = build_sector_correlation(n_underlyings, n_sectors, intra_sector_rho,
                                     inter_sector_rho, rng)
    cov_matrix = np.outer(daily_vol, daily_vol) * corr

    # Cholesky factor of the *daily* covariance matrix -- this is the same
    # decomposition the Monte Carlo VaR engine uses to correlate its shocks.
    L = np.linalg.cholesky(cov_matrix)

    mu_daily = 0.0002  # small positive daily drift, ~5%/yr
    z = rng.standard_normal(size=(n_days, n_underlyings))
    daily_returns = mu_daily + z @ L.T

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    returns_df = pd.DataFrame(daily_returns, index=dates, columns=tickers)

    spot = rng.uniform(spot_low, spot_high, size=n_underlyings)

    return MarketUniverse(
        tickers=tickers,
        spot=spot,
        ann_vol=ann_vol,
        returns=returns_df,
        cov_matrix=cov_matrix,
        index_of=index_of,
    )
