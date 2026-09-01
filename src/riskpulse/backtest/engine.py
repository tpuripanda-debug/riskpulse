"""Rolling VaR backtest engine.

Reconstructs a historical underlying price path consistent with the
generated return history (ending at today's spot), then for each day in
the backtest window:
  1. forecasts 1-day 99% VaR using a trailing rolling window of historical
     returns (historical simulation, full revaluation), and
  2. compares it against the *realised* next-day portfolio P&L.

An "exception" is a day where the realised loss exceeds the VaR forecast.
The resulting boolean exception series feeds the Kupiec and Christoffersen
tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from riskpulse.portfolio import PortfolioArrays
from riskpulse.var.historical import historical_var_es


@dataclass
class BacktestDay:
    date: pd.Timestamp
    var_forecast: float
    realised_pnl: float
    exception: bool


@dataclass
class BacktestResult:
    confidence: float
    window: int
    days: list[BacktestDay] = field(default_factory=list)

    @property
    def exceptions(self) -> np.ndarray:
        return np.array([d.exception for d in self.days], dtype=bool)

    @property
    def var_series(self) -> np.ndarray:
        return np.array([d.var_forecast for d in self.days], dtype=float)

    @property
    def pnl_series(self) -> np.ndarray:
        return np.array([d.realised_pnl for d in self.days], dtype=float)


def _reconstruct_price_path(current_spot: np.ndarray, returns: pd.DataFrame) -> np.ndarray:
    """Rebuild a price path (n_days+1, n_underlyings) consistent with the
    return history, walking backward from today's spot so the path ends at
    the portfolio's actual current market prices.
    """
    r = returns.to_numpy()
    n_days, n = r.shape
    path = np.empty((n_days + 1, n), dtype=np.float64)
    path[-1] = current_spot
    for t in range(n_days - 1, -1, -1):
        path[t] = path[t + 1] / (1.0 + r[t])
    return path


def run_var_backtest(
    positions: PortfolioArrays,
    current_spot: np.ndarray,
    returns: pd.DataFrame,
    confidence: float = 0.99,
    window: int = 250,
) -> BacktestResult:
    price_path = _reconstruct_price_path(current_spot, returns)
    r = returns.to_numpy()
    dates = returns.index
    n_days = r.shape[0]

    result = BacktestResult(confidence=confidence, window=window)

    for t in range(window, n_days):
        spot_t = price_path[t]
        spot_t1 = price_path[t + 1]

        trailing_returns = r[t - window:t]
        var_result = historical_var_es(
            positions=positions, spot=spot_t, historical_returns=trailing_returns,
            confidence=confidence, horizon_days=1,
        )

        value_t = float(np.sum(positions.base_value(spot_t)))
        value_t1 = float(np.sum(positions.base_value(spot_t1)))
        realised_pnl = value_t1 - value_t

        exception = (-realised_pnl) > var_result.var

        result.days.append(BacktestDay(
            date=dates[t], var_forecast=var_result.var,
            realised_pnl=realised_pnl, exception=bool(exception),
        ))

    return result
