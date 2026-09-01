"""Historical simulation VaR tests."""
import numpy as np
import pytest

from riskpulse.portfolio import Equity, Portfolio, Position
from riskpulse.var.historical import historical_var_es


def test_historical_var_matches_manual_percentile_for_single_asset():
    rng = np.random.default_rng(0)
    n_days = 2000
    returns = rng.normal(0.0, 0.02, size=(n_days, 1))
    spot = np.array([100.0])
    quantity = 1000.0

    portfolio = Portfolio()
    portfolio.add(Position("P1", "D", Equity("TKR000"), quantity))
    arrays = portfolio.to_arrays({"TKR000": 0})

    result = historical_var_es(arrays, spot, returns, confidence=0.99)

    # Manual: P&L per historical day = quantity * spot * return
    pnl = quantity * spot[0] * returns[:, 0]
    expected_var = -np.quantile(pnl, 0.01)

    assert result.var == pytest.approx(expected_var, rel=1e-6)


def test_es_is_at_least_var():
    rng = np.random.default_rng(1)
    returns = rng.standard_t(df=4, size=(1000, 3)) * 0.02
    spot = np.array([50.0, 80.0, 120.0])

    portfolio = Portfolio()
    portfolio.add(Position("P1", "D", Equity("TKR000"), 200.0))
    portfolio.add(Position("P2", "D", Equity("TKR001"), -150.0))
    portfolio.add(Position("P3", "D", Equity("TKR002"), 80.0))
    arrays = portfolio.to_arrays({"TKR000": 0, "TKR001": 1, "TKR002": 2})

    result = historical_var_es(arrays, spot, returns, confidence=0.99)
    assert result.es >= result.var


def test_var_scales_with_position_size():
    rng = np.random.default_rng(2)
    returns = rng.normal(0.0, 0.015, size=(500, 1))
    spot = np.array([100.0])

    portfolio_small = Portfolio()
    portfolio_small.add(Position("P1", "D", Equity("TKR000"), 100.0))
    portfolio_big = Portfolio()
    portfolio_big.add(Position("P1", "D", Equity("TKR000"), 1000.0))

    r_small = historical_var_es(portfolio_small.to_arrays({"TKR000": 0}), spot, returns)
    r_big = historical_var_es(portfolio_big.to_arrays({"TKR000": 0}), spot, returns)

    assert r_big.var == pytest.approx(r_small.var * 10.0, rel=1e-6)
