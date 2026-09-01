"""Known-answer test: for a single-underlying equity-only book, parametric
(delta-normal) VaR reduces to the closed-form single-asset normal VaR
formula, VaR = z_alpha * |quantity * spot| * sigma_daily. This is checked
against a hand-computed value, not just against the code's own output.
"""
import numpy as np
from scipy.stats import norm

from riskpulse.portfolio import Equity, Portfolio, Position
from riskpulse.var.parametric import parametric_var_es


def test_single_position_matches_closed_form_normal_var():
    spot = np.array([100.0])
    daily_vol = 0.02
    cov_matrix = np.array([[daily_vol ** 2]])
    quantity = 1000.0

    portfolio = Portfolio()
    portfolio.add(Position(position_id="P1", desk="Equities-US",
                            instrument=Equity(symbol="TKR000"), quantity=quantity))
    arrays = portfolio.to_arrays({"TKR000": 0})

    result = parametric_var_es(arrays, spot, cov_matrix, confidence=0.99)

    position_value = quantity * spot[0]
    expected_sigma = position_value * daily_vol
    z = norm.ppf(0.99)
    expected_var = z * expected_sigma
    expected_es = expected_sigma * norm.pdf(z) / 0.01

    assert result.var == pytest_approx(expected_var)
    assert result.es == pytest_approx(expected_es)
    assert result.es > result.var  # ES must always exceed VaR at the same confidence


def test_short_position_has_symmetric_var_to_long():
    spot = np.array([50.0])
    cov_matrix = np.array([[0.03 ** 2]])
    portfolio_long = Portfolio()
    portfolio_long.add(Position(position_id="L", desk="D", instrument=Equity("TKR000"), quantity=500.0))
    portfolio_short = Portfolio()
    portfolio_short.add(Position(position_id="S", desk="D", instrument=Equity("TKR000"), quantity=-500.0))

    r_long = parametric_var_es(portfolio_long.to_arrays({"TKR000": 0}), spot, cov_matrix)
    r_short = parametric_var_es(portfolio_short.to_arrays({"TKR000": 0}), spot, cov_matrix)

    assert r_long.var == pytest_approx(r_short.var)


def test_two_perfectly_correlated_offsetting_positions_have_zero_var():
    spot = np.array([100.0, 100.0])
    rho = 1.0
    vol = 0.02
    cov_matrix = np.array([[vol ** 2, rho * vol * vol], [rho * vol * vol, vol ** 2]])

    portfolio = Portfolio()
    portfolio.add(Position("L", "D", Equity("TKR000"), 1000.0))
    portfolio.add(Position("S", "D", Equity("TKR001"), -1000.0))
    arrays = portfolio.to_arrays({"TKR000": 0, "TKR001": 1})

    result = parametric_var_es(arrays, spot, cov_matrix)
    assert result.var < 1e-6


def pytest_approx(value, rel=1e-6):
    import pytest
    return pytest.approx(value, rel=rel)
