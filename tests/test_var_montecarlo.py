"""Monte Carlo VaR tests, including the demo book and the divergence
between delta-normal and full-revaluation VaR that the option book is
specifically designed to exhibit.
"""
import numpy as np
import pytest

from riskpulse.demo_book import default_demo
from riskpulse.portfolio import Equity, EuropeanOption, OptionType, Portfolio, Position
from riskpulse.var.historical import historical_var_es
from riskpulse.var.montecarlo import monte_carlo_var_es
from riskpulse.var.parametric import parametric_var_es


def test_monte_carlo_converges_to_parametric_for_linear_equity_only_book():
    """With no options (pure linear payoffs), Monte Carlo full revaluation
    and delta-normal parametric VaR should agree closely, since there is
    no convexity for the linear approximation to miss."""
    rng = np.random.default_rng(3)
    n = 10
    spot = rng.uniform(50, 200, size=n)
    vol = rng.uniform(0.15, 0.4, size=n)
    corr = np.eye(n) * 0.5 + 0.5
    cov = np.outer(vol / np.sqrt(252), vol / np.sqrt(252)) * corr

    portfolio = Portfolio()
    index_of = {}
    for i in range(n):
        ticker = f"TKR{i:03d}"
        index_of[ticker] = i
        portfolio.add(Position(f"P{i}", "D", Equity(ticker), float(rng.integers(-500, 500) or 100)))
    arrays = portfolio.to_arrays(index_of)

    mc = monte_carlo_var_es(arrays, spot, cov, n_paths=20_000, seed=42)
    param = parametric_var_es(arrays, spot, cov)

    # Within simulation noise for a purely linear book.
    assert mc.var == pytest.approx(param.var, rel=0.05)


def test_monte_carlo_diverges_from_parametric_on_option_book():
    """The whole point of full revaluation vs delta-normal: on a book with
    real convexity (short options), the linear delta-normal approximation
    should understate tail risk relative to full revaluation. This is the
    property the resume line is actually claiming."""
    spot = np.array([100.0])
    vol = np.array([0.35])
    cov = np.array([[(vol[0] / np.sqrt(252)) ** 2]])

    portfolio = Portfolio()
    # Short a large clip of at-the-money puts: heavy negative gamma.
    portfolio.add(Position(
        "OPT1", "Vol-Arb",
        EuropeanOption(symbol="TKR000", strike=100.0, maturity_years=0.25,
                        rate=0.045, vol=0.35, option_type=OptionType.PUT),
        quantity=-2000.0,
    ))
    arrays = portfolio.to_arrays({"TKR000": 0})

    mc = monte_carlo_var_es(arrays, spot, cov, n_paths=20_000, seed=7)
    param = parametric_var_es(arrays, spot, cov)

    # Full revaluation VaR should differ materially (>5%) from the linear
    # delta-normal approximation on a short-gamma book.
    relative_diff = abs(mc.var - param.var) / param.var
    assert relative_diff > 0.05


def test_monte_carlo_reproducible_with_seed():
    universe, portfolio = default_demo(n_positions=50)
    arrays = portfolio.to_arrays(universe.index_of)
    r1 = monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=5000, seed=99)
    r2 = monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=5000, seed=99)
    assert r1.var == r2.var
    assert r1.es == r2.es


def test_monte_carlo_and_historical_broadly_agree_on_demo_book():
    universe, portfolio = default_demo(n_positions=200)
    arrays = portfolio.to_arrays(universe.index_of)
    mc = monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=10_000, seed=11)
    hist = historical_var_es(arrays, universe.spot, universe.returns.to_numpy())
    # Both are full-revaluation methods over the same risk model; expect
    # broad agreement, not exact equality (different scenario sets).
    assert mc.var == pytest.approx(hist.var, rel=0.25)


def test_full_500_position_book_runs_and_returns_sane_values():
    universe, portfolio = default_demo(n_positions=500)
    arrays = portfolio.to_arrays(universe.index_of)
    result = monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=10_000, seed=1)
    assert result.n_positions == 500
    assert result.var > 0
    assert result.es >= result.var
    assert result.elapsed_ms > 0
