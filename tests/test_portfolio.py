"""Portfolio / instrument model tests."""
import numpy as np
import pytest

from riskpulse.portfolio import Equity, EuropeanOption, OptionType, Portfolio, Position


def test_equity_base_value():
    portfolio = Portfolio()
    portfolio.add(Position("P1", "D", Equity("TKR000"), 100.0))
    arrays = portfolio.to_arrays({"TKR000": 0})
    spot = np.array([50.0])
    values = arrays.base_value(spot)
    assert values[0] == pytest.approx(5000.0)


def test_option_base_value_matches_black_scholes():
    portfolio = Portfolio()
    portfolio.add(Position(
        "P1", "D",
        EuropeanOption("TKR000", strike=100.0, maturity_years=1.0, rate=0.05, vol=0.2,
                        option_type=OptionType.CALL),
        quantity=10.0,
    ))
    arrays = portfolio.to_arrays({"TKR000": 0})
    spot = np.array([100.0])
    values = arrays.base_value(spot)
    assert values[0] == pytest.approx(10.4506 * 10.0, abs=1e-2)


def test_desks_and_underlyings_unique_and_sorted():
    portfolio = Portfolio()
    portfolio.add(Position("P1", "Desk-B", Equity("TKR001"), 10.0))
    portfolio.add(Position("P2", "Desk-A", Equity("TKR000"), 10.0))
    portfolio.add(Position("P3", "Desk-A", Equity("TKR000"), -5.0))
    assert portfolio.desks == ["Desk-A", "Desk-B"]
    assert portfolio.underlyings == ["TKR000", "TKR001"]


def test_revalue_matches_base_value_when_scenario_equals_current_spot():
    portfolio = Portfolio()
    portfolio.add(Position("P1", "D", Equity("TKR000"), 100.0))
    portfolio.add(Position("P2", "D", EuropeanOption(
        "TKR001", strike=50.0, maturity_years=0.5, rate=0.03, vol=0.25,
        option_type=OptionType.PUT), quantity=20.0))
    arrays = portfolio.to_arrays({"TKR000": 0, "TKR001": 1})
    spot = np.array([80.0, 55.0])

    base = arrays.base_value(spot)
    scenario = arrays.revalue(spot[None, :])[0]
    np.testing.assert_allclose(base, scenario, rtol=1e-10)
