"""Persistence layer tests, run against an in-memory SQLite database (the
test fallback -- no PostgreSQL required to run the suite)."""
import numpy as np

from riskpulse.persistence import (
    get_engine,
    get_session_factory,
    load_portfolio,
    load_latest_ticks,
    save_portfolio,
    save_ticks,
)
from riskpulse.portfolio import Equity, EuropeanOption, OptionType, Portfolio, Position


def _in_memory_session():
    engine = get_engine("sqlite:///:memory:")
    factory = get_session_factory(engine)
    return factory()


def test_save_and_load_portfolio_roundtrip():
    portfolio = Portfolio()
    portfolio.add(Position("EQ1", "Equities-US", Equity("TKR000"), 500.0))
    portfolio.add(Position("OPT1", "Vol-Arb", EuropeanOption(
        "TKR001", strike=105.0, maturity_years=0.5, rate=0.045, vol=0.3,
        option_type=OptionType.CALL), quantity=-25.0))

    session = _in_memory_session()
    save_portfolio(session, portfolio)
    loaded = load_portfolio(session)

    assert len(loaded.positions) == 2
    by_id = {p.position_id: p for p in loaded.positions}
    assert by_id["EQ1"].quantity == 500.0
    assert by_id["EQ1"].desk == "Equities-US"
    assert isinstance(by_id["OPT1"].instrument, EuropeanOption)
    assert by_id["OPT1"].instrument.strike == 105.0
    assert by_id["OPT1"].instrument.option_type == OptionType.CALL
    assert by_id["OPT1"].quantity == -25.0


def test_save_portfolio_replaces_previous_snapshot():
    session = _in_memory_session()
    p1 = Portfolio()
    p1.add(Position("EQ1", "D", Equity("TKR000"), 100.0))
    save_portfolio(session, p1)

    p2 = Portfolio()
    p2.add(Position("EQ2", "D", Equity("TKR001"), 200.0))
    save_portfolio(session, p2)

    loaded = load_portfolio(session)
    assert len(loaded.positions) == 1
    assert loaded.positions[0].position_id == "EQ2"


def test_save_and_load_ticks():
    session = _in_memory_session()
    ticks = [
        {"symbol": "TKR000", "price": 100.0, "seq": 1, "ts": 1.0},
        {"symbol": "TKR000", "price": 101.5, "seq": 2, "ts": 2.0},
        {"symbol": "TKR001", "price": 50.0, "seq": 3, "ts": 3.0},
    ]
    save_ticks(session, ticks)
    loaded = load_latest_ticks(session, limit=10)
    assert len(loaded) == 3
    assert {t.symbol for t in loaded} == {"TKR000", "TKR001"}
