"""Builds a representative 500-position demo book across multiple desks,
mixing linear equity exposure and non-linear European option exposure, on
top of a synthetic MarketUniverse.
"""
from __future__ import annotations

import numpy as np

from riskpulse.data.market_data import MarketUniverse, generate_market_universe
from riskpulse.portfolio import Equity, EuropeanOption, OptionType, Portfolio, Position

DESKS = ["Equities-US", "Equities-EU", "Vol-Arb", "Stat-Arb", "Index-Options"]


def build_demo_portfolio(
    universe: MarketUniverse,
    n_positions: int = 500,
    equity_fraction: float = 0.7,
    seed: int = 7,
) -> Portfolio:
    rng = np.random.default_rng(seed)
    n_equity = int(round(n_positions * equity_fraction))
    n_option = n_positions - n_equity

    portfolio = Portfolio()

    for i in range(n_equity):
        ticker = rng.choice(universe.tickers)
        desk = rng.choice(DESKS)
        qty = rng.integers(-5000, 5000)  # signed: long or short
        if qty == 0:
            qty = 100
        portfolio.add(Position(
            position_id=f"EQ{i:04d}",
            desk=desk,
            instrument=Equity(symbol=ticker),
            quantity=float(qty),
        ))

    for j in range(n_option):
        ticker = rng.choice(universe.tickers)
        spot = universe.spot[universe.index_of[ticker]]
        vol = universe.ann_vol[universe.index_of[ticker]]
        moneyness = rng.uniform(0.85, 1.15)
        strike = round(spot * moneyness, 2)
        maturity = rng.uniform(1.0 / 12.0, 1.0)  # 1 month to 1 year
        rate = 0.045
        option_type = rng.choice([OptionType.CALL, OptionType.PUT])
        qty = rng.integers(-200, 200)
        if qty == 0:
            qty = 10
        desk = rng.choice(["Vol-Arb", "Index-Options"])
        portfolio.add(Position(
            position_id=f"OPT{j:04d}",
            desk=desk,
            instrument=EuropeanOption(
                symbol=ticker, strike=strike, maturity_years=maturity,
                rate=rate, vol=vol, option_type=option_type,
            ),
            quantity=float(qty),
        ))

    return portfolio


def default_demo(seed: int = 42, n_positions: int = 500):
    universe = generate_market_universe(n_underlyings=50, n_days=1000, seed=seed)
    portfolio = build_demo_portfolio(universe, n_positions=n_positions, seed=seed + 1)
    return universe, portfolio
