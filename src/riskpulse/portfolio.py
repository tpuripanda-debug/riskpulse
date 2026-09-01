"""Instrument and portfolio model.

A Portfolio holds Positions across desks. Each Position references an
underlying risk factor (equity ticker) by index into a shared universe so
the whole book can be revalued with array operations instead of per-position
Python loops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from riskpulse.pricing import black_scholes_delta, black_scholes_price


class InstrumentType(Enum):
    EQUITY = "equity"
    EUROPEAN_OPTION = "european_option"


class OptionType(Enum):
    CALL = 1.0
    PUT = -1.0


@dataclass
class Instrument:
    symbol: str          # underlying ticker
    itype: InstrumentType


@dataclass
class Equity(Instrument):
    def __init__(self, symbol: str):
        super().__init__(symbol=symbol, itype=InstrumentType.EQUITY)


@dataclass
class EuropeanOption(Instrument):
    strike: float
    maturity_years: float   # time to expiry in years
    rate: float              # risk-free rate
    vol: float                # implied vol used to price/mark this option
    option_type: OptionType

    def __init__(self, symbol: str, strike: float, maturity_years: float,
                 rate: float, vol: float, option_type: OptionType):
        super().__init__(symbol=symbol, itype=InstrumentType.EUROPEAN_OPTION)
        self.strike = strike
        self.maturity_years = maturity_years
        self.rate = rate
        self.vol = vol
        self.option_type = option_type


@dataclass
class Position:
    position_id: str
    desk: str
    instrument: Instrument
    quantity: float           # shares for equity; contracts (multiplier=1) for options


@dataclass
class Portfolio:
    positions: list[Position] = field(default_factory=list)

    def add(self, position: Position) -> None:
        self.positions.append(position)

    @property
    def desks(self) -> list[str]:
        return sorted({p.desk for p in self.positions})

    @property
    def underlyings(self) -> list[str]:
        return sorted({p.instrument.symbol for p in self.positions})

    def to_arrays(self, underlying_index: dict[str, int]) -> "PortfolioArrays":
        """Flatten the book into parallel NumPy arrays for vectorised pricing.

        underlying_index maps ticker -> column index into the risk-factor
        (return / price) matrix used by the VaR engines.
        """
        n = len(self.positions)
        is_option = np.zeros(n, dtype=bool)
        underlying_idx = np.zeros(n, dtype=np.int64)
        quantity = np.zeros(n, dtype=np.float64)
        strike = np.zeros(n, dtype=np.float64)
        maturity = np.zeros(n, dtype=np.float64)
        rate = np.zeros(n, dtype=np.float64)
        vol = np.zeros(n, dtype=np.float64)
        option_type = np.zeros(n, dtype=np.float64)
        desk_ids = np.empty(n, dtype=object)

        for i, p in enumerate(self.positions):
            underlying_idx[i] = underlying_index[p.instrument.symbol]
            quantity[i] = p.quantity
            desk_ids[i] = p.desk
            if isinstance(p.instrument, EuropeanOption):
                is_option[i] = True
                strike[i] = p.instrument.strike
                maturity[i] = p.instrument.maturity_years
                rate[i] = p.instrument.rate
                vol[i] = p.instrument.vol
                option_type[i] = p.instrument.option_type.value

        return PortfolioArrays(
            is_option=is_option,
            underlying_idx=underlying_idx,
            quantity=quantity,
            strike=strike,
            maturity=maturity,
            rate=rate,
            vol=vol,
            option_type=option_type,
            desk_ids=desk_ids,
        )


@dataclass
class PortfolioArrays:
    """Vectorised representation of a Portfolio's positions."""
    is_option: np.ndarray
    underlying_idx: np.ndarray
    quantity: np.ndarray
    strike: np.ndarray
    maturity: np.ndarray
    rate: np.ndarray
    vol: np.ndarray
    option_type: np.ndarray
    desk_ids: np.ndarray

    @property
    def n_positions(self) -> int:
        return len(self.quantity)

    def base_value(self, spot: np.ndarray) -> np.ndarray:
        """Mark-to-market value of every position given current spot prices
        (spot indexed by underlying_idx), fully vectorised.
        """
        S = spot[self.underlying_idx]
        equity_value = self.quantity * S
        option_price = black_scholes_price(
            S=S, K=self.strike, T=self.maturity, r=self.rate,
            sigma=self.vol, option_type=self.option_type,
        )
        option_value = self.quantity * option_price
        return np.where(self.is_option, option_value, equity_value)

    def revalue(self, spot_scenarios: np.ndarray) -> np.ndarray:
        """Full revaluation P&L under a matrix of scenario spot prices.

        spot_scenarios: shape (n_scenarios, n_underlyings) -- the shocked
        underlying price under each scenario.
        Returns: shape (n_scenarios, n_positions) portfolio P&L per position
        per scenario (fully vectorised broadcast, no Python loop over
        positions or scenarios).
        """
        n_scen = spot_scenarios.shape[0]
        S_all = spot_scenarios[:, self.underlying_idx]  # (n_scen, n_pos)
        values = self.quantity[None, :] * S_all           # linear (equity) value, default

        # Only run the (relatively expensive) Black-Scholes repricing over
        # the option columns -- not the full book -- so a book that is
        # mostly linear equity doesn't pay for options pricing it doesn't
        # have. This is the dominant cost in the full-revaluation hot path.
        opt_mask = self.is_option
        if opt_mask.any():
            S_opt = S_all[:, opt_mask]
            option_price = black_scholes_price(
                S=S_opt,
                K=self.strike[None, opt_mask],
                T=self.maturity[None, opt_mask],
                r=self.rate[None, opt_mask],
                sigma=self.vol[None, opt_mask],
                option_type=self.option_type[None, opt_mask],
            )
            values[:, opt_mask] = self.quantity[None, opt_mask] * option_price
        return values

    def delta_dollar(self, spot: np.ndarray) -> np.ndarray:
        """Dollar delta of every position w.r.t. its underlying (for the
        delta-normal / parametric VaR method), vectorised.
        """
        S = spot[self.underlying_idx]
        option_delta = black_scholes_delta(
            S=S, K=self.strike, T=self.maturity, r=self.rate,
            sigma=self.vol, option_type=self.option_type,
        )
        equity_delta = np.ones_like(S)
        delta = np.where(self.is_option, option_delta, equity_delta)
        return self.quantity * delta * S  # dollar delta = qty * delta * S (per 1.0 = 100% move)
