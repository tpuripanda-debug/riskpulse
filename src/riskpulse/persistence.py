"""SQLAlchemy persistence layer.

Uses PostgreSQL when RISKPULSE_DATABASE_URL is set (e.g.
`postgresql+psycopg2://user:pass@host/riskpulse`), and falls back to a
local SQLite file (or in-memory for tests) otherwise -- so the whole demo
and test suite run with zero external database setup, while still being
real, schema-backed persistence rather than a mock.

Persists the position book and the tick/mark history, which is what a
real risk system needs to survive a restart and to support the backtest
engine reading back a real trade/price history instead of recomputing it
in memory every time.
"""
from __future__ import annotations

import os
import time
from typing import Iterable

from sqlalchemy import (
    Column,
    Float,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from riskpulse.portfolio import Equity, EuropeanOption, InstrumentType, OptionType, Portfolio, Position


class Base(DeclarativeBase):
    pass


class PositionRow(Base):
    __tablename__ = "positions"

    position_id = Column(String, primary_key=True)
    desk = Column(String, nullable=False, index=True)
    instrument_type = Column(String, nullable=False)
    symbol = Column(String, nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    strike = Column(Float, nullable=True)
    maturity_years = Column(Float, nullable=True)
    rate = Column(Float, nullable=True)
    vol = Column(Float, nullable=True)
    option_type = Column(Float, nullable=True)


class TickRow(Base):
    __tablename__ = "ticks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String, nullable=False, index=True)
    price = Column(Float, nullable=False)
    seq = Column(Integer, nullable=False)
    ts = Column(Float, nullable=False)


def default_database_url() -> str:
    return os.environ.get("RISKPULSE_DATABASE_URL", "sqlite:///riskpulse.db")


def get_engine(database_url: str | None = None):
    url = database_url or default_database_url()
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    return engine


def get_session_factory(engine) -> sessionmaker:
    return sessionmaker(bind=engine, future=True)


def save_portfolio(session: Session, portfolio: Portfolio) -> None:
    session.query(PositionRow).delete()
    for p in portfolio.positions:
        row = PositionRow(
            position_id=p.position_id,
            desk=p.desk,
            instrument_type=p.instrument.itype.value,
            symbol=p.instrument.symbol,
            quantity=p.quantity,
        )
        if isinstance(p.instrument, EuropeanOption):
            row.strike = p.instrument.strike
            row.maturity_years = p.instrument.maturity_years
            row.rate = p.instrument.rate
            row.vol = p.instrument.vol
            row.option_type = p.instrument.option_type.value
        session.add(row)
    session.commit()


def load_portfolio(session: Session) -> Portfolio:
    portfolio = Portfolio()
    for row in session.query(PositionRow).all():
        if row.instrument_type == InstrumentType.EUROPEAN_OPTION.value:
            instrument = EuropeanOption(
                symbol=row.symbol, strike=row.strike, maturity_years=row.maturity_years,
                rate=row.rate, vol=row.vol,
                option_type=OptionType.CALL if row.option_type == OptionType.CALL.value else OptionType.PUT,
            )
        else:
            instrument = Equity(symbol=row.symbol)
        portfolio.add(Position(position_id=row.position_id, desk=row.desk,
                                instrument=instrument, quantity=row.quantity))
    return portfolio


def save_ticks(session: Session, ticks: Iterable[dict]) -> None:
    session.add_all([TickRow(symbol=t["symbol"], price=t["price"], seq=t["seq"], ts=t["ts"]) for t in ticks])
    session.commit()


def load_latest_ticks(session: Session, limit: int = 1000) -> list[TickRow]:
    return (
        session.query(TickRow)
        .order_by(TickRow.id.desc())
        .limit(limit)
        .all()
    )
