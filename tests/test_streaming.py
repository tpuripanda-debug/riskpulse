"""Streaming layer: mark-to-market, limits, alerting, tick simulator."""
import numpy as np

from riskpulse.portfolio import Equity, Portfolio, Position
from riskpulse.streaming.alerts import AlertManager
from riskpulse.streaming.broker import InProcessBroker
from riskpulse.streaming.limits import DeskLimit, LimitBook
from riskpulse.streaming.mark_to_market import StreamingRiskEngine
from riskpulse.streaming.tick_feed import TickSimulator


def _build_engine(max_gross_exposure=1e12, max_var=1e12):
    portfolio = Portfolio()
    portfolio.add(Position("P1", "Equities-US", Equity("TKR000"), 1000.0))
    arrays = portfolio.to_arrays({"TKR000": 0})
    spot = np.array([100.0])
    cov = np.array([[0.02 ** 2]])

    broker = InProcessBroker()
    limit_book = LimitBook([DeskLimit("Equities-US", max_gross_exposure, max_var)])
    alert_manager = AlertManager(broker)
    engine = StreamingRiskEngine(
        positions=arrays, symbol_to_idx={"TKR000": 0}, initial_spot=spot,
        cov_matrix=cov, limit_book=limit_book, alert_manager=alert_manager, broker=broker,
    )
    return engine, broker, alert_manager


def test_tick_updates_spot_and_recomputes_exposure():
    engine, broker, alert_manager = _build_engine()
    engine.apply_tick("TKR000", 110.0)
    assert engine.spot[0] == 110.0
    snap = engine.desk_snapshots["Equities-US"]
    assert snap.gross_exposure == 110.0 * 1000.0


def test_exposure_breach_raises_alert_immediately():
    # limit set below the position's own notional -- any tick breaches it.
    engine, broker, alert_manager = _build_engine(max_gross_exposure=50_000.0)
    alerts = engine.apply_tick("TKR000", 100.0)
    assert len(alerts) >= 1
    assert any(a.kind == "exposure" for a in alerts)
    assert len(alert_manager.history) >= 1


def test_no_breach_when_within_limits():
    engine, broker, alert_manager = _build_engine(max_gross_exposure=1e9, max_var=1e9)
    alerts = engine.apply_tick("TKR000", 101.0)
    assert alerts == []
    assert alert_manager.history == []


def test_broker_synchronous_callback_delivers_alert_on_publish():
    received = []
    broker = InProcessBroker()
    broker.on_message("alerts", lambda msg: received.append(msg))

    portfolio = Portfolio()
    portfolio.add(Position("P1", "Equities-US", Equity("TKR000"), 1000.0))
    arrays = portfolio.to_arrays({"TKR000": 0})
    alert_manager = AlertManager(broker)
    limit_book = LimitBook([DeskLimit("Equities-US", 1.0, 1e12)])  # trivially breached
    engine = StreamingRiskEngine(
        positions=arrays, symbol_to_idx={"TKR000": 0}, initial_spot=np.array([100.0]),
        cov_matrix=np.array([[0.02 ** 2]]), limit_book=limit_book,
        alert_manager=alert_manager, broker=broker,
    )
    engine.apply_tick("TKR000", 100.0)
    assert len(received) >= 1
    assert received[0]["kind"] == "exposure"


def test_tick_simulator_publishes_ticks_for_every_underlying():
    tickers = ["TKR000", "TKR001", "TKR002"]
    spot = np.array([100.0, 50.0, 75.0])
    cov = np.eye(3) * 0.0004
    broker = InProcessBroker()
    sim = TickSimulator(tickers, spot, cov, broker, seed=1)
    sim.run(n_steps=5)
    ticks = broker.drain("ticks")
    assert len(ticks) == 5 * len(tickers)
    assert {t["symbol"] for t in ticks} == set(tickers)
    assert all(t["price"] > 0 for t in ticks)
