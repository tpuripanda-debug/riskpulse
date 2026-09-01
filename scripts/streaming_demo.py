#!/usr/bin/env python3
"""Runs the streaming mark-to-market demo: simulated tick feed -> live
mark-to-market -> per-desk exposure/VaR limit checks -> alert the instant a
limit breaches. Uses the in-process fallback broker (no Kafka required) by
default; set RISKPULSE_KAFKA_BROKER=host:port to route through a real
Kafka broker instead."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from riskpulse.demo_book import default_demo
from riskpulse.streaming.alerts import AlertManager
from riskpulse.streaming.broker import get_broker
from riskpulse.streaming.limits import DeskLimit, LimitBook
from riskpulse.streaming.mark_to_market import StreamingRiskEngine
from riskpulse.streaming.tick_feed import TickSimulator


def main():
    universe, portfolio = default_demo(n_positions=500)
    arrays = portfolio.to_arrays(universe.index_of)

    values = arrays.base_value(universe.spot)
    print("Setting tight per-desk limits (roughly 60% of current exposure) "
          "so the demo actually trips a breach:")
    limits = []
    for desk in np.unique(arrays.desk_ids):
        mask = arrays.desk_ids == desk
        gross = float(np.sum(np.abs(values[mask])))
        limit = DeskLimit(desk=desk, max_gross_exposure=gross * 0.6, max_var=float("inf"))
        limits.append(limit)
        print(f"  {desk}: current gross ${gross:,.0f}  limit ${limit.max_gross_exposure:,.0f}")
    limit_book = LimitBook(limits)

    broker = get_broker()
    alert_manager = AlertManager(broker)
    engine = StreamingRiskEngine(
        positions=arrays, symbol_to_idx=universe.index_of, initial_spot=universe.spot,
        cov_matrix=universe.cov_matrix, limit_book=limit_book, alert_manager=alert_manager,
        broker=broker,
    )

    def on_alert(msg):
        print(f"  [ALERT] desk={msg['desk']} kind={msg['kind']} "
              f"value=${msg['value']:,.0f} limit=${msg['limit']:,.0f}")

    if hasattr(broker, "on_message"):
        broker.on_message("alerts", on_alert)

    print("\nStreaming ticks...")
    sim = TickSimulator(universe.tickers, universe.spot, universe.cov_matrix, broker, seed=1)
    sim.run(n_steps=200)

    print(f"\nTicks processed: {engine.n_ticks_processed}")
    print(f"Alerts raised: {len(alert_manager.history)}")
    for a in alert_manager.history[:10]:
        print(f"  desk={a.desk} kind={a.kind} value=${a.value:,.0f} limit=${a.limit:,.0f}")


if __name__ == "__main__":
    main()
