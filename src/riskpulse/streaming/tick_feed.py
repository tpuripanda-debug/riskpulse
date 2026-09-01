"""Synthetic live tick feed.

Simulates a real-time market data feed with per-underlying GBM increments
(correlated via the same Cholesky factor used by the Monte Carlo VaR
engine, so the simulated tape is statistically consistent with the risk
model), and publishes each tick onto the broker's "ticks" topic. No
external market data connection required -- this is what lets the whole
streaming demo run standalone.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from riskpulse.streaming.broker import Broker


@dataclass
class Tick:
    symbol: str
    price: float
    seq: int
    ts: float


class TickSimulator:
    def __init__(
        self,
        tickers: list[str],
        spot: np.ndarray,
        cov_matrix: np.ndarray,
        broker: Broker,
        seed: Optional[int] = None,
        topic: str = "ticks",
    ) -> None:
        self.tickers = tickers
        self.price = spot.astype(np.float64).copy()
        self.L = np.linalg.cholesky(cov_matrix)
        self.broker = broker
        self.topic = topic
        self.rng = np.random.default_rng(seed)
        self._seq = 0

    def step(self) -> list[Tick]:
        """Advance one simulated tick interval, publish a tick for every
        underlying, and return the batch (fully vectorised shock draw)."""
        z = self.rng.standard_normal(size=len(self.tickers))
        # scale down: a "tick" is a small fraction of a daily move
        shock = (z @ self.L.T) * 0.15
        self.price *= (1.0 + shock)

        ticks = []
        for i, sym in enumerate(self.tickers):
            self._seq += 1
            tick = Tick(symbol=sym, price=float(self.price[i]), seq=self._seq, ts=time.time())
            ticks.append(tick)
            self.broker.publish(self.topic, asdict(tick))
        return ticks

    def run(self, n_steps: int, delay_s: float = 0.0) -> None:
        for _ in range(n_steps):
            self.step()
            if delay_s:
                time.sleep(delay_s)
