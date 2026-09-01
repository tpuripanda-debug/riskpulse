"""Continuous mark-to-market off the live tick feed, with per-desk exposure
and VaR limit enforcement, alerting the instant a limit is breached.

Wired to InProcessBroker's synchronous on_message callback, so a breach is
detected and published within the same tick-processing call that caused
it -- there is no polling delay between the mark and the alert.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from riskpulse.portfolio import PortfolioArrays
from riskpulse.streaming.alerts import Alert, AlertManager
from riskpulse.streaming.broker import Broker
from riskpulse.streaming.limits import LimitBook


@dataclass
class DeskSnapshot:
    desk: str
    gross_exposure: float
    net_exposure: float
    var_99: float


class StreamingRiskEngine:
    def __init__(
        self,
        positions: PortfolioArrays,
        symbol_to_idx: dict[str, int],
        initial_spot: np.ndarray,
        cov_matrix: np.ndarray,
        limit_book: LimitBook,
        alert_manager: AlertManager,
        broker: Broker,
        confidence: float = 0.99,
        ticks_topic: str = "ticks",
    ) -> None:
        self.positions = positions
        self.symbol_to_idx = symbol_to_idx
        self.spot = initial_spot.astype(np.float64).copy()
        self.cov_matrix = cov_matrix
        self.limit_book = limit_book
        self.alert_manager = alert_manager
        self.broker = broker
        self.confidence = confidence
        self.z = norm.ppf(confidence)
        self.n_ticks_processed = 0
        self.desk_snapshots: dict[str, DeskSnapshot] = {}
        self._breach_state: dict[tuple[str, str], bool] = {}

        # attach as a live callback if the broker supports one (in-process)
        if hasattr(broker, "on_message"):
            broker.on_message(ticks_topic, self._on_tick_message)

    def _on_tick_message(self, message: dict) -> None:
        self.apply_tick(message["symbol"], message["price"])

    def apply_tick(self, symbol: str, price: float) -> list[Alert]:
        idx = self.symbol_to_idx.get(symbol)
        if idx is None:
            return []
        self.spot[idx] = price
        self.n_ticks_processed += 1
        return self.recompute_and_check()

    def recompute_and_check(self) -> list[Alert]:
        values = self.positions.base_value(self.spot)
        dollar_delta = self.positions.delta_dollar(self.spot)

        alerts: list[Alert] = []
        for desk in np.unique(self.positions.desk_ids):
            mask = self.positions.desk_ids == desk
            gross_exposure = float(np.sum(np.abs(values[mask])))
            net_exposure = float(np.sum(values[mask]))

            factor_exposure = np.zeros(self.cov_matrix.shape[0])
            np.add.at(factor_exposure, self.positions.underlying_idx[mask], dollar_delta[mask])
            variance = max(float(factor_exposure @ self.cov_matrix @ factor_exposure), 0.0)
            var_99 = self.z * np.sqrt(variance)

            self.desk_snapshots[desk] = DeskSnapshot(
                desk=desk, gross_exposure=gross_exposure, net_exposure=net_exposure, var_99=var_99,
            )

            limit = self.limit_book.get(desk)
            if limit is not None:
                if self._transitioned_into_breach(desk, "exposure", gross_exposure > limit.max_gross_exposure):
                    alerts.append(self.alert_manager.raise_breach(
                        desk=desk, kind="exposure", value=gross_exposure, limit=limit.max_gross_exposure,
                    ))
                if self._transitioned_into_breach(desk, "var", var_99 > limit.max_var):
                    alerts.append(self.alert_manager.raise_breach(
                        desk=desk, kind="var", value=var_99, limit=limit.max_var,
                    ))
        return alerts

    def _transitioned_into_breach(self, desk: str, kind: str, is_breached: bool) -> bool:
        """Edge-triggered: alert the moment a limit is first crossed, not on
        every subsequent tick while it remains breached (which would just
        be alert spam, not "the moment one is breached")."""
        key = (desk, kind)
        was_breached = self._breach_state.get(key, False)
        self._breach_state[key] = is_breached
        return is_breached and not was_breached
