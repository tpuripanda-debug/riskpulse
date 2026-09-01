"""Breach alerting."""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Any

from riskpulse.streaming.broker import Broker


@dataclass
class Alert:
    desk: str
    kind: str            # "exposure" or "var"
    value: float
    limit: float
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlertManager:
    def __init__(self, broker: Broker, topic: str = "alerts") -> None:
        self.broker = broker
        self.topic = topic
        self.history: list[Alert] = []

    def raise_breach(self, desk: str, kind: str, value: float, limit: float) -> Alert:
        alert = Alert(desk=desk, kind=kind, value=value, limit=limit)
        self.history.append(alert)
        self.broker.publish(self.topic, alert.to_dict())
        return alert
