"""Message broker abstraction.

Uses a real Kafka broker (via kafka-python) when RISKPULSE_KAFKA_BROKER is
set and reachable; otherwise falls back to a thread-safe in-process
pub/sub broker so the whole streaming pipeline runs with zero external
infrastructure. Both implement the same publish/subscribe interface, so
the rest of the system (StreamingRiskEngine, TickSimulator) never has to
know which one is in play.
"""
from __future__ import annotations

import json
import os
import queue
import threading
from typing import Any, Callable, Iterator, Protocol


class Broker(Protocol):
    def publish(self, topic: str, message: dict[str, Any]) -> None: ...
    def subscribe(self, topic: str) -> Iterator[dict[str, Any]]: ...


class InProcessBroker:
    """Zero-dependency fallback broker: one queue per topic, thread-safe."""

    def __init__(self) -> None:
        self._topics: dict[str, "queue.Queue[dict[str, Any]]"] = {}
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[Callable[[dict[str, Any]], None]]] = {}

    def _queue_for(self, topic: str) -> "queue.Queue[dict[str, Any]]":
        with self._lock:
            if topic not in self._topics:
                self._topics[topic] = queue.Queue()
            return self._topics[topic]

    def publish(self, topic: str, message: dict[str, Any]) -> None:
        self._queue_for(topic).put(message)
        for cb in self._subscribers.get(topic, []):
            cb(message)

    def on_message(self, topic: str, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a synchronous callback invoked immediately on publish --
        this is what gives the alerting path its "the moment it happens"
        latency instead of poll-based consumption.
        """
        self._subscribers.setdefault(topic, []).append(callback)

    def subscribe(self, topic: str) -> Iterator[dict[str, Any]]:
        q = self._queue_for(topic)
        while True:
            yield q.get()

    def drain(self, topic: str) -> list[dict[str, Any]]:
        q = self._queue_for(topic)
        out = []
        while not q.empty():
            out.append(q.get_nowait())
        return out


class KafkaBroker:
    """Thin wrapper around kafka-python. Only constructed when a real
    broker address is configured and reachable; RiskPulse degrades to
    InProcessBroker otherwise (see get_broker below).
    """

    def __init__(self, bootstrap_servers: str) -> None:
        from kafka import KafkaConsumer, KafkaProducer  # deferred import

        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        self._bootstrap_servers = bootstrap_servers

    def publish(self, topic: str, message: dict[str, Any]) -> None:
        self._producer.send(topic, message)
        self._producer.flush()

    def subscribe(self, topic: str) -> Iterator[dict[str, Any]]:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self._bootstrap_servers,
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        )
        for record in consumer:
            yield record.value


def get_broker() -> Broker:
    """Returns a KafkaBroker if RISKPULSE_KAFKA_BROKER is set and reachable,
    otherwise the in-process fallback. This is what lets `run_demo.sh` work
    with zero external services while still supporting a real Kafka
    deployment via one env var.
    """
    bootstrap = os.environ.get("RISKPULSE_KAFKA_BROKER")
    if bootstrap:
        try:
            return KafkaBroker(bootstrap)
        except Exception:
            pass
    return InProcessBroker()
