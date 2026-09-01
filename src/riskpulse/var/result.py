from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VaRResult:
    method: str
    confidence: float
    horizon_days: int
    var: float          # positive number = a loss of this magnitude
    es: float            # expected shortfall, positive number, es >= var
    portfolio_value: float
    n_positions: int
    elapsed_ms: float
