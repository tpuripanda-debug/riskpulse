"""Per-desk exposure and VaR limits."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeskLimit:
    desk: str
    max_gross_exposure: float   # dollar sum of |position value|
    max_var: float               # dollar 1-day 99% VaR limit (delta-normal, live)


class LimitBook:
    def __init__(self, limits: list[DeskLimit]) -> None:
        self._limits = {lim.desk: lim for lim in limits}

    def get(self, desk: str) -> DeskLimit | None:
        return self._limits.get(desk)

    def check_exposure(self, desk: str, gross_exposure: float) -> bool:
        """Returns True if within limit, False if breached."""
        lim = self.get(desk)
        if lim is None:
            return True
        return gross_exposure <= lim.max_gross_exposure

    def check_var(self, desk: str, var: float) -> bool:
        lim = self.get(desk)
        if lim is None:
            return True
        return var <= lim.max_var
