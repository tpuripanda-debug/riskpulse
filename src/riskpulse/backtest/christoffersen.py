"""Christoffersen (1998) independence and conditional coverage tests.

Independence test: checks whether VaR exceptions cluster in time (a model
that is right on average but wrong on timing is just as dangerous) via a
first-order Markov chain likelihood-ratio test, chi-square(1) under the
null of independence.

Conditional coverage: LR_cc = LR_pof + LR_ind, chi-square(2) under the
joint null of correct coverage AND independence -- the standard combined
statistic quoted in backtesting reports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from riskpulse.backtest.kupiec import kupiec_pof_test


@dataclass
class ChristoffersenResult:
    n00: int
    n01: int
    n10: int
    n11: int
    pi01: float
    pi11: float
    pi: float
    lr_stat: float
    p_value: float
    reject_at_5pct: bool


@dataclass
class ConditionalCoverageResult:
    lr_pof: float
    lr_ind: float
    lr_cc: float
    p_value: float
    reject_at_5pct: bool


def _transition_counts(exceptions: np.ndarray) -> tuple[int, int, int, int]:
    exc = np.asarray(exceptions).astype(int)
    prev = exc[:-1]
    curr = exc[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    return n00, n01, n10, n11


def christoffersen_independence_test(exceptions: np.ndarray) -> ChristoffersenResult:
    n00, n01, n10, n11 = _transition_counts(exceptions)

    n0 = n00 + n01
    n1 = n10 + n11
    n = n0 + n1

    pi01 = n01 / n0 if n0 > 0 else 0.0
    pi11 = n11 / n1 if n1 > 0 else 0.0
    pi = (n01 + n11) / n if n > 0 else 0.0

    def _safe_log(x: float) -> float:
        return np.log(min(max(x, 1e-12), 1 - 1e-12))

    ll_restricted = (n00 + n10) * _safe_log(1 - pi) + (n01 + n11) * _safe_log(pi)
    ll_unrestricted = (
        n00 * _safe_log(1 - pi01) + n01 * _safe_log(pi01)
        + n10 * _safe_log(1 - pi11) + n11 * _safe_log(pi11)
    )

    lr_stat = -2.0 * (ll_restricted - ll_unrestricted)
    lr_stat = max(lr_stat, 0.0)
    p_value = float(1.0 - chi2.cdf(lr_stat, df=1))

    return ChristoffersenResult(
        n00=n00, n01=n01, n10=n10, n11=n11,
        pi01=pi01, pi11=pi11, pi=pi,
        lr_stat=float(lr_stat), p_value=p_value,
        reject_at_5pct=p_value < 0.05,
    )


def christoffersen_conditional_coverage(
    exceptions: np.ndarray, confidence: float = 0.99
) -> ConditionalCoverageResult:
    pof = kupiec_pof_test(exceptions, confidence=confidence)
    ind = christoffersen_independence_test(exceptions)

    lr_cc = pof.lr_stat + ind.lr_stat
    p_value = float(1.0 - chi2.cdf(lr_cc, df=2))

    return ConditionalCoverageResult(
        lr_pof=pof.lr_stat,
        lr_ind=ind.lr_stat,
        lr_cc=lr_cc,
        p_value=p_value,
        reject_at_5pct=p_value < 0.05,
    )
