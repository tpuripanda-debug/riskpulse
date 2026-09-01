"""Kupiec (1995) proportion-of-failures (POF) unconditional coverage test.

Tests whether the observed exception rate (VaR breaches / observations)
matches the exception rate implied by the VaR confidence level, under a
likelihood-ratio statistic that is asymptotically chi-square(1) under the
null hypothesis of correct unconditional coverage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


@dataclass
class KupiecResult:
    n_obs: int
    n_exceptions: int
    expected_exceptions: float
    exception_rate: float
    expected_rate: float
    lr_stat: float
    p_value: float
    reject_at_5pct: bool


def kupiec_pof_test(exceptions: np.ndarray, confidence: float = 0.99) -> KupiecResult:
    """exceptions: boolean/0-1 array, True where realised loss exceeded the
    VaR forecast for that day. confidence: the VaR confidence level (e.g.
    0.99 for 99% VaR -> expected exception probability p = 0.01).
    """
    exceptions = np.asarray(exceptions).astype(bool)
    n = len(exceptions)
    x = int(exceptions.sum())
    p = 1.0 - confidence  # expected probability of an exception

    if n == 0:
        raise ValueError("no observations to backtest")

    pi_hat = x / n

    def _log_lik(prob: float, hits: int, total: int) -> float:
        prob = min(max(prob, 1e-12), 1 - 1e-12)
        return hits * np.log(prob) + (total - hits) * np.log(1 - prob)

    ll_null = _log_lik(p, x, n)
    ll_alt = _log_lik(pi_hat, x, n)

    lr_stat = -2.0 * (ll_null - ll_alt)
    lr_stat = max(lr_stat, 0.0)
    p_value = float(1.0 - chi2.cdf(lr_stat, df=1))

    return KupiecResult(
        n_obs=n,
        n_exceptions=x,
        expected_exceptions=p * n,
        exception_rate=pi_hat,
        expected_rate=p,
        lr_stat=float(lr_stat),
        p_value=p_value,
        reject_at_5pct=p_value < 0.05,
    )
