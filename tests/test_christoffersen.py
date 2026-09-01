"""Christoffersen independence / conditional coverage test checks."""
import numpy as np
import pytest

from riskpulse.backtest.christoffersen import (
    christoffersen_conditional_coverage,
    christoffersen_independence_test,
)


def test_transition_counts_hand_computed():
    exceptions = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0, 1], dtype=bool)
    # pairs: (0,0)(0,1)(1,0)(0,1)(1,1)(1,0)(0,0)(0,0)(0,1)
    result = christoffersen_independence_test(exceptions)
    assert result.n00 == 3
    assert result.n01 == 3
    assert result.n10 == 2
    assert result.n11 == 1
    assert result.n00 + result.n01 + result.n10 + result.n11 == len(exceptions) - 1


def test_clustered_exceptions_are_rejected_for_independence():
    # A long stretch of consecutive exceptions is clustering, not
    # independent Bernoulli draws -- should be flagged.
    n = 250
    exceptions = np.zeros(n, dtype=bool)
    exceptions[100:115] = True  # 15 consecutive exceptions
    result = christoffersen_independence_test(exceptions)
    assert result.reject_at_5pct
    assert result.p_value < 0.05


def test_scattered_exceptions_not_rejected():
    rng = np.random.default_rng(5)
    n = 500
    exceptions = rng.random(n) < 0.01  # iid Bernoulli, matches null
    result = christoffersen_independence_test(exceptions)
    assert not result.reject_at_5pct


def test_conditional_coverage_combines_pof_and_independence():
    rng = np.random.default_rng(6)
    exceptions = rng.random(300) < 0.01
    cc = christoffersen_conditional_coverage(exceptions, confidence=0.99)
    assert cc.lr_cc == pytest.approx(cc.lr_pof + cc.lr_ind)
    assert cc.p_value >= 0.0
