"""Kupiec POF test: known-answer checks against hand-derived cases."""
import numpy as np
import pytest

from riskpulse.backtest.kupiec import kupiec_pof_test


def test_exact_expected_rate_gives_low_lr_stat():
    # 250 obs, exactly 2.5 exceptions expected at 99% -> use 2 or 3, both near-null.
    n = 250
    x = 3
    exceptions = np.zeros(n, dtype=bool)
    exceptions[:x] = True
    rng = np.random.default_rng(0)
    rng.shuffle(exceptions)

    result = kupiec_pof_test(exceptions, confidence=0.99)
    assert result.n_exceptions == x
    assert result.expected_exceptions == pytest.approx(2.5)
    assert result.lr_stat >= 0.0
    assert not result.reject_at_5pct


def test_far_too_many_exceptions_is_rejected():
    n = 250
    x = 40  # 16% exception rate vs 1% expected -- badly miscalibrated
    exceptions = np.zeros(n, dtype=bool)
    exceptions[:x] = True

    result = kupiec_pof_test(exceptions, confidence=0.99)
    assert result.reject_at_5pct
    assert result.p_value < 0.05


def test_zero_exceptions_not_necessarily_rejected_for_small_sample():
    exceptions = np.zeros(60, dtype=bool)  # 0 exceptions in 60 obs, expect 0.6
    result = kupiec_pof_test(exceptions, confidence=0.99)
    assert result.n_exceptions == 0
    # Plausible under the null with this few observations.
    assert result.p_value > 0.05


def test_lr_stat_matches_hand_computed_formula():
    n, x = 100, 5
    p = 0.01
    exceptions = np.zeros(n, dtype=bool)
    exceptions[:x] = True

    result = kupiec_pof_test(exceptions, confidence=1 - p)

    pi_hat = x / n
    ll_null = x * np.log(p) + (n - x) * np.log(1 - p)
    ll_alt = x * np.log(pi_hat) + (n - x) * np.log(1 - pi_hat)
    expected_lr = -2 * (ll_null - ll_alt)

    assert result.lr_stat == pytest.approx(expected_lr, rel=1e-8)
