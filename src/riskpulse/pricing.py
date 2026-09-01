"""Black-Scholes pricing and greeks, fully vectorised over NumPy arrays.

All functions accept scalars or NumPy arrays of matching (broadcastable)
shape and return NumPy arrays. No Python-level loops over positions or
scenarios anywhere in this module -- that is what keeps the 500-position /
10,000-path Monte Carlo revaluation inside the benchmark budget.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

CALL = 1.0
PUT = -1.0


def _d1_d2(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: np.ndarray, sigma: np.ndarray):
    # Guard against zero/negative spot (can occur under extreme simulated
    # shocks), zero time-to-expiry, and zero vol -- all of which would
    # otherwise raise div-by-zero / log-of-zero warnings.
    S_safe = np.maximum(S, 1e-8)
    T_safe = np.maximum(T, 1e-12)
    sigma_safe = np.maximum(sigma, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S_safe / K) + (r + 0.5 * sigma_safe ** 2) * T_safe) / (sigma_safe * np.sqrt(T_safe))
    d2 = d1 - sigma_safe * np.sqrt(T_safe)
    return d1, d2


def black_scholes_price(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    option_type: np.ndarray,
) -> np.ndarray:
    """Black-Scholes European option price (no dividend yield).

    option_type: +1.0 for call, -1.0 for put (array, broadcastable).
    At T<=0 the intrinsic value is returned (handles expiry cleanly).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    option_type = np.asarray(option_type, dtype=np.float64)

    d1, d2 = _d1_d2(S, K, T, r, sigma)
    disc_K = K * np.exp(-r * T)

    call_price = S * norm.cdf(d1) - disc_K * norm.cdf(d2)
    put_price = disc_K * norm.cdf(-d2) - S * norm.cdf(-d1)

    price = np.where(option_type == CALL, call_price, put_price)

    # Expiry / non-positive time: fall back to intrinsic value.
    intrinsic = np.where(option_type == CALL, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    price = np.where(T <= 0.0, intrinsic, price)
    return price


def black_scholes_delta(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    option_type: np.ndarray,
) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    option_type = np.asarray(option_type, dtype=np.float64)

    d1, _ = _d1_d2(S, K, T, r, sigma)
    call_delta = norm.cdf(d1)
    put_delta = norm.cdf(d1) - 1.0
    delta = np.where(option_type == CALL, call_delta, put_delta)
    delta = np.where(T <= 0.0, np.where(option_type == CALL, (S > K).astype(float), -(S < K).astype(float)), delta)
    return delta
