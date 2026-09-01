"""Known-answer tests for Black-Scholes pricing against published reference
values (Hull, Options Futures and Other Derivatives, standard textbook
example: S=100, K=100, T=1y, r=5%, sigma=20%)."""
import numpy as np
import pytest

from riskpulse.pricing import black_scholes_delta, black_scholes_price


def test_call_price_matches_published_reference():
    price = black_scholes_price(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, option_type=1.0)
    assert price == pytest.approx(10.4506, abs=1e-3)


def test_put_price_matches_published_reference():
    price = black_scholes_price(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, option_type=-1.0)
    assert price == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    S, K, T, r, sigma = 87.5, 90.0, 0.75, 0.03, 0.35
    call = black_scholes_price(S, K, T, r, sigma, 1.0)
    put = black_scholes_price(S, K, T, r, sigma, -1.0)
    lhs = call - put
    rhs = S - K * np.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-8)


def test_deep_itm_call_converges_to_intrinsic_like_bound():
    price = black_scholes_price(S=1000.0, K=10.0, T=1.0, r=0.05, sigma=0.2, option_type=1.0)
    intrinsic = 1000.0 - 10.0 * np.exp(-0.05)
    assert price == pytest.approx(intrinsic, rel=1e-4)


def test_deep_otm_put_near_zero():
    price = black_scholes_price(S=1000.0, K=10.0, T=1.0, r=0.05, sigma=0.2, option_type=-1.0)
    assert price < 1e-6


def test_at_expiry_returns_intrinsic_value():
    call = black_scholes_price(S=105.0, K=100.0, T=0.0, r=0.05, sigma=0.2, option_type=1.0)
    put = black_scholes_price(S=95.0, K=100.0, T=0.0, r=0.05, sigma=0.2, option_type=-1.0)
    assert call == pytest.approx(5.0, abs=1e-8)
    assert put == pytest.approx(5.0, abs=1e-8)


def test_call_delta_bounds_zero_to_one():
    delta = black_scholes_delta(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, option_type=1.0)
    assert 0.0 <= delta <= 1.0
    assert delta == pytest.approx(0.6368, abs=1e-3)  # published reference value


def test_put_delta_bounds_minus_one_to_zero():
    delta = black_scholes_delta(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, option_type=-1.0)
    assert -1.0 <= delta <= 0.0
    assert delta == pytest.approx(-0.3632, abs=1e-3)


def test_vectorised_over_array_matches_scalar_loop():
    S = np.array([90.0, 100.0, 110.0])
    K = np.full(3, 100.0)
    T = np.full(3, 1.0)
    r = np.full(3, 0.05)
    sigma = np.full(3, 0.2)
    option_type = np.full(3, 1.0)
    vec_prices = black_scholes_price(S, K, T, r, sigma, option_type)
    scalar_prices = np.array([
        black_scholes_price(s, 100.0, 1.0, 0.05, 0.2, 1.0) for s in S
    ])
    np.testing.assert_allclose(vec_prices, scalar_prices)
