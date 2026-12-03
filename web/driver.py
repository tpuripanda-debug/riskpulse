"""Browser driver for the live demo.

Runs inside Pyodide (CPython compiled to WebAssembly). It imports the same
`riskpulse` package that lives in src/, unmodified, and returns plain JSON
for the page to render. No numbers on the page are precomputed.
"""
from __future__ import annotations

import json
import time

import numpy as np

from riskpulse.backtest.christoffersen import (
    christoffersen_conditional_coverage,
    christoffersen_independence_test,
)
from riskpulse.backtest.engine import run_var_backtest
from riskpulse.backtest.kupiec import kupiec_pof_test
from riskpulse.demo_book import default_demo
from riskpulse.var.historical import historical_var_es
from riskpulse.var.montecarlo import monte_carlo_var_es
from riskpulse.var.parametric import parametric_var_es

_cache: dict = {}


def _book(n_positions: int, seed: int):
    key = (n_positions, seed)
    if key not in _cache:
        universe, portfolio = default_demo(seed=seed, n_positions=n_positions)
        _cache.clear()
        _cache[key] = (universe, portfolio, portfolio.to_arrays(universe.index_of))
    return _cache[key]


def run_var(n_positions: int, confidence: float, n_paths: int, seed: int) -> str:
    t0 = time.perf_counter()
    universe, portfolio, arrays = _book(int(n_positions), int(seed))
    build_ms = (time.perf_counter() - t0) * 1000.0

    results = [
        parametric_var_es(arrays, universe.spot, universe.cov_matrix, confidence=confidence),
        historical_var_es(arrays, universe.spot, universe.returns.to_numpy(), confidence=confidence),
        monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, confidence=confidence,
                           n_paths=int(n_paths), seed=int(seed)),
    ]

    desks = {}
    values = arrays.base_value(universe.spot)
    for pos, v in zip(portfolio.positions, values):
        d = desks.setdefault(pos.desk, {"desk": pos.desk, "positions": 0, "gross": 0.0, "net": 0.0})
        d["positions"] += 1
        d["gross"] += abs(float(v))
        d["net"] += float(v)

    return json.dumps({
        "build_ms": build_ms,
        "n_underlyings": universe.n,
        "n_history_days": int(universe.returns.shape[0]),
        "results": [
            {
                "method": r.method,
                "var": r.var,
                "es": r.es,
                "portfolio_value": r.portfolio_value,
                "n_positions": r.n_positions,
                "elapsed_ms": r.elapsed_ms,
            }
            for r in results
        ],
        "desks": sorted(desks.values(), key=lambda d: -d["gross"]),
    })


def run_backtest(n_positions: int, confidence: float, seed: int) -> str:
    t0 = time.perf_counter()
    universe, _portfolio, arrays = _book(int(n_positions), int(seed))
    bt = run_var_backtest(arrays, universe.spot, universe.returns, confidence=confidence, window=250)
    exc = bt.exceptions
    k = kupiec_pof_test(exc, confidence=confidence)
    ind = christoffersen_independence_test(exc)
    cc = christoffersen_conditional_coverage(exc, confidence=confidence)
    return json.dumps({
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "var": [float(x) for x in bt.var_series],
        "pnl": [float(x) for x in bt.pnl_series],
        "exceptions": [bool(x) for x in exc],
        "kupiec": {"n_obs": k.n_obs, "n_exceptions": k.n_exceptions,
                   "expected": k.expected_exceptions, "lr": k.lr_stat, "p": k.p_value},
        "independence": {"lr": ind.lr_stat, "p": ind.p_value},
        "conditional": {"lr": cc.lr_cc, "p": cc.p_value},
    })
