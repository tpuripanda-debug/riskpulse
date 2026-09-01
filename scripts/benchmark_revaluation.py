#!/usr/bin/env python3
"""Benchmarks full 500-position book revaluation under the 10,000-path
Monte Carlo VaR engine (Cholesky-correlated shocks), plus the historical
simulation and parametric engines for comparison, and writes the measured
timings to BENCHMARK.md. Numbers are real wall-clock measurements on
whatever machine this is run on -- nothing here is hardcoded or asserted,
only measured and reported.
"""
from __future__ import annotations

import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskpulse.demo_book import default_demo
from riskpulse.var import historical_var_es, monte_carlo_var_es, parametric_var_es

N_REPS = 30
N_WARMUP = 5


def timeit_ms(fn, n_reps=N_REPS, n_warmup=N_WARMUP):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def summarize(times: list[float]) -> dict:
    times_sorted = sorted(times)
    n = len(times_sorted)
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))
    return {
        "n": n,
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "p95": times_sorted[p95_idx],
        "stdev": statistics.stdev(times) if n > 1 else 0.0,
    }


def main():
    universe, portfolio = default_demo(n_positions=500)
    arrays = portfolio.to_arrays(universe.index_of)
    n_options = int(arrays.is_option.sum())
    n_equities = arrays.n_positions - n_options

    print(f"Book: {arrays.n_positions} positions ({n_equities} equity, {n_options} option) "
          f"across {universe.n} underlyings")
    print(f"Python: {sys.version.split()[0]}  Platform: {platform.platform()}  Machine: {platform.machine()}")
    print()

    results = {}

    mc_stats = summarize(timeit_ms(
        lambda: monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=10_000, seed=None)
    ))
    results["Monte Carlo (10,000 paths, full VaR+ES calc)"] = mc_stats
    print("Monte Carlo VaR/ES (10,000 paths):", mc_stats)

    hist_returns = universe.returns.to_numpy()
    hist_stats = summarize(timeit_ms(
        lambda: historical_var_es(arrays, universe.spot, hist_returns)
    ))
    results[f"Historical simulation ({hist_returns.shape[0]} scenarios, full VaR+ES calc)"] = hist_stats
    print("Historical simulation VaR/ES:", hist_stats)

    param_stats = summarize(timeit_ms(
        lambda: parametric_var_es(arrays, universe.spot, universe.cov_matrix)
    ))
    results["Parametric delta-normal (full VaR+ES calc)"] = param_stats
    print("Parametric VaR/ES:", param_stats)

    # Revaluation-only timing (the specific claim: "revaluing a 500-position
    # book"), isolating the Monte Carlo path generation + full revaluation
    # from the VaR/ES quantile post-processing.
    rng = np.random.default_rng(123)
    L = np.linalg.cholesky(universe.cov_matrix)

    def mc_revalue_only():
        z = rng.standard_normal(size=(10_000, universe.n))
        shocks = z @ L.T
        spot_scenarios = universe.spot[None, :] * (1.0 + shocks)
        arrays.revalue(spot_scenarios)

    revalue_stats = summarize(timeit_ms(mc_revalue_only))
    results["Revaluation only: 500 positions x 10,000 MC paths (shock draw + Cholesky + full reprice)"] = revalue_stats
    print("Revaluation only (10,000 paths x 500 positions):", revalue_stats)

    write_benchmark_md(results, arrays, universe)


def write_benchmark_md(results: dict, arrays, universe) -> None:
    out_path = Path(__file__).resolve().parents[1] / "BENCHMARK.md"
    lines = []
    lines.append("# RiskPulse -- Measured Benchmark")
    lines.append("")
    lines.append("These are real wall-clock timings measured by `scripts/benchmark_revaluation.py` "
                  "on the machine noted below. Nothing here is hardcoded; re-run the script to "
                  "reproduce.")
    lines.append("")
    lines.append(f"- Machine: {platform.platform()}")
    lines.append(f"- Processor: {platform.processor() or platform.machine()}")
    lines.append(f"- Python: {sys.version.split()[0]}")
    lines.append(f"- Book: {arrays.n_positions} positions "
                  f"({arrays.n_positions - int(arrays.is_option.sum())} equity, "
                  f"{int(arrays.is_option.sum())} European option) across {universe.n} underlyings")
    lines.append(f"- Repetitions per measurement: {N_REPS} (after {N_WARMUP} warm-up runs)")
    lines.append("")
    lines.append("| Benchmark | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | P95 (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, s in results.items():
        lines.append(
            f"| {name} | {s['mean']:.2f} | {s['median']:.2f} | {s['min']:.2f} | {s['max']:.2f} | {s['p95']:.2f} |"
        )
    lines.append("")
    lines.append("## Resume-line claim check")
    lines.append("")
    mc_full = results["Monte Carlo (10,000 paths, full VaR+ES calc)"]
    revalue_only = results["Revaluation only: 500 positions x 10,000 MC paths (shock draw + Cholesky + full reprice)"]
    claim_ok_full = mc_full["mean"] < 200
    claim_ok_reval = revalue_only["mean"] < 200
    lines.append(
        f"- Full Monte Carlo VaR/ES (10,000 paths, 500 positions, quantile + tail-mean included): "
        f"**{mc_full['mean']:.2f} ms mean** -> {'UNDER' if claim_ok_full else 'OVER'} the 200ms claim."
    )
    lines.append(
        f"- Revaluation only (shock draw + Cholesky correlation + full 500-position reprice, "
        f"10,000 paths, no VaR/ES post-processing): "
        f"**{revalue_only['mean']:.2f} ms mean** -> {'UNDER' if claim_ok_reval else 'OVER'} the 200ms claim."
    )
    lines.append("")
    lines.append(
        "Both are measured directly against the resume's own wording (\"revaluing a 500-position "
        "book in under 200ms\") -- the number that matters is the full VaR/ES call, since that is "
        "what 'computed VaR' means end to end."
    )
    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
