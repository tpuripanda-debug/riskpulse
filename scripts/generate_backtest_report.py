#!/usr/bin/env python3
"""Runs the rolling VaR backtest against the demo book's reconstructed
price history, applies Kupiec + Christoffersen tests, and writes a
markdown backtest report to reports_out/backtest_report.md."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskpulse.backtest.christoffersen import (
    christoffersen_conditional_coverage,
    christoffersen_independence_test,
)
from riskpulse.backtest.engine import run_var_backtest
from riskpulse.backtest.kupiec import kupiec_pof_test
from riskpulse.demo_book import default_demo
from riskpulse.reports.backtest_report import render_backtest_report


def main():
    universe, portfolio = default_demo(n_positions=500)
    arrays = portfolio.to_arrays(universe.index_of)

    print("Running rolling VaR backtest (this revalues the book once per "
          "backtest day, not a single sub-200ms call -- expect this to take "
          "a few seconds)...")
    backtest = run_var_backtest(
        positions=arrays, current_spot=universe.spot, returns=universe.returns,
        confidence=0.99, window=250,
    )

    exceptions = backtest.exceptions
    kupiec = kupiec_pof_test(exceptions, confidence=0.99)
    christoffersen = christoffersen_independence_test(exceptions)
    cc = christoffersen_conditional_coverage(exceptions, confidence=0.99)

    report = render_backtest_report(backtest, kupiec, christoffersen, cc)

    out_dir = Path(__file__).resolve().parents[1] / "reports_out"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "backtest_report.md"
    out_path.write_text(report + "\n")
    print(report)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
