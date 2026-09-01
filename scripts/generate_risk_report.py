#!/usr/bin/env python3
"""Runs all three VaR methods on the 500-position demo book and writes a
markdown risk report to reports/risk_report.md."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from riskpulse.demo_book import default_demo
from riskpulse.reports.risk_report import render_risk_report
from riskpulse.var import historical_var_es, monte_carlo_var_es, parametric_var_es


def main():
    universe, portfolio = default_demo(n_positions=500)
    arrays = portfolio.to_arrays(universe.index_of)

    results = [
        parametric_var_es(arrays, universe.spot, universe.cov_matrix),
        historical_var_es(arrays, universe.spot, universe.returns.to_numpy()),
        monte_carlo_var_es(arrays, universe.spot, universe.cov_matrix, n_paths=10_000, seed=None),
    ]

    values = arrays.base_value(universe.spot)
    desk_breakdown = {}
    for desk in np.unique(arrays.desk_ids):
        desk_breakdown[desk] = float(np.sum(np.abs(values[arrays.desk_ids == desk])))

    report = render_risk_report(results, arrays.n_positions, universe.n, desk_breakdown)

    out_dir = Path(__file__).resolve().parents[1] / "reports_out"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "risk_report.md"
    out_path.write_text(report + "\n")
    print(report)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
