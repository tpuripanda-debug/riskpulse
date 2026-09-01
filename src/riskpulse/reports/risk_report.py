"""Generates a markdown risk report comparing the three VaR methods."""
from __future__ import annotations

import datetime as dt

from riskpulse.var.result import VaRResult


def render_risk_report(
    results: list[VaRResult],
    n_positions: int,
    n_underlyings: int,
    desk_breakdown: dict[str, float] | None = None,
) -> str:
    lines = []
    lines.append("# RiskPulse -- Daily Risk Report")
    lines.append("")
    lines.append(f"Generated: {dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Book: {n_positions} positions across {n_underlyings} underlyings")
    lines.append("")
    lines.append("## 1-Day 99% VaR and Expected Shortfall")
    lines.append("")
    lines.append("| Method | VaR (99%, 1d) | ES / CVaR (99%, 1d) | Portfolio Value | Revalue Time (ms) |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in results:
        lines.append(
            f"| {r.method} | ${r.var:,.0f} | ${r.es:,.0f} | ${r.portfolio_value:,.0f} | {r.elapsed_ms:.2f} |"
        )
    lines.append("")

    if desk_breakdown:
        lines.append("## Per-Desk Gross Exposure")
        lines.append("")
        lines.append("| Desk | Gross Exposure |")
        lines.append("|---|---:|")
        for desk, exposure in sorted(desk_breakdown.items()):
            lines.append(f"| {desk} | ${exposure:,.0f} |")
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Parametric (delta-normal) VaR uses first-order deltas only; it will diverge from "
        "historical/Monte Carlo VaR on the option book because it ignores gamma. This divergence "
        "is expected and is asserted on directly in `tests/test_var_montecarlo.py`."
    )
    lines.append(
        "- Historical simulation and Monte Carlo both fully reprice every option via Black-Scholes "
        "under each scenario (full revaluation, not a delta approximation)."
    )
    return "\n".join(lines)
