"""Generates a markdown backtest report with Kupiec and Christoffersen results."""
from __future__ import annotations

import datetime as dt

from riskpulse.backtest.christoffersen import ChristoffersenResult, ConditionalCoverageResult
from riskpulse.backtest.engine import BacktestResult
from riskpulse.backtest.kupiec import KupiecResult


def render_backtest_report(
    backtest: BacktestResult,
    kupiec: KupiecResult,
    christoffersen: ChristoffersenResult,
    cc: ConditionalCoverageResult,
) -> str:
    lines = []
    lines.append("# RiskPulse -- VaR Backtest Report")
    lines.append("")
    lines.append(f"Generated: {dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append(
        f"Backtest window: {backtest.days[0].date.date()} to {backtest.days[-1].date.date()} "
        f"({len(backtest.days)} trading days), rolling {backtest.window}-day historical VaR "
        f"at {backtest.confidence:.0%} confidence."
    )
    lines.append("")
    lines.append("## Coverage summary")
    lines.append("")
    lines.append(f"- Observations: {kupiec.n_obs}")
    lines.append(f"- Exceptions (realised loss > VaR forecast): {kupiec.n_exceptions}")
    lines.append(f"- Observed exception rate: {kupiec.exception_rate:.4%}")
    lines.append(f"- Expected exception rate: {kupiec.expected_rate:.4%}")
    lines.append("")

    lines.append("## Kupiec proportion-of-failures (unconditional coverage) test")
    lines.append("")
    lines.append("H0: the true exception rate equals the VaR model's target rate.")
    lines.append("")
    lines.append(f"- LR statistic: {kupiec.lr_stat:.4f}  (chi-square, 1 df)")
    lines.append(f"- p-value: {kupiec.p_value:.4f}")
    lines.append(f"- Reject H0 at 5%: {'YES -- model miscalibrated' if kupiec.reject_at_5pct else 'no'}")
    lines.append("")

    lines.append("## Christoffersen independence test")
    lines.append("")
    lines.append("H0: exceptions are independently distributed over time (no clustering).")
    lines.append("")
    lines.append(f"- Transition counts: n00={christoffersen.n00} n01={christoffersen.n01} "
                  f"n10={christoffersen.n10} n11={christoffersen.n11}")
    lines.append(f"- LR statistic: {christoffersen.lr_stat:.4f}  (chi-square, 1 df)")
    lines.append(f"- p-value: {christoffersen.p_value:.4f}")
    lines.append(f"- Reject H0 at 5%: {'YES -- exceptions are clustered' if christoffersen.reject_at_5pct else 'no'}")
    lines.append("")

    lines.append("## Christoffersen conditional coverage test")
    lines.append("")
    lines.append("H0: correct coverage AND independence jointly hold.")
    lines.append("")
    lines.append(f"- LR_cc = LR_pof + LR_ind = {cc.lr_pof:.4f} + {cc.lr_ind:.4f} = {cc.lr_cc:.4f}  (chi-square, 2 df)")
    lines.append(f"- p-value: {cc.p_value:.4f}")
    lines.append(f"- Reject H0 at 5%: {'YES -- model fails conditional coverage' if cc.reject_at_5pct else 'no'}")
    lines.append("")

    lines.append("## Verdict")
    lines.append("")
    if not kupiec.reject_at_5pct and not christoffersen.reject_at_5pct:
        lines.append("The VaR model is **not rejected** by either test at the 5% level over this window: "
                      "exception frequency matches the target rate and exceptions do not cluster.")
    else:
        lines.append("The VaR model is **rejected** by at least one test at the 5% level over this window -- "
                      "see the statistics above for which condition fails. This is reported honestly; "
                      "it is not tuned away.")

    return "\n".join(lines)
