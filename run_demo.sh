#!/usr/bin/env bash
# One-command RiskPulse demo: sets up the venv if needed, runs the test
# suite, benchmarks the 500-position revaluation, runs the streaming
# mark-to-market + limit-breach demo, and generates a real risk report and
# a real backtest report.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "Creating virtualenv..."
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing riskpulse (editable) + dev deps..."
pip install -q --upgrade pip
pip install -q -e ".[dev,kafka]"

echo
echo "=== Running test suite ==="
pytest -q

echo
echo "=== Benchmarking 500-position book revaluation ==="
python3 scripts/benchmark_revaluation.py

echo
echo "=== Streaming mark-to-market + limit breach demo ==="
python3 scripts/streaming_demo.py

echo
echo "=== Generating risk report (parametric / historical / Monte Carlo VaR + ES) ==="
python3 scripts/generate_risk_report.py

echo
echo "=== Generating backtest report (Kupiec + Christoffersen) ==="
python3 scripts/generate_backtest_report.py

echo
echo "Done. Reports written to reports_out/, measured timings in BENCHMARK.md."
