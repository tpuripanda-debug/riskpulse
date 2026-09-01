# RiskPulse -- Measured Benchmark

These are real wall-clock timings measured by `scripts/benchmark_revaluation.py` on the machine noted below. Nothing here is hardcoded; re-run the script to reproduce.

- Machine: macOS-26.3.1-arm64-arm-64bit-Mach-O
- Processor: arm
- Python: 3.14.6
- Book: 500 positions (350 equity, 150 European option) across 50 underlyings
- Repetitions per measurement: 30 (after 5 warm-up runs)

| Benchmark | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Monte Carlo (10,000 paths, full VaR+ES calc) | 92.07 | 88.34 | 80.36 | 144.78 | 114.84 |
| Historical simulation (1000 scenarios, full VaR+ES calc) | 7.74 | 7.70 | 7.35 | 8.47 | 8.39 |
| Parametric delta-normal (full VaR+ES calc) | 0.20 | 0.20 | 0.19 | 0.24 | 0.22 |
| Revaluation only: 500 positions x 10,000 MC paths (shock draw + Cholesky + full reprice) | 83.36 | 82.35 | 79.94 | 92.59 | 91.07 |

## Resume-line claim check

- Full Monte Carlo VaR/ES (10,000 paths, 500 positions, quantile + tail-mean included): **92.07 ms mean** -> UNDER the 200ms claim.
- Revaluation only (shock draw + Cholesky correlation + full 500-position reprice, 10,000 paths, no VaR/ES post-processing): **83.36 ms mean** -> UNDER the 200ms claim.

Both are measured directly against the resume's own wording ("revaluing a 500-position book in under 200ms") -- the number that matters is the full VaR/ES call, since that is what 'computed VaR' means end to end.
