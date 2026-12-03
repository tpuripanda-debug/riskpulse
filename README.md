# RiskPulse -- Real-Time Portfolio Risk & VaR Engine

**Live demo:** https://tpuripanda-riskpulse.vercel.app runs this package, unmodified, in the browser via Pyodide: VaR/ES by all three methods and the 750-day Kupiec/Christoffersen backtest. Source for the page is in `web/`.

A real-time portfolio risk engine: three 1-day 99% VaR methods (parametric
delta-normal, historical simulation, 10,000-path Monte Carlo with
Cholesky-correlated shocks) plus Expected Shortfall, a live tick-driven
mark-to-market layer with per-desk exposure limits and instant breach
alerting, and a statistical backtest (Kupiec + Christoffersen) that checks
whether the VaR model is actually calibrated instead of just asserting it.

Built for a Goldman Sachs engineering internship application. Every number
in this README and in `BENCHMARK.md` is a real measurement from this
codebase running on a MacBook Air M4 -- nothing here is hardcoded to make
a resume line true.

## What's actually here

- **Portfolio model** (`src/riskpulse/portfolio.py`): positions across
  desks, two instrument types -- linear equities and non-linear European
  options (priced via Black-Scholes) -- flattened into parallel NumPy
  arrays so the whole book revalues with array operations, never a Python
  loop over positions.
- **Three VaR engines** (`src/riskpulse/var/`):
  - `parametric.py` -- delta-normal: aggregates dollar deltas per
    underlying, `sigma_p = sqrt(w^T Sigma w)`, then the closed-form normal
    VaR/ES formulas. Linear approximation only (no gamma).
  - `historical.py` -- historical simulation: replays every day of
    historical returns as a shock to current spot, **fully repricing**
    every option via Black-Scholes under each scenario (not a delta
    approximation), reads VaR/ES off the empirical P&L tail.
  - `montecarlo.py` -- Monte Carlo: draws 10,000 independent standard
    normal shocks per underlying, correlates them via the Cholesky factor
    of the return covariance matrix (`Sigma = L L^T`, `shocks = Z @ L^T`),
    fully revalues the book per path, reads VaR/ES off the simulated tail.
- **Streaming layer** (`src/riskpulse/streaming/`): a tick simulator
  (correlated GBM increments, same Cholesky factor as the Monte Carlo
  engine) feeds a `StreamingRiskEngine` that marks every position to
  market incrementally, aggregates per-desk gross exposure and delta-normal
  VaR, and raises an edge-triggered alert the instant a limit is first
  crossed. Runs on a zero-dependency in-process broker by default; set
  `RISKPULSE_KAFKA_BROKER=host:port` to route the same code through a real
  Kafka broker (`kafka-python`).
- **Backtest engine** (`src/riskpulse/backtest/`): reconstructs a
  historical underlying price path consistent with the generated return
  series, runs a rolling 250-day historical VaR forecast against realised
  next-day P&L, and scores the resulting exception series with the Kupiec
  proportion-of-failures test and the Christoffersen independence /
  conditional-coverage tests.
- **Persistence** (`src/riskpulse/persistence.py`): SQLAlchemy models for
  positions and ticks; PostgreSQL via `RISKPULSE_DATABASE_URL`, SQLite
  (file or in-memory) fallback otherwise -- used by `tests/test_persistence.py`.
- **pytest suite** (`tests/`, 40 tests): known-answer tests -- Black-Scholes
  against published reference values (S=100,K=100,T=1,r=5%,sigma=20% ->
  call=10.4506, put=5.5735, put-call parity, delta bounds), single-position
  parametric VaR against the closed-form normal formula, historical VaR
  against a manual percentile calculation, Kupiec/Christoffersen LR
  statistics against hand-derived formulas, a persistence round-trip test,
  and a test that explicitly proves delta-normal VaR diverges from
  full-revaluation VaR on a short-gamma option book (the actual point of
  doing full revaluation).

## Methodology / formulas

**Parametric (delta-normal) VaR:** for portfolio dollar-delta vector `w`
(aggregated per underlying) and daily return covariance matrix `Sigma`:

```
sigma_1d   = sqrt(w' Sigma w)
sigma_h    = sigma_1d * sqrt(horizon_days)
VaR_alpha  = z_alpha * sigma_h                      # z_0.99 = 2.326
ES_alpha   = sigma_h * phi(z_alpha) / (1 - alpha)   # analytic normal ES
```

**Historical simulation VaR/ES:** apply each historical day's return as a
shock to current spot, fully reprice the book per scenario, then:

```
VaR_alpha = -quantile(scenario_pnl, 1 - alpha)
ES_alpha  = -mean(scenario_pnl[scenario_pnl <= quantile(scenario_pnl, 1 - alpha)])
```

**Monte Carlo VaR/ES:** `Sigma = L L^T` (Cholesky), draw `Z ~ N(0, I)` of
shape `(10000, n_underlyings)`, correlated shocks `= Z @ L^T`, apply to
spot, fully reprice, same VaR/ES formulas as historical simulation.

**Black-Scholes (European, no dividend):**

```
d1 = (ln(S/K) + (r + 0.5*sigma^2)*T) / (sigma*sqrt(T))
d2 = d1 - sigma*sqrt(T)
call = S*N(d1) - K*e^(-rT)*N(d2)
put  = K*e^(-rT)*N(-d2) - S*N(-d1)
```

**Kupiec POF test:** `LR_pof = -2*ln[ L(p) / L(pi_hat) ]`, chi-square(1
df), where `p` is the VaR model's target exception rate and `pi_hat` is
the observed rate.

**Christoffersen independence test:** first-order Markov chain over the
exception indicator series, `LR_ind = -2*ln[ L(pi) / L(pi01, pi11) ]`,
chi-square(1 df). Conditional coverage: `LR_cc = LR_pof + LR_ind`,
chi-square(2 df).

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,kafka]"
pytest -q                              # 40 passed
```

One command, does everything (tests, benchmark, streaming demo, both reports):

```bash
./run_demo.sh
```

Individual pieces:

```bash
python3 scripts/benchmark_revaluation.py     # writes BENCHMARK.md
python3 scripts/streaming_demo.py            # tick feed -> MTM -> limit breach alerts
python3 scripts/generate_risk_report.py      # writes reports_out/risk_report.md
python3 scripts/generate_backtest_report.py  # writes reports_out/backtest_report.md
```

## Measured timings (MacBook Air M4, see BENCHMARK.md for the full table)

Re-run `scripts/benchmark_revaluation.py` any time to reproduce; these are
not hardcoded. As last measured:

| Benchmark | Mean | P95 |
|---|---:|---:|
| Full Monte Carlo VaR/ES, 10,000 paths, 500 positions | ~92 ms | ~115 ms |
| Revaluation only (shocks + Cholesky + full reprice), 10,000 x 500 | ~83 ms | ~91 ms |
| Historical simulation VaR/ES, 1000 scenarios | ~8 ms | ~8 ms |
| Parametric delta-normal VaR/ES | ~0.2 ms | ~0.2 ms |

Both the full Monte Carlo call and the revaluation-only measurement come in
under the resume's 200ms claim, with headroom (P95 ~115ms vs a 200ms
budget). See `BENCHMARK.md` for the exact run this was generated from.

## What the resume line overclaims -- read this before using it

- "Enforcing per-desk exposure limits and alerting the moment one is
  breached" is real and edge-triggered (alerts fire once on the tick that
  first crosses the limit, not on every subsequent tick), but the demo
  limits are deliberately set below current exposure to *force* a breach
  for demonstration -- that's how any resume-project demo is going to work,
  just be ready to say so if asked.
- The parametric VaR is delta-normal only (no gamma/vega term); it is
  *expected* to diverge from full-revaluation VaR on the option book, and
  the test suite proves that divergence exists rather than hiding it. If
  asked "why do your three VaR numbers differ", that's the honest answer:
  different methods, different assumptions, by design.
- The backtest window uses **synthetically generated but statistically
  realistic** returns (block-correlated multivariate normal with a
  realistic per-sector correlation structure), not real market data --
  say this proactively if asked. The Kupiec/Christoffersen mechanics
  themselves are the real, unmodified academic tests; they'd run
  identically against real market data.
- "10,000-path Monte Carlo" uses independent standard normal shocks
  correlated via a single static Cholesky factor of a synthetic covariance
  matrix -- there is no stochastic volatility, no fat-tailed innovations,
  and no historical-simulation-of-covariance updating. This is a
  standard, defensible risk-engineering simplification, not the full
  breadth of what a real GS risk system would run in production, and is
  described that way here rather than oversold.
- Kafka is optional and untested against a live broker in this repo
  (`kafka-python` is installed and the `KafkaBroker` class is real code,
  but the actual demo runs on the in-process fallback broker since no
  Kafka cluster is available in this environment). If asked, say the
  interface is broker-agnostic and both paths share the same
  `StreamingRiskEngine` code; only the transport differs.
- Same story for PostgreSQL: `persistence.py` is real SQLAlchemy code with
  a passing round-trip test against SQLite, but `run_demo.sh` doesn't call
  it by default (no Postgres instance in this environment) -- set
  `RISKPULSE_DATABASE_URL=postgresql+psycopg2://...` and call
  `save_portfolio`/`save_ticks` to persist for real.
