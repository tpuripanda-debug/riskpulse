# PROGRESS

## Status: complete, all deliverables built and verified

Built from scratch 2026-09-02.

## Done

- [x] Portfolio/position model: desks, equities, European options
      (Black-Scholes, non-linear payoff) -- `src/riskpulse/portfolio.py`,
      `src/riskpulse/pricing.py`
- [x] Parametric (delta-normal) VaR + ES -- `src/riskpulse/var/parametric.py`
- [x] Historical simulation VaR + ES (full revaluation) --
      `src/riskpulse/var/historical.py`
- [x] Monte Carlo VaR + ES, 10,000 paths, Cholesky-correlated shocks --
      `src/riskpulse/var/montecarlo.py`
- [x] Fully vectorised revaluation, no per-position Python loop on the hot
      path -- `PortfolioArrays.revalue()` in `portfolio.py`
- [x] Benchmark script + real measured BENCHMARK.md
- [x] Streaming layer: in-process broker (zero deps) + optional Kafka
      broker via `RISKPULSE_KAFKA_BROKER`, tick simulator, live
      mark-to-market, per-desk exposure/VaR limits, edge-triggered breach
      alerting -- `src/riskpulse/streaming/`
- [x] Backtest engine: rolling 250-day historical VaR vs realised P&L,
      Kupiec POF test, Christoffersen independence + conditional coverage
      tests -- `src/riskpulse/backtest/`
- [x] SQLAlchemy persistence layer (PostgreSQL via RISKPULSE_DATABASE_URL,
      SQLite fallback / in-memory for tests) -- `src/riskpulse/persistence.py`
- [x] pytest suite, 40 tests, known-answer tests for Black-Scholes,
      parametric VaR, Kupiec/Christoffersen LR stats, the
      delta-normal-vs-full-revaluation divergence property, and a
      persistence round-trip test
- [x] `run_demo.sh` -- one command, runs everything end to end
- [x] README.md (methodology, formulas, measured timings, honest
      overclaim notes)
- [x] git repo initialised, local commits only, no remote

## Measured (see BENCHMARK.md for the authoritative numbers)

- Full Monte Carlo VaR/ES (10,000 paths, 500 positions): ~92ms mean, well
  under the resume's 200ms claim.
- All 40 tests pass.
- Backtest on the 750-day synthetic window: 10/750 exceptions (1.33% vs
  1.00% target), not rejected by Kupiec or Christoffersen at 5%.

## Known simplifications (also documented in README "overclaims" section)

- Market data is synthetic (block-correlated multivariate normal), not
  live/real market data.
- Monte Carlo uses a static covariance matrix and normal shocks -- no
  stochastic vol, no fat tails.
- Options are priced with a fixed per-instrument implied vol (no vol
  surface, no smile).
- Kafka path is real code (KafkaBroker) but untested against a live
  cluster in this environment; the demo runs on the in-process fallback.
- Persistence layer is real SQLAlchemy code and is tested against SQLite,
  but the demo scripts (streaming_demo.py, generate_*_report.py) run
  in-memory and don't call it by default -- it's proven correct
  (test_persistence.py) but not wired into the default demo path.

## Next (not required by the resume claims, parked here if ever revisited)

- Real market data connector (e.g. yfinance) as an alternative to the
  synthetic generator.
- Wire the SQLAlchemy persistence layer into the default demo path
  (save_portfolio/save_ticks currently proven correct in tests but not
  called from run_demo.sh).
- Vol surface / smile for option marks instead of flat per-instrument vol.
