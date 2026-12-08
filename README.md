# QuantAI: regime models and portfolio construction, tested walk-forward

Two questions that come up in almost every quant trading project, tested on
real data with no look-ahead, after costs, and with confidence intervals:

1. Can a hidden Markov regime model tell you when to be out of the stock
   market? (S&P 500 and VIX, 1990-2025, tested 1997-2025.)
2. Does portfolio optimisation (minimum variance, Markowitz, risk parity, HRP,
   Black-Litterman) beat simply holding every stock in equal weights?
   (19 large-cap tech stocks, tested 2008-2026.)

The code is a small Python package (`quantai/`) with the models, a backtester,
the statistics, 30 tests and a FastAPI service that serves the regime estimate
and builds portfolios on request.

## Short version

- The regime model helps with drawdowns and hurts the Sharpe ratio a bit.
  Staying invested only in the "calm" regime cut the worst loss from
  -55% to -16% but also cut the Sharpe ratio from 0.47 to 0.40. A constant
  47% stock / 53% cash mix has the same average exposure and keeps the 0.47.
- Fitting the HMM the usual way (hmmlearn's `predict_proba` on the full
  sample) doubles the Sharpe ratio of the same rule to 0.98. That number is
  fake: forward-backward smoothing uses future data. The smoothed and the
  honest signal disagree on only 3.8% of days, and those days are worth the
  whole difference.
- Volatility targeting and a 200-day trend rule did a little better than buy
  and hold (Sharpe 0.52 and 0.49 against 0.47). None of the eight timing
  rules is significantly different from buy and hold (smallest bootstrap
  p = 0.52).
- No optimiser beat 1/N on the stock universe in a way the data can confirm.
  Minimum variance lost to it in every test (Sharpe 0.68 vs 0.88, and lower
  in all 19 leave-one-stock-out runs). Markowitz with the sample mean came out
  on top (0.93), but the gap is not significant (p = 0.64), it disappears
  when NFLX or NVDA is left out, and it trades 7.5 times as much as 1/N.
- Putting the 3-state regime filter on top of the equal-weight book kept
  its Sharpe ratio (0.93 to 0.94) and roughly halved the maximum drawdown
  (-48% to -26%), at the cost of about a third of the return.

## Study 1: regime timing on the S&P 500

![S&P 500 with the filtered stressed regime shaded](results/figures/regime_probabilities.png)

### Setup

Each day is described by two numbers: the S&P 500 log return and the log of
the VIX. A Gaussian HMM with 2 or 3 states is fitted to these. The model is
refit at the start of each year on all earlier data (expanding window, from
1990), and during the year the state probabilities come from the forward
filter only, so the estimate for day t uses nothing after day t
(`quantai/regimes.py`). States are sorted by return volatility after every
fit, so "state 0" means calm in every year.

A rule picks an exposure at the close and earns it the next day, with the
rest in cash at the T-bill rate. Costs are 2 bp per unit traded.

### Results, 1997-01 to 2025-12, after costs

| rule | CAGR | vol | Sharpe [95% CI] | max DD | avg exposure | p vs B&H |
|---|---:|---:|---|---:|---:|---:|
| buy and hold | 9.9% | 19.5% | 0.47 [0.15, 0.79] | -55% | 1.00 | |
| vol target 15% (max 1.5x) | 9.4% | 15.5% | 0.52 [0.18, 0.83] | -46% | 1.05 | 0.52 |
| vol target, no leverage | 8.5% | 13.6% | 0.51 [0.17, 0.83] | -43% | 0.86 | 0.53 |
| 200-day moving average | 7.6% | 12.1% | 0.49 [0.15, 0.84] | -24% | 0.74 | 0.88 |
| HMM 2-state, P(calm) | 4.9% | 7.2% | 0.40 [0.06, 0.75] | -16% | 0.47 | 0.74 |
| HMM 3-state, 1 - P(stressed) | 6.0% | 9.4% | 0.44 [0.09, 0.78] | -19% | 0.61 | 0.86 |
| HMM 3-state x vol target | 6.7% | 11.4% | 0.43 [0.10, 0.75] | -21% | 0.77 | 0.83 |
| static mix, 47% stocks | 6.2% | 9.1% | 0.47 [0.15, 0.79] | -29% | 0.47 | |

Confidence intervals and p-values come from a stationary bootstrap (block
length 21 days, 2,000 draws). The Holm-adjusted p-values are all 1.0. Full
table: [regime_timing.csv](results/tables/regime_timing.csv).

The HMM rules should be compared with the static mix in the last row. Both hold stocks 47% of the time on average. The HMM version
has a lower Sharpe ratio but a much smaller worst loss (-16% vs -29%),
because it is out of the market for most of 2008 and early 2020. The model
works as a drawdown control. As a return forecaster it is poor.

The table of returns by regime explains why
([regime_state_stats.csv](results/tables/regime_state_stats.csv)). The day
after a "stressed" reading, the market has on average returned more than
after a calm one (13.6% vs 8.6% annualised) but with more than twice the
volatility (24.7% vs 10.8%). The model finds high-volatility periods. It
does not find periods with low returns. Big rebounds happen inside stressed
regimes, and being in cash for them is what costs the HMM rules their
Sharpe ratio.

The 3-state result depends a little on the random start of EM: across four
seeds the Sharpe ratio ranges from 0.44 to 0.48
([regime_seed_robustness.csv](results/tables/regime_seed_robustness.csv)).

### How much look-ahead is worth

![Sharpe ratio of the same rule with and without look-ahead](results/figures/regime_lookahead.png)

The same "invest when calm" rule, with the regime probabilities computed
three ways ([regime_lookahead.csv](results/tables/regime_lookahead.csv)):

| how the probabilities were computed | Sharpe | max DD | days that differ from the tradeable signal |
|---|---:|---:|---:|
| refit yearly, forward filter (tradeable) | 0.40 | -16% | 0% |
| one fit on 1990-2025, forward filter | 0.37 | -15% | 1.3% |
| one fit on 1990-2025, forward-backward smoothing | 0.98 | -8% | 3.8% |

Fitting the parameters on the full sample barely matters. Smoothing is what
breaks the backtest: it moves each regime switch a few days earlier, to just
before the move that caused it. A Sharpe ratio near 1 for a market-timing rule
on the S&P 500 is a good reason to look for this bug. `predict_proba` and
`predict` in hmmlearn both smooth, and many public regime-switching backtests
use them.

## Study 2: portfolio construction on tech stocks

### Setup

The universe is 19 large tech names: AAPL, MSFT, NVDA, GOOG, META, TSLA, NFLX,
ADBE, CRM, ORCL, INTU, ACN, QCOM, LRCX, TSM, SAP, RMD, DELL and UBER. A stock
is eligible once it has a full year of returns (15 names in 2008, 19 by the
end of 2020). Every month-end each allocator gets the past 252 days of daily
returns and sets long-only weights with a 25% cap per stock. The book drifts
until the next month-end. Costs are 10 bp of the value traded.

| allocator | idea |
|---|---|
| equal_weight | 1/N |
| inverse_vol | weight proportional to 1 / volatility |
| min_variance | minimum variance, Ledoit-Wolf shrunk covariance |
| mean_variance | Markowitz with the sample mean and sample covariance |
| risk_parity | equal risk contribution from every stock |
| hrp | Hierarchical Risk Parity (López de Prado 2016) |
| black_litterman | equal-weight prior plus a momentum view on each stock |

### Results, 2008-01 to 2026-12, after costs

![Growth of $1 for each allocator](results/figures/portfolio_equity_curves.png)

| allocator | CAGR | vol | Sharpe [95% CI] | diff vs 1/N | p (Holm) | max DD | traded per year | effective N |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| equal_weight | 22.2% | 24.8% | 0.88 [0.45, 1.32] | | | -48% | 0.8x | 17.4 |
| inverse_vol | 19.6% | 23.6% | 0.82 [0.40, 1.26] | -0.06 | 0.11 | -46% | 0.8x | 16.4 |
| min_variance | 14.5% | 21.2% | 0.68 [0.28, 1.13] | -0.20 | 0.25 | -41% | 2.2x | 6.8 |
| mean_variance | 29.4% | 31.3% | 0.93 [0.48, 1.39] | +0.06 | 1.00 | -52% | 5.7x | 4.4 |
| risk_parity | 20.2% | 23.5% | 0.84 [0.42, 1.28] | -0.03 | 0.46 | -46% | 0.8x | 16.4 |
| hrp | 18.8% | 22.5% | 0.81 [0.40, 1.26] | -0.06 | 0.51 | -43% | 1.8x | 13.5 |
| black_litterman | 22.8% | 25.6% | 0.87 [0.44, 1.33] | -0.00 | 1.00 | -48% | 2.5x | 14.0 |

"Traded per year" is the value bought plus sold per year as a multiple of
the book. "Effective N" is 1 / sum(w²), averaged over rebalances.

What I take from this:

1. The 1/N result from DeMiguel, Garlappi and Uppal (2009) holds here. With
   one year of daily data and 15-19 correlated stocks, nothing that
   estimates a covariance matrix improved the Sharpe ratio. 1/N stays ahead
   of minimum variance, inverse vol, risk parity and HRP with costs from 0 to
   50 bp and with 6, 12 or 24 month lookbacks
   ([portfolio_sensitivity.csv](results/tables/portfolio_sensitivity.csv)).
   Markowitz ties 1/N at 50 bp and drops to 0.81 with a 24-month window.
2. Minimum variance did what it is built to do (lowest volatility, smallest
   drawdown) but gave up more return than it saved in risk. It piles into
   the few low-volatility names: effective N of 6.8 out of 17, with AAPL
   (at the 25% cap), RMD and NFLX at the top of the latest book. Dividends
   are missing from the price data, which hurts it a little since it leans to the steadier
   payers, but not enough to close a 0.2 gap in Sharpe.
3. Markowitz with the sample mean is the textbook example of error
   maximisation, and it still came first. In this sample the past year's
   average return is mostly momentum, and the universe was picked in 2026
   from companies that are large today, so chasing past winners is rewarded
   by construction. Leaving out one stock at a time shows how fragile it is
   ([portfolio_leave_one_out.csv](results/tables/portfolio_leave_one_out.csv)):
   its lead over 1/N falls from +0.06 to +0.001 without NFLX and +0.008
   without NVDA.
4. Risk parity and HRP land between 1/N and minimum variance. Most of these
   stocks have similar volatility, so spreading risk evenly ends up close
   to spreading capital evenly, and risk parity's weights stay near 1/N.

Sharpe ratios by sub-period
([portfolio_subperiods.csv](results/tables/portfolio_subperiods.csv)):

| allocator | 2008-12 | 2013-19 | 2020-26 |
|---|---:|---:|---:|
| equal_weight | 0.51 | 1.51 | 0.78 |
| min_variance | 0.52 | 1.30 | 0.42 |
| mean_variance | 0.46 | 1.45 | 0.87 |
| risk_parity | 0.53 | 1.47 | 0.71 |
| hrp | 0.56 | 1.42 | 0.65 |

HRP and risk parity were slightly ahead in 2008-2012, the one stretch with a
real bear market. Minimum variance falls apart after 2020.

### Regime filter on top of the stock book

The 3-state regime probability from Study 1 sets the share of the book held
(the rest in cash). Overlay trades cost 2 bp, as if done with index futures.
The market data ends on 2025-12-19, so this comparison does too
([portfolio_regime_overlay.csv](results/tables/portfolio_regime_overlay.csv)).

| book | Sharpe | with filter | max DD | with filter | CAGR | with filter |
|---|---:|---:|---:|---:|---:|---:|
| equal_weight | 0.93 | 0.94 | -48% | -26% | 23.7% | 14.9% |
| min_variance | 0.76 | 0.73 | -41% | -26% | 16.3% | 10.0% |
| risk_parity | 0.90 | 0.91 | -46% | -26% | 21.9% | 13.6% |
| hrp | 0.87 | 0.86 | -43% | -24% | 20.3% | 12.4% |

The same pattern as on the index: risk-adjusted return about unchanged,
drawdown roughly halved, average exposure 70%.

## Limitations

- Survivorship and hindsight. The 19 stocks are companies that are large
  today. A 22% CAGR for 1/N is not a forecast of anything. The comparisons
  between allocators are more trustworthy than the absolute numbers, but the
  hindsight still favours rules that chase past winners (see point 3 above).
- Prices are split-adjusted but not dividend-adjusted, so stock returns are
  understated by roughly their dividend yield (0-2% a year for these names).
- One market, one universe. Regime timing on bonds, commodities or other
  equity markets may look different. I had no free source of daily data for
  those that I could check.
- Levered vol targeting borrows at the T-bill rate with no spread, which is
  generous.
- Two HMM features only. Credit spreads or the yield curve might separate
  the regimes better; I wanted a model whose inputs anyone can download.

## Running it

```bash
pip install -r requirements-dev.txt
python scripts/download_data.py        # ~6 MB into data/raw/
python scripts/run_regime_study.py     # ~7 min
python scripts/run_portfolio_study.py  # ~10 min
pytest -q
```

Both study scripts take `--quick` for a fast pass with fewer EM restarts and
bootstrap draws and writes to `results/quick/`. On Windows the same commands work in PowerShell; `make` is
optional.

### API

```bash
uvicorn quantai.api:app --port 8000     # or: docker compose up --build
```

| endpoint | what it returns |
|---|---|
| `GET /health` | status and number of cached tickers |
| `GET /methods` | allocator names |
| `GET /regime/latest` | latest filtered regime probabilities |
| `GET /results/{table}` | any table from `results/tables` as JSON |
| `POST /portfolio/optimize` | weights, risk contributions and expected vol |

```bash
curl -X POST localhost:8000/portfolio/optimize \
  -H "Content-Type: application/json" \
  -d '{"tickers": ["AAPL", "MSFT", "NVDA", "GOOG"], "method": "hrp", "lookback": 252}'
```

The API works from the downloaded files. It does not pull live prices and
does not place orders.

## Layout

```
quantai/
  data.py        loaders for the three data sources
  features.py    realised / EWMA / Garman-Klass volatility, momentum, trend
  regimes.py     HMM fit, forward filter, smoother, walk-forward refits
  portfolio.py   the seven allocators and risk contributions
  backtest.py    timing backtest and monthly portfolio backtest
  metrics.py     performance stats, stationary bootstrap, Holm correction
  api.py         FastAPI app
scripts/         download, the two studies
tests/           pytest, all on synthetic data
results/         tables and figures from the last full run
docs/            methodology and working notes
```

More detail on each choice is in [docs/methodology.md](docs/methodology.md),
and the things that went wrong along the way are in
[docs/notes.md](docs/notes.md).

## References

- Ang, A. and Bekaert, G. (2002). International asset allocation with regime shifts. *Review of Financial Studies*, 15(4).
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5).
- Griveau-Billion, T., Richard, J.-C. and Roncalli, T. (2013). A fast algorithm for computing high-dimensional risk parity portfolios. arXiv:1311.4057.
- He, G. and Litterman, R. (1999). The intuition behind Black-Litterman model portfolios. Goldman Sachs.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2).
- Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5).
- López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management*, 42(4).
- Maillard, S., Roncalli, T. and Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4).
- Michaud, R. (1989). The Markowitz optimization enigma: is 'optimized' optimal? *Financial Analysts Journal*, 45(1).
- Moreira, A. and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4).
- Politis, D. and Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).

## License

MIT. See [LICENSE](LICENSE).
