# Methodology

Details that did not fit in the README. File and function names point to
where each piece lives.

## Data

| source | what | period used | notes |
|---|---|---|---|
| [Pubmarks/datasets](https://github.com/Pubmarks/datasets) | daily OHLCV for 19 tech stocks | 2007-2026 | split-adjusted, not dividend-adjusted |
| [SteelCerberus/us-market-data](https://github.com/SteelCerberus/us-market-data) | S&P 500 total return and a cash rate | 1990-2025 | SPY prices since mid-2023; ends 2025-12-19 |
| [datasets/finance-vix](https://github.com/datasets/finance-vix) | CBOE VIX close | 1990-2025 | |

Daily stock returns beyond -75% or +300% are treated as bad data and set to
missing (`data.simple_returns`). It is a guard against missed split
adjustments; none of the 19 current files trips it.

The cash series stops before the stock files do. For the last few months of
2026 the last known daily cash return is carried forward
(`data.cash_rate_for`).

## Study 1: market timing with regimes

Observations are two numbers per day: the log return of the S&P 500 and the
log of the VIX close. Both are standardised with the mean and standard
deviation of the training sample.

A Gaussian HMM with full covariances is fitted with hmmlearn (EM, best of 5
random starts by log-likelihood). After every fit the states are sorted by
the variance of the return column, so state 0 is always the calm one. Without
this, label switching between refits makes the strategy flip its meaning
from one year to the next.

Refits happen on the first trading day of every year from 1997, on all data
from 1990 up to the day before. Within the year the parameters are frozen and
`regimes.filtered_probabilities` computes P(state | data up to t) with the
forward recursion only.

Rules (exposure decided at the close of t, earned on t+1, rest in cash):

| rule | exposure |
|---|---|
| buy_and_hold | 1 |
| vol_target | 15% / 21-day realised vol, capped at 1.5 |
| vol_target_no_leverage | same, capped at 1.0 |
| trend_200d | 1 if the index closes above its 200-day average, else 0 |
| hmm2_calm | P(calm) from the 2-state model |
| hmm3_not_stressed | 1 - P(stressed) from the 3-state model |
| hmm3_x_vol_target | product of the two above |
| static_mix_same_exposure | constant, equal to the average exposure of hmm2_calm |

Costs are 2 bp per unit of exposure traded, which is about right for SPY or
index futures. Levered exposure is financed at the cash rate with no spread.

## Study 2: portfolio construction

Universe: the 19 stocks in `configs/default.yaml`. A stock enters once it
has 252 complete daily returns. That gives 15 names at the start of 2008 and
all 19 from the end of 2020.

On the last trading day of each month every allocator gets the trailing 252
days of returns for the eligible names and returns weights. The book drifts
with prices until the next month-end. Trading costs of 10 bp on the value
traded are charged the next day.

| allocator | inputs | notes |
|---|---|---|
| equal_weight | none | |
| inverse_vol | volatilities | |
| min_variance | Ledoit-Wolf covariance | long-only, 25% cap |
| mean_variance | sample mean and sample covariance | long-only, 25% cap, risk aversion 3 |
| risk_parity | Ledoit-Wolf covariance | equal risk contribution, cyclical coordinate descent |
| hrp | sample covariance and correlation | single-linkage clustering, recursive bisection |
| black_litterman | Ledoit-Wolf covariance, 12-1 momentum | equal-weight prior, one absolute view per stock |

## Statistics

Sharpe ratios use returns in excess of cash. Confidence intervals and
p-values come from a stationary bootstrap with mean block length 21 days and
2,000 draws (`metrics.sharpe_ci`, `metrics.sharpe_difference`). Differences
are tested on the same days with the same resampled indices for both
strategies, so their correlation is kept. Each study tests several rules
against one benchmark, so the p-values also get a Holm correction.

## Reproducing

```bash
python scripts/download_data.py
python scripts/run_regime_study.py      # about 7 minutes
python scripts/run_portfolio_study.py   # about 10 minutes
```

`--quick` on either script cuts restarts and bootstrap draws for a fast
check. Results are deterministic for a given data snapshot; the price files
are updated daily upstream, so later downloads will move the last decimals.
