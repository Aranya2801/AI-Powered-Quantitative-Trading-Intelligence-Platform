# Working notes

Things I tried, got wrong, or changed my mind about while building this.
Roughly in the order they happened.

## Scope

The first README in this repo described a much larger platform: a React
dashboard, a nine-model deep learning ensemble, an LLM assistant, Kubernetes
manifests. None of it existed yet. I cut it back to two questions I could
answer properly with free data, and wrote the code and tests for those. A
smaller project with numbers I can defend is more useful to me than a big
one I can't.

Return forecasting with deep models is covered in my
[Stock-Price-Prediction](https://github.com/Aranya2801/Stock-Price-Prediction)
repo, so this one deliberately stays away from it and looks at what happens
after you have (or don't have) a forecast: how much to hold, and in what mix.

## The look-ahead problem

The usual way to get regime probabilities out of hmmlearn is
`model.predict_proba(X)`. It runs the forward-backward algorithm, so each
day's probability is conditioned on the whole series, future included. With
those probabilities "hold the S&P 500 only in the calm regime" shows a
Sharpe ratio of 0.98, about double buy and hold. I wrote the forward filter
by hand (`regimes.filtered_probabilities`) and added a test that the
filtered probabilities up to day t don't change when more data is appended,
while the smoothed ones do.

The leaky version stays in the study on purpose, because the size of the
effect is the most useful result in the project.

## Label switching

EM returns the states in arbitrary order. Refit once a year, "state 0" could
be the calm regime one year and the volatile one the next, and the rule
would flip from risk-on to risk-off every January for no reason. The states
are sorted by the variance of the return column after every fit to stop
that.

## Why VIX and not only returns

I fitted a 2-state model on S&P 500 returns alone (1990-2025) to compare.
Its stressed state has an expected duration of about 31 trading days and the
filtered signal switches about 14 times a year. Adding log VIX gives the
model a slow-moving variable: expected durations go up to roughly 3-8
months for the 2-state model and the signal switches about 4 times a year,
which keeps trading costs down.

## Data

I couldn't get Yahoo Finance or FRED from my environment, so everything
comes from public GitHub repos (links in methodology.md). The stock prices
are split-adjusted but not dividend-adjusted. I checked for missed splits
by flagging daily moves beyond -75% / +300%; none showed up in the current
files.

The market file ends on 2025-12-19 while the stock files go to December
2026. Rather than invent data, the regime overlay comparison simply stops at
2025-12-19.

## Black-Litterman without market caps

There is no free market-cap history for these stocks, so the prior is the
return vector under which equal weights would be optimal. That makes BL a
"1/N plus momentum tilts" allocator, and with the view strength I used
(2% per standard deviation of momentum) it ended up almost identical to 1/N.
I did not tune the view strength on the results; doing that and reporting
the best value would be exactly the kind of overfitting the significance
tests are there to catch.

## Bootstrap

Building the stationary bootstrap with three (draws x days) matrices at once
would need about 430 MB for the 29-year market series, so it draws the
jumps one column at a time and keeps only the index matrix (int32).

## Things I'd do next

- A broader and survivor-free universe (needs delisted stocks, which I don't
  have a free source for).
- Regimes for other asset classes, and using regime probabilities to switch
  between allocators instead of just scaling exposure.
- The studentised Ledoit-Wolf (2008) Sharpe test instead of the percentile
  bootstrap.
