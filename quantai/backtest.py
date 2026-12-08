"""Two backtesters.

run_timing      one risky asset plus cash, exposure changes daily
run_portfolio   a long-only book over many stocks, rebalanced monthly

Timing convention in both: a decision made with data up to the close of day t
earns the return of day t+1. Costs are charged on the day the trade happens,
in basis points of the value traded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


def run_timing(
    exposure: pd.Series,
    asset_ret: pd.Series,
    rf: pd.Series,
    cost_bps: float = 2.0,
) -> pd.DataFrame:
    """Daily return of holding ``exposure`` in the asset and the rest in cash.

    exposure[t] is set at the close of t and applied to day t+1. Exposure above
    1 is financed at the cash rate (no borrowing spread, which flatters the
    levered rules a little).
    """
    idx = asset_ret.index
    e = exposure.reindex(idx).ffill().shift(1)
    rf = rf.reindex(idx).fillna(0.0)
    trade = e.diff().abs()
    trade.iloc[0] = e.iloc[0] if pd.notna(e.iloc[0]) else 0.0
    gross = e * asset_ret + (1 - e) * rf
    net = gross - trade.fillna(0.0) * cost_bps / 1e4
    out = pd.DataFrame({"ret": net, "gross": gross, "exposure": e, "turnover": trade, "rf": rf})
    return out.dropna(subset=["ret"])


@dataclass
class PortfolioResult:
    returns: pd.Series  # daily net returns
    gross: pd.Series  # daily returns before costs
    weights: pd.DataFrame  # target weights at each rebalance
    turnover: pd.Series  # one-way turnover at each rebalance
    n_assets: pd.Series = field(default_factory=pd.Series)


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).last().values)


def run_portfolio(
    rets: pd.DataFrame,
    allocator: Callable[..., pd.Series],
    start: str,
    end: str | None = None,
    lookback: int = 252,
    cost_bps: float = 10.0,
    allocator_kwargs: dict | None = None,
    extra_inputs: Callable[[pd.Timestamp, list[str]], dict] | None = None,
) -> PortfolioResult:
    """Monthly rebalanced long-only book.

    On each month-end the eligible universe is every stock with ``lookback``
    complete daily returns up to and including that day. ``extra_inputs`` can
    supply date-dependent arguments to the allocator (for example momentum
    scores for Black-Litterman); it is only given the rebalance date.
    """
    allocator_kwargs = allocator_kwargs or {}
    rets = rets.loc[:end] if end else rets
    days = rets.index[rets.index >= start]
    rebal = set(month_ends(rets.index))

    w = pd.Series(dtype=float)  # current (drifted) weights
    daily_net, daily_gross = {}, {}
    target_log, turnover_log, n_log = {}, {}, {}
    pending_cost = 0.0

    # the first book is bought on the last month-end before `start`
    prior = [d for d in rebal if d < pd.Timestamp(start)]
    first = max(prior) if prior else days[0]
    loc = {d: i for i, d in enumerate(rets.index)}

    for d in rets.index[rets.index >= first]:
        # 1. earn today's return on yesterday's holdings
        if len(w) and d >= days[0]:
            r = rets.loc[d, w.index].fillna(0.0)
            pr = float((w * r).sum())
            daily_gross[d] = pr
            daily_net[d] = pr - pending_cost
            pending_cost = 0.0
            w = w * (1 + r) / (1 + pr)
        elif d >= days[0]:
            daily_gross[d] = daily_net[d] = 0.0

        # 2. rebalance at the close
        if d in rebal:
            i = loc[d]
            window = rets.iloc[max(0, i - lookback + 1) : i + 1]
            ok = window.notna().all() & (len(window) == lookback)
            names = list(window.columns[ok])
            if len(names) < 2:
                continue
            kwargs = dict(allocator_kwargs)
            if extra_inputs is not None:
                kwargs.update(extra_inputs(d, names))
            target = allocator(window[names], **kwargs)
            union = target.index.union(w.index)
            tv = float((target.reindex(union, fill_value=0) - w.reindex(union, fill_value=0)).abs().sum())
            # cost is paid out of the next day's return
            pending_cost = tv * cost_bps / 1e4
            w = target[target > 0]
            target_log[d] = target
            turnover_log[d] = tv
            n_log[d] = len(names)

    net = pd.Series(daily_net).sort_index()
    gross = pd.Series(daily_gross).sort_index()
    weights = pd.DataFrame(target_log).T.sort_index().fillna(0.0)
    return PortfolioResult(
        returns=net,
        gross=gross,
        weights=weights,
        turnover=pd.Series(turnover_log).sort_index(),
        n_assets=pd.Series(n_log).sort_index(),
    )


def wealth(returns: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1 + returns.fillna(0)).cumprod()


def annual_turnover(turnover: pd.Series, n_days: int) -> float:
    years = n_days / 252
    return float(turnover.sum() / years) if years > 0 else np.nan
