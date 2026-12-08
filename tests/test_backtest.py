import numpy as np
import pandas as pd
import pytest

from quantai.backtest import month_ends, run_portfolio, run_timing
from quantai.portfolio import equal_weight


def test_timing_uses_yesterdays_exposure():
    idx = pd.bdate_range("2021-01-01", periods=5)
    r = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01], index=idx)
    rf = pd.Series(0.0, index=idx)
    e = pd.Series([1, 1, 0, 0, 1], index=idx, dtype=float)
    out = run_timing(e, r, rf, cost_bps=0)
    # exposure set on day 3 (0) only affects day 4
    assert out.loc[idx[2], "ret"] == pytest.approx(-0.01)
    assert out.loc[idx[3], "ret"] == pytest.approx(0.0)
    assert out.loc[idx[4], "ret"] == pytest.approx(0.0)


def test_timing_charges_costs_on_changes():
    idx = pd.bdate_range("2021-01-01", periods=4)
    r = pd.Series(0.0, index=idx)
    e = pd.Series([1.0, 0.0, 0.0, 1.0], index=idx)
    out = run_timing(e, r, pd.Series(0.0, index=idx), cost_bps=10)
    assert out["ret"].sum() == pytest.approx(-0.001)  # one switch out, still waiting on the switch back in


def test_portfolio_equal_weight_matches_manual_calculation():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.01, (400, 2)), index=idx, columns=["x", "y"])
    res = run_portfolio(rets, equal_weight, start="2020-06-01", lookback=60, cost_bps=0)
    # rebuild the first month by hand: 50/50 at the last May close, then drift
    first = res.returns.index[0]
    me = month_ends(idx)
    month = res.returns.loc[first : me[me > first][0]]
    w = np.array([0.5, 0.5])
    manual = []
    for d in month.index:
        r = rets.loc[d].to_numpy()
        pr = w @ r
        manual.append(pr)
        w = w * (1 + r) / (1 + pr)
    assert np.allclose(month.to_numpy(), manual)


def test_portfolio_waits_for_full_lookback():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rets = pd.DataFrame(0.001, index=idx, columns=["old", "new"])
    rets.loc[: idx[200], "new"] = np.nan  # "new" lists late
    res = run_portfolio(rets, equal_weight, start="2020-03-01", lookback=60, cost_bps=0)
    early = res.weights.loc[: idx[200]]
    assert (early["new"] == 0).all() if "new" in early else True
    assert res.weights.iloc[-1]["new"] == pytest.approx(0.5)
