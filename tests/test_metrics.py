import numpy as np
import pandas as pd
import pytest

from quantai.metrics import holm, sharpe_difference, stationary_bootstrap_indices, summary


def test_summary_on_constant_growth():
    noise = np.random.default_rng(0).normal(0, 1e-6, 504)
    r = pd.Series(0.0004 + noise, index=pd.bdate_range("2020-01-01", periods=504))
    s = summary(r)
    assert s["cagr"] == pytest.approx(1.0004**252 - 1, rel=1e-3)
    assert s["max_dd"] > -1e-4


def test_bootstrap_indices_are_valid_and_mostly_contiguous():
    idx = stationary_bootstrap_indices(1000, 50, mean_block=20, rng=np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 1000
    steps = np.diff(idx, axis=1)
    assert ((steps == 1) | (steps == -999)).mean() > 0.9


def test_sharpe_difference_of_identical_series_is_zero():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 1000))
    d = sharpe_difference(r, r, n_boot=100)
    assert d["diff"] == 0 and d["p"] == 1.0


def test_holm():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03, "d": np.nan})
    adj = holm(p)
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)
    assert np.isnan(adj["d"])
