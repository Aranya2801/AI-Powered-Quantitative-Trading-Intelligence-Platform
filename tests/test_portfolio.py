import numpy as np
import pandas as pd
import pytest

from quantai.portfolio import (
    ALLOCATORS,
    black_litterman,
    hrp,
    min_variance,
    risk_contributions,
    risk_parity,
    shrunk_cov,
)


@pytest.mark.parametrize("name", sorted(ALLOCATORS))
def test_weights_are_long_only_and_sum_to_one(name, returns):
    w = ALLOCATORS[name](returns)
    assert list(w.index) == list(returns.columns)
    assert (w >= -1e-10).all()
    assert w.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["min_variance", "mean_variance", "black_litterman"])
def test_cap_is_respected(name, returns):
    w = ALLOCATORS[name](returns, cap=0.3)
    assert w.max() <= 0.3 + 1e-6


def test_min_variance_uncorrelated_is_inverse_variance():
    rng = np.random.default_rng(0)
    r = pd.DataFrame({"x": rng.normal(0, 0.01, 20000), "y": rng.normal(0, 0.02, 20000)})
    w = min_variance(r, cap=1.0, shrink=False)
    # inverse variance: 1/1 vs 1/4 -> 0.8 / 0.2
    assert w["x"] == pytest.approx(0.8, abs=0.02)


def test_risk_parity_equalises_risk_contributions(returns):
    w = risk_parity(returns)
    rc = risk_contributions(w, shrunk_cov(returns))
    assert rc.max() - rc.min() < 1e-6


def test_hrp_splits_two_identical_clusters_evenly():
    rng = np.random.default_rng(3)
    n = 3000
    f1, f2 = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    r = pd.DataFrame({
        "a1": f1 + rng.normal(0, 0.002, n), "a2": f1 + rng.normal(0, 0.002, n),
        "b1": f2 + rng.normal(0, 0.002, n), "b2": f2 + rng.normal(0, 0.002, n),
    })
    w = hrp(r)
    assert w[["a1", "a2"]].sum() == pytest.approx(0.5, abs=0.03)


def test_black_litterman_without_views_is_equal_weight(returns):
    w = black_litterman(returns, momentum=None, cap=1.0)
    assert np.allclose(w.to_numpy(), 0.25, atol=1e-3)


def test_black_litterman_tilts_towards_positive_views(returns):
    mom = pd.Series({"A": -0.3, "B": 0.0, "C": 0.0, "D": 0.6})
    w = black_litterman(returns, momentum=mom, cap=1.0)
    assert w["D"] > 0.25 > w["A"]
