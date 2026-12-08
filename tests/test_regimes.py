import numpy as np
import pandas as pd

from quantai.regimes import filtered_probabilities, fit_hmm, smoothed_probabilities, walk_forward_regimes


def simulate(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.99, 0.01], [0.03, 0.97]])
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.random() > A[s[t - 1], s[t - 1]] if s[t - 1] == 0 else rng.random() < A[1, 1]
    vol = np.where(s == 0, 0.006, 0.02)
    ret = rng.normal(0.0004, vol)
    lvix = np.where(s == 0, 2.7, 3.3) + rng.normal(0, 0.1, n)
    return np.column_stack([ret, lvix]), s


def test_fit_orders_states_calm_first_and_recovers_them():
    X, s = simulate()
    params = fit_hmm(X, n_states=2, n_init=2)
    p = filtered_probabilities(params, X)
    assert ((p[:, 1] > 0.5).astype(int) == s).mean() > 0.9
    vols = np.sqrt(params.covars[:, 0, 0])
    assert vols[0] < vols[1]


def test_filter_is_causal_and_smoother_is_not():
    X, _ = simulate()
    params = fit_hmm(X, n_states=2, n_init=1)
    cut = 2000
    f_short = filtered_probabilities(params, X[:cut])
    f_long = filtered_probabilities(params, X)
    assert np.allclose(f_short, f_long[:cut])
    s_short = smoothed_probabilities(params, X[:cut])
    s_long = smoothed_probabilities(params, X)
    assert not np.allclose(s_short[-50:], s_long[cut - 50 : cut])


def test_walk_forward_only_uses_past_data():
    X, _ = simulate(n=2600)
    obs = pd.DataFrame(X, index=pd.bdate_range("2010-01-01", periods=len(X)), columns=["ret", "log_vix"])
    probs, log = walk_forward_regimes(obs, "2016-01-01", n_states=2, n_init=1, min_train_years=5)
    assert probs.index[0] >= pd.Timestamp("2016-01-01")
    assert np.allclose(probs.sum(axis=1), 1.0)
    # each refit trains only on days before 1 January of its year
    for row in log:
        assert row["train_days"] == (obs.index < f"{row['year']}-01-01").sum()
