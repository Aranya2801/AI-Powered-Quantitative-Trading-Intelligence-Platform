"""Hidden Markov regime model with a walk-forward fit and a causal filter.

The usual way to get regime probabilities out of hmmlearn is
``model.predict_proba(X)``. That runs forward-backward over the whole series,
so the probability on day t depends on days after t (smoothing). Fine for
describing history, wrong for a trading rule. Here the model is refit once a
year on past data only, and probabilities come from the forward pass alone:

    alpha_t(k) ∝ p(x_t | s_t = k) * sum_j alpha_{t-1}(j) A[j, k]

The smoothed version is kept as ``smoothed_probabilities`` so the size of the
look-ahead effect can be measured (see scripts/run_regime_study.py).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


@dataclass
class HMMParams:
    startprob: np.ndarray  # (K,)
    transmat: np.ndarray  # (K, K)
    means: np.ndarray  # (K, D)
    covars: np.ndarray  # (K, D, D)
    center: np.ndarray  # (D,) training mean used for scaling
    scale: np.ndarray  # (D,) training std
    loglik: float

    @property
    def n_states(self) -> int:
        return len(self.startprob)

    def expected_duration(self) -> np.ndarray:
        """Expected days spent in each state once entered, 1 / (1 - A_kk)."""
        return 1.0 / (1.0 - np.diag(self.transmat))


def fit_hmm(X: np.ndarray, n_states: int = 2, n_init: int = 5, seed: int = 0, n_iter: int = 200) -> HMMParams:
    """Fit a Gaussian HMM with full covariances, best of ``n_init`` restarts.

    States are relabelled so that state 0 has the lowest variance of the first
    column (the return), i.e. state 0 is the calm regime.
    """
    from hmmlearn.hmm import GaussianHMM

    center = X.mean(axis=0)
    scale = X.std(axis=0)
    Z = (X - center) / scale

    best, best_ll = None, -np.inf
    for i in range(n_init):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=n_iter,
            tol=1e-4,
            random_state=seed + i,
            min_covar=1e-4,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(Z)
        ll = model.score(Z)
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = model, ll
    if best is None:
        raise RuntimeError("HMM did not converge for any initialisation")

    order = np.argsort(best.covars_[:, 0, 0])
    return HMMParams(
        startprob=best.startprob_[order],
        transmat=best.transmat_[np.ix_(order, order)],
        means=best.means_[order],
        covars=best.covars_[order],
        center=center,
        scale=scale,
        loglik=float(best_ll),
    )


def _log_emissions(params: HMMParams, X: np.ndarray) -> np.ndarray:
    Z = (X - params.center) / params.scale
    out = np.empty((len(Z), params.n_states))
    for k in range(params.n_states):
        out[:, k] = multivariate_normal(params.means[k], params.covars[k], allow_singular=True).logpdf(Z)
    return out


def filtered_probabilities(params: HMMParams, X: np.ndarray) -> np.ndarray:
    """P(s_t = k | x_1..x_t) for every t. Uses nothing after t."""
    logB = _log_emissions(params, X)
    logA = np.log(params.transmat + 1e-300)
    T, K = logB.shape
    log_alpha = np.empty((T, K))
    prev = np.log(params.startprob + 1e-300) + logB[0]
    log_alpha[0] = prev - logsumexp(prev)
    for t in range(1, T):
        pred = logsumexp(log_alpha[t - 1][:, None] + logA, axis=0)
        cur = pred + logB[t]
        log_alpha[t] = cur - logsumexp(cur)
    return np.exp(log_alpha)


def smoothed_probabilities(params: HMMParams, X: np.ndarray) -> np.ndarray:
    """P(s_t = k | x_1..x_T): forward-backward. Looks ahead, for comparison only."""
    logB = _log_emissions(params, X)
    logA = np.log(params.transmat + 1e-300)
    T, K = logB.shape
    la = np.empty((T, K))
    lb = np.zeros((T, K))
    la[0] = np.log(params.startprob + 1e-300) + logB[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + logB[t]
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
    lg = la + lb
    lg -= logsumexp(lg, axis=1, keepdims=True)
    return np.exp(lg)


def walk_forward_regimes(
    obs: pd.DataFrame,
    test_start: str,
    n_states: int = 2,
    min_train_years: int = 5,
    n_init: int = 5,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[dict]]:
    """Refit at the start of each calendar year on all earlier data.

    Returns filtered state probabilities for every day from ``test_start`` and
    a log of the fitted parameters per refit (useful for checking that the
    "calm" and "stressed" labels mean the same thing from year to year).
    """
    obs = obs.dropna()
    X_all = obs.to_numpy()
    years = sorted(set(obs.index[obs.index >= test_start].year))
    first_date = obs.index[0]

    probs = []
    log = []
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        train = obs.index < start
        if (start - first_date).days < 365 * min_train_years:
            continue
        params = fit_hmm(X_all[train], n_states=n_states, n_init=n_init, seed=seed)
        # run the filter from the beginning so the state belief carries over
        upto = obs.index < end
        p = filtered_probabilities(params, X_all[upto])
        idx = obs.index[upto]
        keep = idx >= start
        probs.append(pd.DataFrame(p[keep], index=idx[keep], columns=[f"p{k}" for k in range(n_states)]))

        # describe states in original units
        means = params.means * params.scale + params.center
        vols = np.sqrt(params.covars[:, 0, 0]) * params.scale[0]
        log.append(
            {
                "year": year,
                "train_days": int(train.sum()),
                "loglik": params.loglik,
                **{f"mean_ret_{k}": means[k, 0] for k in range(n_states)},
                **{f"vol_{k}": vols[k] for k in range(n_states)},
                **{f"duration_{k}": d for k, d in enumerate(params.expected_duration())},
            }
        )
    return pd.concat(probs), log
