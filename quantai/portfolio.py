"""Long-only allocators.

Every allocator takes a window of daily returns (rows = days, columns =
assets, no NaNs) and returns weights that are >= 0 and sum to 1. None of them
see anything after the last row of the window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from .data import TRADING_DAYS


def _normalise(w: np.ndarray, index) -> pd.Series:
    w = np.clip(np.asarray(w, dtype=float), 0, None)
    s = w.sum()
    w = w / s if s > 0 else np.full(len(w), 1.0 / len(w))
    return pd.Series(w, index=index)


def sample_cov(rets: pd.DataFrame) -> np.ndarray:
    return rets.cov().to_numpy() * TRADING_DAYS


def shrunk_cov(rets: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity."""
    return LedoitWolf().fit(rets.to_numpy()).covariance_ * TRADING_DAYS


def _solve_qp(cov: np.ndarray, mu: np.ndarray | None, risk_aversion: float, cap: float) -> np.ndarray:
    """max mu'w - (lambda/2) w'Σw  s.t. sum w = 1, 0 <= w <= cap (mu=None: min variance)."""
    n = len(cov)
    cap = max(cap, 1.0 / n)
    mu = np.zeros(n) if mu is None else mu

    def obj(w):
        return 0.5 * risk_aversion * w @ cov @ w - mu @ w

    def grad(w):
        return risk_aversion * cov @ w - mu

    res = minimize(
        obj,
        np.full(n, 1.0 / n),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x


# --------------------------------------------------------------------------
# allocators


def equal_weight(rets: pd.DataFrame, **_) -> pd.Series:
    return _normalise(np.ones(rets.shape[1]), rets.columns)


def inverse_vol(rets: pd.DataFrame, **_) -> pd.Series:
    vol = rets.std().to_numpy()
    return _normalise(1.0 / np.maximum(vol, 1e-8), rets.columns)


def min_variance(rets: pd.DataFrame, cap: float = 0.25, shrink: bool = True, **_) -> pd.Series:
    cov = shrunk_cov(rets) if shrink else sample_cov(rets)
    return _normalise(_solve_qp(cov, None, 1.0, cap), rets.columns)


def mean_variance(rets: pd.DataFrame, cap: float = 0.25, risk_aversion: float = 3.0, **_) -> pd.Series:
    """Textbook Markowitz with the sample mean as the return forecast.

    Included on purpose as the "estimation error maximiser" (Michaud 1989).
    """
    mu = rets.mean().to_numpy() * TRADING_DAYS
    cov = sample_cov(rets)
    return _normalise(_solve_qp(cov, mu, risk_aversion, cap), rets.columns)


def risk_parity(rets: pd.DataFrame, tol: float = 1e-10, max_iter: int = 1000, **_) -> pd.Series:
    """Equal risk contribution (Maillard, Roncalli, Teiletche 2010).

    Solved with the cyclical coordinate method of Griveau-Billion et al. (2013):
    each w_i is the positive root of  Σ_ii w_i^2 + (Σw)_{-i} w_i - b_i = 0.
    """
    cov = shrunk_cov(rets)
    n = len(cov)
    b = np.full(n, 1.0 / n)
    w = 1.0 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(max_iter):
        w_old = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.max(np.abs(w - w_old)) < tol:
            break
    return _normalise(w, rets.columns)


def hrp(rets: pd.DataFrame, linkage_method: str = "single", **_) -> pd.Series:
    """Hierarchical Risk Parity (López de Prado 2016).

    1. cluster assets on the correlation distance sqrt((1 - rho) / 2)
    2. order them so similar assets sit next to each other (quasi-diagonalise)
    3. split the ordered list in halves recursively, giving each half weight in
       inverse proportion to its inverse-variance portfolio variance
    """
    cov = rets.cov().to_numpy()
    corr = rets.corr().to_numpy()
    n = len(cov)
    if n == 1:
        return pd.Series([1.0], index=rets.columns)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), method=linkage_method)
    order = list(leaves_list(link))

    def cluster_var(items):
        c = cov[np.ix_(items, items)]
        ivp = 1 / np.diag(c)
        ivp /= ivp.sum()
        return ivp @ c @ ivp

    w = np.ones(n)
    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        vl, vr = cluster_var(left), cluster_var(right)
        alpha = 1 - vl / (vl + vr)
        w[left] *= alpha
        w[right] *= 1 - alpha
        stack += [left, right]
    return _normalise(w, rets.columns)


def black_litterman(
    rets: pd.DataFrame,
    momentum: pd.Series | None = None,
    cap: float = 0.25,
    risk_aversion: float = 3.0,
    tau: float = 0.05,
    view_strength: float = 0.02,
    **_,
) -> pd.Series:
    """Black-Litterman with an equal-weight prior and momentum views.

    No market caps are available for this universe, so the prior is the set of
    returns that would make the equal-weight portfolio optimal:
    pi = delta * Σ w_eq. Each asset gets one absolute view: its prior return
    plus ``view_strength`` times the cross-sectional z-score of 12-1 momentum.
    View uncertainty follows He & Litterman (1999): Omega = diag(tau P Σ P').
    With no momentum signal the result collapses to the prior, i.e. 1/N.
    """
    cov = shrunk_cov(rets)
    n = len(cov)
    w_eq = np.full(n, 1.0 / n)
    pi = risk_aversion * cov @ w_eq
    if momentum is None or momentum.isna().all():
        mu = pi
    else:
        m = momentum.reindex(rets.columns).to_numpy(dtype=float)
        z = (m - np.nanmean(m)) / (np.nanstd(m) + 1e-12)
        z = np.nan_to_num(z)
        P = np.eye(n)
        q = pi + view_strength * z
        omega = np.diag(np.diag(tau * P @ cov @ P.T))
        ts_inv = np.linalg.inv(tau * cov)
        om_inv = np.linalg.inv(omega)
        mu = np.linalg.solve(ts_inv + P.T @ om_inv @ P, ts_inv @ pi + P.T @ om_inv @ q)
    return _normalise(_solve_qp(cov, mu, risk_aversion, cap), rets.columns)


ALLOCATORS = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_vol,
    "min_variance": min_variance,
    "mean_variance": mean_variance,
    "risk_parity": risk_parity,
    "hrp": hrp,
    "black_litterman": black_litterman,
}


def risk_contributions(w: pd.Series, cov: np.ndarray) -> pd.Series:
    """Share of portfolio variance coming from each asset (sums to 1)."""
    wv = w.to_numpy()
    rc = wv * (cov @ wv)
    return pd.Series(rc / rc.sum(), index=w.index)
