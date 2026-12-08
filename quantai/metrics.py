"""Performance metrics and the statistics used to judge them.

Sharpe ratios are computed on returns in excess of the cash rate. Inference
uses a stationary bootstrap (Politis & Romano 1994) so that volatility
clustering is kept in the resampled series. When several strategies are
compared with the same benchmark, p-values get a Holm correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import TRADING_DAYS


def summary(ret: pd.Series, rf: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    rf = pd.Series(0.0, index=ret.index) if rf is None else rf.reindex(ret.index).fillna(0.0)
    ex = ret - rf
    years = len(ret) / TRADING_DAYS
    w = (1 + ret).cumprod()
    cagr = w.iloc[-1] ** (1 / years) - 1
    vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = ex.mean() / ex.std() * np.sqrt(TRADING_DAYS)
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    dd = w / w.cummax() - 1
    q = ret.quantile(0.05)
    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": ex.mean() * TRADING_DAYS / downside if downside > 0 else np.nan,
        "max_dd": dd.min(),
        "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "cvar_5": ret[ret <= q].mean(),
        "skew": stats.skew(ret),
        "kurt": stats.kurtosis(ret, fisher=False),
        "years": years,
    }


def stationary_bootstrap_indices(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Index matrix (n_boot, n) for the stationary bootstrap.

    Each position either continues the current block (prob 1 - 1/mean_block)
    or jumps to a random start. Blocks wrap around the end of the sample.
    """
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n, n_boot)
    for t in range(1, n):
        jump = rng.random(n_boot) < p
        idx[:, t] = np.where(jump, rng.integers(0, n, n_boot), (idx[:, t - 1] + 1) % n)
    return idx


def _sharpe_rows(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe_ci(excess: pd.Series, n_boot: int = 2000, mean_block: float = 21, level: float = 0.95, seed: int = 0):
    x = excess.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(x), n_boot, mean_block, rng)
    sr = _sharpe_rows(x[idx])
    a = (1 - level) / 2
    return float(np.quantile(sr, a)), float(np.quantile(sr, 1 - a))


def sharpe_difference(
    excess_a: pd.Series, excess_b: pd.Series, n_boot: int = 2000, mean_block: float = 21, seed: int = 0
) -> dict:
    """Bootstrap test of H0: SR_a = SR_b on the same days.

    Both series are resampled with the same indices, so their correlation is
    kept. The p-value comes from the bootstrap distribution centred on the
    observed difference (Ledoit & Wolf 2008 use a studentised version; this
    is the simpler percentile form).
    """
    df = pd.concat([excess_a, excess_b], axis=1).dropna()
    a, b = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    obs = _sharpe_rows(a) - _sharpe_rows(b)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(a), n_boot, mean_block, rng)
    diff = _sharpe_rows(a[idx]) - _sharpe_rows(b[idx])
    p = float(np.mean(np.abs(diff - obs) >= abs(obs)))
    return {"diff": float(obs), "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)), "p": p}


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = pvalues.dropna().sort_values()
    m = len(p)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(p.to_numpy())])
    return pd.Series(np.minimum(adj, 1.0), index=p.index).reindex(pvalues.index)
