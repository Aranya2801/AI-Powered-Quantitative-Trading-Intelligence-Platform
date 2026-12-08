"""Volatility and trend measures used by the allocators and the timing rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TRADING_DAYS


def realised_vol(returns: pd.Series | pd.DataFrame, window: int = 21, annualise: bool = True):
    vol = returns.rolling(window, min_periods=max(5, window // 2)).std()
    return vol * np.sqrt(TRADING_DAYS) if annualise else vol


def ewma_vol(returns: pd.Series | pd.DataFrame, halflife: int = 21, annualise: bool = True):
    var = (returns**2).ewm(halflife=halflife, min_periods=halflife).mean()
    vol = np.sqrt(var)
    return vol * np.sqrt(TRADING_DAYS) if annualise else vol


def garman_klass_vol(ohlc: pd.DataFrame, window: int = 21, annualise: bool = True) -> pd.Series:
    """Garman-Klass (1980) range-based estimator.

    Uses open/high/low/close of each day, so it needs fewer days than
    close-to-close to reach the same precision. It ignores overnight gaps,
    which matters for single stocks around earnings.
    """
    hl = np.log(ohlc["high"] / ohlc["low"])
    co = np.log(ohlc["close"] / ohlc["open"])
    daily_var = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    var = daily_var.rolling(window, min_periods=window // 2).mean()
    vol = np.sqrt(var.clip(lower=0))
    return vol * np.sqrt(TRADING_DAYS) if annualise else vol


def momentum_12_1(closes: pd.DataFrame | pd.Series):
    """Return from 252 to 21 trading days ago (skip the last month)."""
    return closes.shift(21) / closes.shift(252) - 1


def above_moving_average(close: pd.Series, window: int = 200) -> pd.Series:
    ma = close.rolling(window, min_periods=window).mean()
    return (close > ma).astype(float).where(ma.notna())


def drawdown(wealth: pd.Series) -> pd.Series:
    return wealth / wealth.cummax() - 1
