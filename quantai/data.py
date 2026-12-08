"""Loading and cleaning the three data sources used in the project.

stocks    daily OHLCV per ticker from the Pubmarks datasets repo (split-adjusted,
          not dividend-adjusted)
market    a daily US large-cap total return series with a cash rate, from
          SteelCerberus/us-market-data (S&P 500 + dividends, SPY since 2023)
vix       CBOE VIX daily close, from datasets/finance-vix

Everything is cached as CSV under data/raw/ by scripts/download_data.py. The
loaders here only read those files, so the experiments run offline.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PUBMARKS_URL = "https://raw.githubusercontent.com/Pubmarks/datasets/main/data/stocks/{ticker}/{year}/ohlcv.csv"
MARKET_URL = "https://raw.githubusercontent.com/SteelCerberus/us-market-data/main/data/us_market_data.csv"
VIX_URL = "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"

OHLCV = ["open", "high", "low", "close", "volume"]
TRADING_DAYS = 252


def _get(url: str, timeout: int = 60) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode()
    except Exception:
        return None


# --------------------------------------------------------------------------
# downloading


def download_stock(ticker: str, start_year: int = 1990, end_year: int = 2026) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        text = _get(PUBMARKS_URL.format(ticker=ticker, year=year))
        if text and text.startswith("date"):
            frames.append(pd.read_csv(io.StringIO(text)))
    if not frames:
        raise RuntimeError(f"no data for {ticker}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").sort_values("date").set_index("date")[OHLCV]


def download_market() -> pd.DataFrame:
    text = _get(MARKET_URL, timeout=180)
    if text is None:
        raise RuntimeError("could not download market series")
    return pd.read_csv(io.StringIO(text))


def download_vix() -> pd.DataFrame:
    text = _get(VIX_URL)
    if text is None:
        raise RuntimeError("could not download VIX")
    return pd.read_csv(io.StringIO(text))


# --------------------------------------------------------------------------
# loading


def load_stocks(data_dir: str | Path, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        path = Path(data_dir) / "stocks" / f"{t}.csv"
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        out[t] = clean_ohlcv(df)
    return out


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated()].sort_index()
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    # a few rows in the raw files have high < low or a close outside the range;
    # widen the range rather than drop the day
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df


def close_panel(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide frame of closes. Missing before listing, never forward-filled across gaps."""
    return pd.DataFrame({t: d["close"] for t, d in stocks.items()}).sort_index()


def load_market(data_dir: str | Path) -> pd.DataFrame:
    """Daily market total return and cash return.

    Returns columns: mkt (total return), rf (daily cash return), close (price level).
    """
    raw = pd.read_csv(Path(data_dir) / "us_market.csv", parse_dates=["Date"], index_col="Date")
    raw = raw[~raw.index.duplicated()].sort_index()
    out = pd.DataFrame(index=raw.index)
    out["close"] = raw["Close"]
    out["mkt"] = raw["Adjusted Close"].pct_change()
    out["rf"] = raw["Risk Free Return"].pct_change()
    out.index.name = "date"
    return out.dropna()


def load_vix(data_dir: str | Path) -> pd.Series:
    raw = pd.read_csv(Path(data_dir) / "vix.csv", parse_dates=["DATE"], index_col="DATE")
    s = raw["CLOSE"].astype(float)
    s = s[~s.index.duplicated()].sort_index()
    s.index.name = "date"
    return s.rename("vix")


def cash_rate_for(index: pd.DatetimeIndex, market: pd.DataFrame) -> pd.Series:
    """Daily cash return aligned to another calendar.

    The market file stops a little earlier than the stock files, so the last
    known rate is carried forward. Over a few months this changes results by
    basis points at most.
    """
    rf = market["rf"].reindex(index.union(market.index)).ffill().reindex(index)
    return rf.fillna(0.0)


def simple_returns(closes: pd.DataFrame) -> pd.DataFrame:
    rets = closes.pct_change(fill_method=None)
    # Pubmarks prices are split-adjusted, but a couple of moves look like
    # missed adjustments. Anything beyond -75% / +300% in a day is treated as bad data.
    bad = (rets < -0.75) | (rets > 3.0)
    return rets.mask(bad)


def log_returns(closes: pd.DataFrame | pd.Series):
    return np.log(closes).diff()
