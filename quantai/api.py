"""Small HTTP API over the research code.

    uvicorn quantai.api:app --reload

It serves the latest regime estimate and builds a portfolio on demand from
the cached data. It does not place orders and does not fetch live prices.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import close_panel, load_stocks, simple_returns
from .features import momentum_12_1
from .portfolio import ALLOCATORS, risk_contributions, shrunk_cov

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("QUANTAI_DATA_DIR", ROOT / "data" / "raw"))
RESULTS_DIR = Path(os.environ.get("QUANTAI_RESULTS_DIR", ROOT / "results"))

app = FastAPI(title="quantai", version="0.3.0")


class OptimizeRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=2, max_length=50)
    method: str = "hrp"
    lookback: int = Field(252, ge=60, le=2520)
    cap: float = Field(0.25, gt=0, le=1)
    as_of: str | None = None


class OptimizeResponse(BaseModel):
    as_of: str
    method: str
    weights: dict[str, float]
    risk_contributions: dict[str, float]
    expected_vol: float


@lru_cache(maxsize=1)
def _available() -> set[str]:
    return {p.stem for p in (DATA_DIR / "stocks").glob("*.csv")}


@lru_cache(maxsize=64)
def _returns(tickers: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = close_panel(load_stocks(DATA_DIR, list(tickers)))
    return simple_returns(closes), closes


@app.get("/health")
def health():
    return {"status": "ok", "tickers_cached": len(_available())}


@app.get("/methods")
def methods():
    return sorted(ALLOCATORS)


@app.get("/regime/latest")
def regime_latest():
    path = RESULTS_DIR / "latest_regime.json"
    if not path.exists():
        raise HTTPException(404, "run scripts/run_regime_study.py first")
    return json.loads(path.read_text())


@app.get("/results/{table}")
def results_table(table: str):
    path = RESULTS_DIR / "tables" / f"{table}.csv"
    if not path.exists() or not table.replace("_", "").isalnum():
        raise HTTPException(404, f"no table called {table}")
    df = pd.read_csv(path, index_col=0)
    return json.loads(df.to_json(orient="index"))


@app.post("/portfolio/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest):
    if req.method not in ALLOCATORS:
        raise HTTPException(422, f"method must be one of {sorted(ALLOCATORS)}")
    tickers = tuple(sorted({t.upper() for t in req.tickers}))
    missing = set(tickers) - _available()
    if missing:
        raise HTTPException(404, f"no cached data for {sorted(missing)}")

    rets, closes = _returns(tickers)
    if req.as_of:
        rets = rets.loc[: req.as_of]
    window = rets.tail(req.lookback).dropna(axis=1, how="any")
    if window.shape[1] < 2 or len(window) < req.lookback:
        raise HTTPException(422, "not enough overlapping history for these tickers")

    kwargs = {"cap": req.cap}
    if req.method == "black_litterman":
        kwargs["momentum"] = momentum_12_1(closes).loc[window.index[-1], window.columns]
    w = ALLOCATORS[req.method](window, **kwargs)
    cov = shrunk_cov(window)
    vol = float(np.sqrt(w.to_numpy() @ cov @ w.to_numpy()))
    rc = risk_contributions(w, cov)
    return OptimizeResponse(
        as_of=str(window.index[-1].date()),
        method=req.method,
        weights={k: round(float(v), 6) for k, v in w.items()},
        risk_contributions={k: round(float(v), 6) for k, v in rc.items()},
        expected_vol=round(vol, 6),
    )
