import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def returns():
    """Three correlated assets plus one independent, 500 business days."""
    rng = np.random.default_rng(1)
    n = 500
    common = rng.normal(0, 0.01, n)
    data = {
        "A": common + rng.normal(0, 0.005, n),
        "B": common + rng.normal(0, 0.005, n),
        "C": 1.5 * common + rng.normal(0, 0.01, n),
        "D": rng.normal(0.0003, 0.02, n),
    }
    return pd.DataFrame(data, index=pd.bdate_range("2020-01-01", periods=n))


@pytest.fixture
def stock_dir(tmp_path):
    """A fake data/raw/stocks folder with random-walk OHLCV files."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=800)
    (tmp_path / "stocks").mkdir()
    for t in ["AAA", "BBB", "CCC"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(idx))))
        df = pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6},
            index=pd.Index(idx, name="date"),
        )
        df.to_csv(tmp_path / "stocks" / f"{t}.csv")
    return tmp_path
