"""Download everything the experiments need into data/raw/.

    python scripts/download_data.py
    python scripts/download_data.py --only stocks
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantai.data import clean_ohlcv, download_market, download_stock, download_vix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", choices=["stocks", "market", "vix"])
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["data_dir"])
    (out / "stocks").mkdir(parents=True, exist_ok=True)

    if args.only in (None, "market"):
        download_market().to_csv(out / "us_market.csv", index=False)
        print("market  ok")
    if args.only in (None, "vix"):
        download_vix().to_csv(out / "vix.csv", index=False)
        print("vix     ok")
    if args.only in (None, "stocks"):
        for t in cfg["tickers"]:
            df = clean_ohlcv(download_stock(t))
            df.to_csv(out / "stocks" / f"{t}.csv")
            print(f"{t:6s} {df.index[0].date()} -> {df.index[-1].date()}  {len(df):5d} rows")


if __name__ == "__main__":
    main()
