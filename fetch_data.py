"""Check or rebuild the price snapshot in data/prices_weekly.csv.

    python fetch_data.py            # verify the snapshot's SHA-256 (no network)
    python fetch_data.py --fresh    # download again with yfinance into data/prices_weekly_fresh.csv
                                    # and compare weekly returns with the snapshot

The study always runs on the frozen snapshot, so every number is reproducible.
A fresh download will not match byte for byte: Yahoo rescales adjusted closes
when a new dividend is paid. Weekly *returns* over the shared dates should agree
closely; this script reports the median and worst absolute difference per ticker.
The snapshot was pulled from Yahoo's chart API in a browser because the build
workspace had no direct internet access; dates are each exchange's local date.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SNAPSHOT_SHA256 = "e2d6aacd00a29e9e512854f95c5c9eb7a9f9ae71dec8a7dd4199e62212e0b373"
SNAPSHOT_INFO = "Yahoo Finance chart API, interval=1wk, 1 Dec 2014 to 25-26 Nov 2026, 516 series incl. 14 FX rates, retrieved 26 Nov 2026"


def verify() -> bool:
    h = hashlib.sha256((DATA / "prices_weekly.csv").read_bytes()).hexdigest()
    ok = h == SNAPSHOT_SHA256
    print(f"prices_weekly.csv sha256 {h[:12]} -> {'OK' if ok else 'CHANGED'} ({SNAPSHOT_INFO})")
    return ok


def fresh():
    """Re-download every series (local-currency prices + FX) in the snapshot's format."""
    import yfinance as yf  # Optional: pip install yfinance
    meta = pd.read_csv(DATA / "meta.csv")
    tickers = meta["ticker"].tolist()
    rows = []
    for t in tickers:
        df = yf.Ticker(t).history(start="2014-12-01", interval="1wk", auto_adjust=False, actions=False)
        if df.empty:
            print("missing", t)
            continue
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        rows.append(pd.DataFrame({"ticker": t, "date": idx.strftime("%Y-%m-%d"), "adj_close": df["Adj Close"].values,
                                  "close": df["Close"].values, "volume": df["Volume"].values}))
    out = pd.concat(rows)
    out.to_csv(DATA / "prices_weekly_fresh.csv", index=False)
    old = pd.read_csv(DATA / "prices_weekly.csv", parse_dates=["date"])
    new = out.assign(date=pd.to_datetime(out.date))
    def weekly(df):
        df = df.assign(week=df.date - pd.to_timedelta(df.date.dt.dayofweek, unit="D")).sort_values("date")
        return df.drop_duplicates(["ticker", "week"], keep="last").pivot(index="week", columns="ticker", values="adj_close")
    a, b = weekly(old), weekly(new)
    common = a.index.intersection(b.index)
    d = (a.loc[common].pct_change(fill_method=None) - b.loc[common].pct_change(fill_method=None)).abs()
    print(pd.DataFrame({"median_abs_diff": d.median(), "max_abs_diff": d.max()}).sort_values("max_abs_diff").tail(15))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if a.fresh:
        fresh()
    else:
        sys.exit(0 if verify() else 1)
