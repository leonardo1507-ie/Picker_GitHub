"""Price data, returns and the point-in-time investable universe.

Everything that decides *what an investor could have known or bought on a
given date* lives here, so look-ahead rules are enforced in one place:

* ``eligible_universe(as_of)`` only returns tickers that had traded for at
  least ``min_history_weeks`` (26) before ``as_of`` (and after any listing override
  such as a de-SPAC date) and whose trailing median weekly traded value was above
  ``min_dollar_vol_musd`` ($10M, about $2M a day). Both use data up to ``as_of`` only.
* Non-US prices are converted to US dollars with weekly Yahoo FX closes, so every
  return is the return a US-dollar investor would have earned.
* ``returns`` are simple weekly total returns from dividend-adjusted closes.
  The backtester applies weights chosen at the close of week t to the return
  of week t+1, never to week t.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLEANING_LOG: list = []


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Market:
    prices: pd.DataFrame          # weekly adjusted close, index = week (Monday), columns = tickers
    dollar_vol: pd.DataFrame      # weekly traded value, USD millions
    universe: pd.DataFrame        # ticker -> asset_class, sector, description, name
    overrides: pd.Series          # ticker -> first eligible date

    @property
    def returns(self) -> pd.DataFrame:
        # fill_method=None: a missing price stays missing, it is never treated as a 0% week
        return self.prices.pct_change(fill_method=None)

    @property
    def foreign(self) -> frozenset:
        """Tickers not quoted in US dollars (they pay the higher foreign trading cost)."""
        return frozenset(self.universe.index[self.universe["currency"].fillna("USD") != "USD"])

    @property
    def cash_ticker(self) -> str:
        return "BIL"

    def first_valid(self) -> pd.Series:
        return self.prices.apply(pd.Series.first_valid_index)

    def eligible_universe(self, as_of, min_history_weeks: int = 26, min_dollar_vol_musd: float = 10.0,
                          classes=("stock", "etf", "inverse_etf", "cash")) -> list[str]:
        """Tickers an investor could sensibly trade on ``as_of`` (uses data up to as_of only)."""
        as_of = pd.Timestamp(as_of)
        hist = self.prices.loc[:as_of]
        n_obs = hist.notna().sum()
        first = self.first_valid()
        ok = n_obs >= min_history_weeks
        for t, d in self.overrides.items():
            if t in ok.index:
                # need the full history window *after* the override date too
                ok[t] = ok[t] and (as_of - d).days >= 7 * min_history_weeks
        dv = self.dollar_vol.loc[:as_of].tail(26).median()
        ok &= dv >= min_dollar_vol_musd
        ok &= first.notna()
        u = self.universe
        keep = [t for t in ok.index[ok] if t in u.index and u.loc[t, "asset_class"] in classes]
        return sorted(keep)


# Yahoo FX symbols: (symbol, True if quoted as USD per unit of the currency, False if units per USD)
FX = {"EUR": ("EURUSD=X", True), "GBP": ("GBPUSD=X", True), "AUD": ("AUDUSD=X", True), "JPY": ("JPY=X", False),
      "CAD": ("CAD=X", False), "CHF": ("CHF=X", False), "KRW": ("KRW=X", False), "TWD": ("TWD=X", False),
      "SEK": ("SEK=X", False), "DKK": ("DKK=X", False), "NOK": ("NOK=X", False), "HKD": ("HKD=X", False),
      "CNY": ("CNY=X", False), "CZK": ("CZK=X", False)}


def load_market(data_dir: Path = DATA_DIR, keep_current_week: bool = True) -> Market:
    """Load the frozen snapshot and convert every price to US dollars.

    Dates in the file are each exchange's local trading date (Yahoo timestamp + the
    exchange's GMT offset), so a Tokyo week and a New York week land on the same
    Monday. The last row of each week is that week's close. The current, unfinished
    week is kept (``keep_current_week``) so the study runs up to the latest close;
    its return covers only the days traded so far.
    """
    df = pd.read_csv(data_dir / "prices_weekly.csv", parse_dates=["date"])
    meta = pd.read_csv(data_dir / "meta.csv").set_index("ticker")
    df["week"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
    df = df.sort_values("date").drop_duplicates(["ticker", "week"], keep="last")
    if not keep_current_week:
        df = df[df["week"] < df["week"].max()]
    adj = df.pivot(index="week", columns="ticker", values="adj_close").sort_index()
    close = df.pivot(index="week", columns="ticker", values="close").reindex(adj.index)
    vol = df.pivot(index="week", columns="ticker", values="volume").reindex(adj.index)

    # Causal data hygiene only. Never use future reversals or centred windows to
    # decide that a historical price was wrong. Extreme stock moves remain in
    # the study; correcting them requires an independently documented source.
    global CLEANING_LOG
    CLEANING_LOG = []
    for c in adj.columns:
        invalid = (adj[c] <= 0) | ~np.isfinite(adj[c]) & adj[c].notna()
        # KRW=X is quoted KRW per USD. Values below 10 are a unit/feed error,
        # not an estimate derived from later prices.
        if c == "KRW=X":
            invalid |= adj[c].notna() & (adj[c] < 10)
        for d in adj.index[invalid]:
            CLEANING_LOG.append((c, d.date(), float(adj.at[d, c])))
        adj[c] = adj[c].mask(invalid)
        close[c] = close[c].mask(invalid)
        if c.endswith("=X"):
            adj[c] = adj[c].ffill(limit=3)
            close[c] = close[c].ffill(limit=3)

    # USD per unit of each currency, weekly; FX trades every week, so short gaps are filled
    usd = {}
    for cur, (sym, direct) in FX.items():
        if sym in adj:
            x = adj[sym].ffill(limit=2)
            usd[cur] = x if direct else 1.0 / x
    fx_cols = [c for c in adj.columns if c.endswith("=X")]
    for t in adj.columns:
        if t in fx_cols:
            continue
        cur = meta.at[t, "currency"] if t in meta.index else "USD"
        factor = 1.0
        if cur == "GBp":                      # London quotes in pence
            cur, factor = "GBP", 0.01
        if cur != "USD":
            adj[t] = adj[t] * factor * usd[cur]
            close[t] = close[t] * factor * usd[cur]
    adj = adj.drop(columns=fx_cols)
    close = close.drop(columns=fx_cols)
    dvol = (close * vol.drop(columns=fx_cols)) / 1e6

    u = pd.read_csv(data_dir / "universe_tags.csv").set_index("ticker")
    keep = [t for t in u.index if t in adj.columns]
    missing = sorted(set(u.index) - set(adj.columns))
    if missing:
        raise ValueError(f"universe tickers without prices: {missing}")
    prices, dvol = adj[keep], dvol[keep]

    # Missing data policy: one-week gaps inside a ticker's life are forward-filled
    # (exchange holidays fall on different weeks across countries); longer gaps stay NaN.
    first = prices.apply(pd.Series.first_valid_index)
    last = prices.apply(pd.Series.last_valid_index)
    filled = prices.ffill(limit=1)
    for t in prices.columns:
        filled.loc[filled.index < first[t], t] = np.nan
        filled.loc[filled.index > last[t], t] = np.nan
    prices = filled

    u["name"] = meta["name"].reindex(u.index)
    u["currency"] = meta["currency"].reindex(u.index)
    u["exchange"] = meta["exchange"].reindex(u.index)
    ov = pd.read_csv(data_dir / "listing_overrides.csv", parse_dates=["eligible_from"])
    overrides = ov.set_index("ticker")["eligible_from"]
    for t, d in overrides.items():
        if t in prices.columns:
            prices.loc[prices.index < d, t] = np.nan
            dvol.loc[dvol.index < d, t] = np.nan
    return Market(prices=prices, dollar_vol=dvol, universe=u, overrides=overrides)


def data_report(m: Market) -> pd.DataFrame:
    """One row per ticker: coverage and gaps. Goes into the manuscript's data section."""
    p = m.prices
    first = p.apply(pd.Series.first_valid_index)
    last = p.apply(pd.Series.last_valid_index)
    n = p.notna().sum()
    span = [(p.index.get_loc(l) - p.index.get_loc(f) + 1) if pd.notna(f) else 0 for f, l in zip(first, last)]
    out = pd.DataFrame({"first_week": first, "last_week": last, "weeks": n, "gaps": np.array(span) - n.values})
    return out.join(m.universe[["asset_class", "sector"]])
