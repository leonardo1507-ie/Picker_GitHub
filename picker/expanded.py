"""Price-backed US listings for the live workshop, independent of the study."""
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import median

import pandas as pd

MIN_OBS = 26
MIN_MEDIAN_USD_M = 10
MIN_RECENT_OBS = 20


@dataclass
class ExpandedMarket:
    securities: dict
    listings: dict
    eligible: dict

    @classmethod
    def load(cls, path: Path, dates):
        payload = {}
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as file:
                payload = json.load(file)
            if payload.get("meta", {}).get("week_alignment") != "exchange_timezone":
                raise ValueError("The expansion uses outdated weekly labels. Refresh the expanded dataset.")
        records = payload.get("securities", {})
        listings = {}
        eligible = {date: set() for date in dates}
        cutoffs = {date: trailing_cutoff(date) for date in dates}
        for ticker, record in records.items():
            listings[ticker] = {"name": record["name"], "sector": "US-listed",
                                "asset_class": record["asset_class"], "currency": "USD"}
            bars = record["bars"]
            for date in dates:
                history = [bar for bar in bars if bar[0] <= date]
                recent = [bar[2] for bar in history if bar[0] > cutoffs[date]]
                if (len(history) >= MIN_OBS and history[-1][0] == date
                        and len(recent) >= MIN_RECENT_OBS and median(recent) >= MIN_MEDIAN_USD_M):
                    eligible[date].add(ticker)
        return cls(records, listings, eligible)

    def universe(self, base):
        if not self.listings:
            return base
        return pd.concat([base, pd.DataFrame.from_dict(self.listings, orient="index")])

    def selected(self, requested, date, weeks):
        """Return aligned weekly total returns for selected, eligible additions only."""
        out = {}
        for ticker in sorted(set(requested) & self.eligible[date]):
            prices = {week: adj for week, adj, _ in self.securities[ticker]["bars"]}
            aligned = pd.Series(prices, dtype=float).reindex(weeks)
            returns = aligned.pct_change(fill_method=None)
            out[ticker] = {**self.listings[ticker], "returns": [
                None if pd.isna(value) else round(value, 8) for value in returns
            ]}
        return out


def trailing_cutoff(date):
    return (pd.Timestamp(date) - pd.Timedelta(weeks=26)).date().isoformat()
