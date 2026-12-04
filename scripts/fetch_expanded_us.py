"""Build the separate exploratory US-listed stock/ETF extension from public sources."""
import argparse
import concurrent.futures
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DIRECTORY = "https://www.nasdaqtrader.com/dynamic/SymDir/"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"
FIRST_WEEK = "2024-10-07"
LAST_WEEK = "2026-11-16"
STARTS = ("2025-12-29", "2026-07-06")
EXCLUDED = re.compile(r"\b(warrants?|rights?|units?|preferred|debentures?|notes? due|acquisition corp\b)\b", re.I)


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=9) as response:
        return response.read()


def read_directory():
    symbols, directory_timestamps = {}, {}
    for filename, key in [("nasdaqlisted.txt", "Symbol"), ("otherlisted.txt", "ACT Symbol")]:
        lines = get(DIRECTORY + filename).decode("utf-8-sig").splitlines()
        directory_timestamps[filename] = lines[-1].split("|")[0]
        for row in csv.DictReader(lines[:-1], delimiter="|"):
            ticker, name = row[key], row["Security Name"]
            stock = row["ETF"] == "N"
            if row["Test Issue"] == "Y" or not re.fullmatch(r"[A-Z]{1,6}(?:[.][A-Z])?", ticker):
                continue
            if stock and EXCLUDED.search(name):
                continue
            ticker = ticker.replace(".", "-")
            symbols[ticker] = (name, "stock" if stock else "etf")
    with (DATA / "universe_tags.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            symbols.pop(row["ticker"], None)
    return symbols, directory_timestamps


def epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def download(ticker):
    params = urllib.parse.urlencode({"period1": epoch(FIRST_WEEK), "period2": epoch("2026-11-22"),
                                     "interval": "1wk", "includeAdjustedClose": "true"})
    data = json.loads(get(YAHOO + urllib.parse.quote(ticker) + "?" + params))["chart"]["result"][0]
    meta = data["meta"]
    if meta["currency"] != "USD" or meta.get("instrumentType") not in {"EQUITY", "ETF"}:
        return []
    q = data["indicators"]["quote"][0]
    adj = data["indicators"]["adjclose"][0]["adjclose"]
    rows = {}
    exchange_tz = ZoneInfo(meta["exchangeTimezoneName"])
    for stamp, adjusted, close, volume in zip(data["timestamp"], adj, q["close"], q["volume"]):
        day = datetime.fromtimestamp(stamp, exchange_tz).date()
        week = day.fromordinal(day.toordinal() - day.weekday()).isoformat()
        if FIRST_WEEK <= week <= LAST_WEEK and adjusted and close and volume and adjusted > 0 and close > 0 and volume > 0:
            rows[week] = (week, round(adjusted, 8), round(close * volume / 1e6, 6))
    return [rows[week] for week in sorted(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", type=int, default=1900)
    parser.add_argument("--etfs", type=int, default=650)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true", help="reuse available price histories for the configured date window")
    args = parser.parse_args()
    symbols, timestamps = read_directory()
    ranked = lambda cls: sorted((t for t, (_, typ) in symbols.items() if typ == cls),
                                key=lambda t: hashlib.sha256(t.encode()).digest())
    stocks, etfs = ranked("stock")[:args.stocks], ranked("etf")[:args.etfs]
    # Interleave the two asset classes so partial runs still cover both.
    tickers = sorted(stocks + etfs, key=lambda ticker: hashlib.sha256(ticker.encode()).digest())
    destination = DATA / "expanded_us.json.gz"
    prior = {}
    if args.resume and destination.is_file():
        with gzip.open(destination, "rt", encoding="utf-8") as handle:
            existing = json.load(handle)
        if (existing["meta"]["first_week"] != FIRST_WEEK or existing["meta"]["last_week"] != LAST_WEEK
                or existing["meta"].get("week_alignment") != "exchange_timezone"):
            parser.error("The existing histories use a different date window or week alignment. Re-fetch without --resume.")
        prior = {ticker: record for ticker, record in existing["securities"].items() if ticker in symbols}
    requested = [ticker for ticker in tickers if ticker not in prior]
    selected = "all directory candidates passing security-type filters" if len(tickers) == len(symbols) else "deterministic ticker-hash sample"
    output = {"meta": {"retrieved_utc": datetime.now(timezone.utc).isoformat(),
                       "directories": timestamps, "first_week": FIRST_WEEK, "last_week": LAST_WEEK,
                       "week_alignment": "exchange_timezone",
                       "candidate_listings": len(symbols), "requested": len(requested),
                       "reused": len(prior), "selection": selected,
                       "price_source": "Yahoo Finance chart API, weekly adjusted close"}, "securities": prior}
    counts = {}
    print(f"Directory candidates outside the study: {len(symbols)}. Reusing {len(prior)} histories and requesting {len(requested)}.", flush=True)

    def attempt(ticker):
        try:
            rows = download(ticker)
            status = "downloaded" if rows else "empty"
            if not rows or rows[-1][0] != LAST_WEEK or len(rows) < 27:
                return ticker, "insufficient_history" if rows else status, None
            name, cls = symbols[ticker]
            return ticker, status, {"name": name, "asset_class": cls, "bars": rows}
        except urllib.error.HTTPError as error:
            return ticker, f"http_{error.code}", None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return ticker, "unavailable", None

    def checkpoint():
        output["meta"]["request_status"] = counts
        pending = destination.with_suffix(".pending")
        with gzip.open(pending, "wt", encoding="utf-8", compresslevel=4) as handle:
            json.dump(output, handle, separators=(",", ":"), ensure_ascii=True)
        pending.replace(destination)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0, len(requested), 250):
            for ticker, status, record in pool.map(attempt, requested[i:i+250]):
                counts[status] = counts.get(status, 0) + 1
                if record:
                    output["securities"][ticker] = record
            checked = sum(counts.values())
            print(f"{checked}/{len(requested)} checked. {len(output['securities'])} histories retained. {counts}", flush=True)
            if (i // 250) % 4 == 3 or counts.get("http_429", 0) >= 30:
                checkpoint()
            if counts.get("http_429", 0) >= 30:
                print("Provider rate limit reached. Keeping successful histories.", flush=True)
                break
    checkpoint()
    if not output["securities"]:
        sys.exit("No added price history available.")


if __name__ == "__main__":
    main()
