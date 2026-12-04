"""Regression coverage for weekly labels across a US daylight-saving boundary."""
import json
from datetime import datetime, timezone

from scripts import fetch_expanded_us


def test_yahoo_weeks_use_exchange_timezone(monkeypatch):
    stamps = [
        int(datetime(2026, 3, 2, 5, tzinfo=timezone.utc).timestamp()),
        int(datetime(2026, 3, 9, 4, tzinfo=timezone.utc).timestamp()),
    ]
    reply = {"chart": {"result": [{
        "timestamp": stamps,
        "meta": {"currency": "USD", "instrumentType": "EQUITY",
                 "exchangeTimezoneName": "America/New_York", "gmtoffset": -18000},
        "indicators": {
            "quote": [{"close": [100, 105], "volume": [1_000_000, 1_000_000]}],
            "adjclose": [{"adjclose": [96, 101]}],
        },
    }]}}
    monkeypatch.setattr(fetch_expanded_us, "get", lambda url: json.dumps(reply).encode())
    assert fetch_expanded_us.download("TEST") == [
        ("2026-03-02", 96, 100),
        ("2026-03-09", 101, 105),
    ]
