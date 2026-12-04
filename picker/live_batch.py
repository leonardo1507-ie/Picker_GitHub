"""One-at-a-time local batch jobs using the workshop's Claude mapper."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from threading import RLock, Thread
from time import sleep

import pandas as pd
import requests

from .agent import Layer, Thesis, validate
from .backtest import run
from .metrics import max_drawdown
from .portfolio import ConstructionConfig


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class LiveBatch:
    def __init__(self, path: Path, dates, takes, mapper, market, eligible, model):
        self.path = path
        self.dates = dates
        self.takes = takes
        self.mapper = mapper
        self.through = market.returns.index[-1].date().isoformat()
        self.foreign = market.foreign
        self.base_returns = market.returns
        self.eligible = eligible
        self.model = model
        self.lock = RLock()
        self.report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if self.report and self.report["status"] == "running":
            self.report["status"] = "interrupted"
            self.report["current"] = None
            self.report["message"] = "The local server stopped before the batch finished."
            self.persist()

    def persist(self):
        pending = self.path.with_suffix(".pending")
        pending.write_text(json.dumps(self.report, allow_nan=False, ensure_ascii=False), encoding="utf-8")
        pending.replace(self.path)

    def snapshot(self):
        with self.lock:
            return deepcopy(self.report)

    def start(self, key, date):
        with self.lock:
            if self.report and self.report["status"] == "running":
                raise RuntimeError("A batch is already running.")
            self.report = {"status": "running", "as_of": date, "model": self.model,
                           "started": timestamp(), "through": self.through, "current": None, "rows": [],
                           "total": len(self.takes), "eligible_count": len(self.eligible[date])}
            self.persist()
            Thread(target=self.execute, args=(key, date), daemon=True).start()
            return self.snapshot()

    def execute(self, key, date):
        stopped = False
        for take in self.takes:
            row = {"take_id": take["id"], "theme": take["theme"]}
            with self.lock:
                self.report["current"] = take["theme"]
            try:
                result = self.map_with_retry(key, take, date)
                row.update(self.evaluate(result, take["id"], date))
            except requests.HTTPError as error:
                status = error.response.status_code
                reason = {
                    400: "Claude rejected the request. Check API credits and the selected model.",
                    401: "Claude rejected the API key.",
                    403: "The API key lacks permission for this model.",
                    404: "The configured Claude model was unavailable.",
                    429: "Claude reached a rate or spend limit.",
                }.get(status, f"Claude returned HTTP {status}.")
                row.update(status="error", reason=reason)
                if status in {400, 401, 403, 404, 429}:
                    stopped = True
            except requests.RequestException:
                row.update(status="error", reason="Could not reach Claude for this take.")
            except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
                row.update(status="error", reason="Claude returned an unusable map or backtest input.")
            with self.lock:
                self.report["rows"].append(row)
                self.persist()
            if stopped:
                break
        with self.lock:
            self.report["status"] = "stopped" if stopped else "finished"
            if stopped:
                self.report["message"] = "Batch stopped after a Claude credential, billing, model, or rate-limit error."
            self.report["current"] = None
            self.report["finished"] = timestamp()
            self.persist()

    def map_with_retry(self, key, take, date):
        try:
            return self.mapper(key, take, date)
        except requests.HTTPError as error:
            response = error.response
            delay = response.headers.get("retry-after", "")
            if response.status_code != 429 or not delay.isdigit() or not 1 <= int(delay) <= 120:
                raise
            with self.lock:
                self.report["current"] = f'{take["theme"]} (waiting for Claude rate limit)'
            sleep(int(delay))
        return self.mapper(key, take, date)

    def evaluate(self, result, ident, date):
        raw = result["answer"]
        if raw.get("research_status") == "insufficient":
            return {"status": "insufficient", "reason": raw["reason"]}
        deep = validate(raw, ident, date, self.eligible[date])
        if not deep.spotlight:
            return {"status": "insufficient", "reason": "Claude supplied no eligible spotlight stocks."}
        spotlight = Thesis(ident,date,"spotlight","Spotlight","",
                           [Layer("Spotlight","long",.95,"",[{"ticker":t} for t in deep.spotlight],1)],.05)
        add = {t: item["returns"] for t,item in result["extensions"].items()}
        prices = pd.concat([self.base_returns, pd.DataFrame(add, index=self.base_returns.index)], axis=1)
        cfg = ConstructionConfig(max_weight=.25)
        models = {
            "deep": run(deep, prices, date, cfg=cfg, foreign=self.foreign),
            "spotlight": run(spotlight, prices, date, cfg=replace(cfg,max_weight=max(.25,.95/len(deep.spotlight))),
                             foreign=self.foreign),
        }
        nav = {key: [1, *result.nav.to_list()] for key, result in models.items()}
        if not all(isfinite(value) and value > 0 for series in nav.values() for value in series):
            raise ValueError("Invalid portfolio value")
        deep_ret = nav["deep"][-1] - 1
        spotlight_ret = nav["spotlight"][-1] - 1
        return {"status":"tested","title":deep.title,"deep_return":deep_ret,"spotlight_return":spotlight_ret,
                "gap":deep_ret-spotlight_ret,"weeks":len(models["deep"].returns),
                "deep_tickers":deep.tickers(),"spotlight_tickers":deep.spotlight,"added_tickers":sorted(add),
                "missing_weeks":{k:r.missing for k,r in models.items()},
                "drawdown":{k:float(max_drawdown(r.returns)) for k,r in models.items()},
                "nav":nav}
