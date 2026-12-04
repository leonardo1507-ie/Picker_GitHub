"""Build the Picker app from the study results.

Writes:
    outputs/site/index.html   the app (loads data.json beside it)
    outputs/site/data.json    everything the app shows
    outputs/picker_app.html  the same app with the data inlined (opens offline)

Views: home (the spotlight problem and the fund-of-takes evidence), take pages
(supply-chain tier map, deep vs spotlight, benchmarks; the student's Scenario C
note checked against real prices on the space take), the take list, the
research view, and "write a take" (Claude maps the chain, the browser backtests).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import build_prompt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "app.html"
LIVE_RESEARCH = ROOT / "prompts" / "live_research.txt"


def _r(x, d=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, d)


def _nav(s: pd.Series) -> list:
    return [_r(v) for v in (1 + s).cumprod().tolist()]


def build(path: Path, m, results, pooled_store, met, qual, dv, scoreboard, paired, leak, sc_out, cfg, args, spec, plan,
          hot=None, hot_points=None):
    R = m.returns
    Rw = R
    weeks = [d.strftime("%Y-%m-%d") for d in Rw.index]
    widx = {d: i for i, d in enumerate(Rw.index)}
    u = m.universe
    data = {
        "meta": {"cutoff": args.cutoff, "provider": args.provider, "model": args.model, "config": cfg.label(),
                 "data_end": weeks[-1], "n_random": args.n_random, "cost_bps": cfg.cost_bps,
                 "cost_bps_foreign": cfg.cost_bps_foreign, "borrow_bps": cfg.borrow_bps, "prompt": spec.get("prompt", ""),
                 "live_research": LIVE_RESEARCH.read_text(encoding="utf-8").strip(),
                 "n_universe": int(len(u)), "last_close_note": "The archived snapshot ends on 26 Nov 2026. Research results exclude the unfinished final week."},
        "study_prompts": {f"{t['id']}|{d}": build_prompt(t, d, u, m.eligible_universe(d))
                          for d in spec["as_of_dates"] for t in spec["takes"]},
        "weeks": weeks,
        "R": {t: [_r(v, 5) for v in Rw[t].tolist()] for t in Rw.columns},
        "universe": {t: {"name": str(u.loc[t, "name"]), "sector": u.loc[t, "sector"], "cls": u.loc[t, "asset_class"],
                         "cur": str(u.loc[t, "currency"]) if isinstance(u.loc[t, "currency"], str) else "USD"} for t in u.index},
        "eligible": {d: m.eligible_universe(d) for d in spec["as_of_dates"]},
        "cohorts": [{"as_of": d, "clean": pd.Timestamp(d) >= pd.Timestamp(args.cutoff)} for d in spec["as_of_dates"]],
        "takes": [], "pooled": {}, "plan": plan,
        "scoreboard": json.loads(scoreboard.round(4).to_json(orient="records")),
        "paired": json.loads(paired.round(4).to_json(orient="records")),
        "leakage": json.loads(leak.round(4).to_json(orient="records")),
        "hot": json.loads(hot.round(4).to_json(orient="records")) if hot is not None else [],
        "hot_points": json.loads(hot_points[["as_of", "take_id", "spotlight_vol_before", "vol_cut", "vol_deep", "vol_spotlight"]].round(4).to_json(orient="records")) if hot_points is not None else [],
    }
    for tk in spec["takes"]:
        e = {"id": tk["id"], "author": tk["author"], "theme": tk.get("theme", ""), "text": tk["text"], "proxy": tk["proxy_etf"], "by_date": {}}
        for r in results:
            q = r["quality"]
            if q["take_id"] != tk["id"]:
                continue
            d = q["as_of"]
            th = r["theses"]["deep"]
            first_w = list(r["backtests"]["deep"].weights.values())[0]
            last_w = list(r["backtests"]["deep"].weights.values())[-1]
            mm = met[(met.take_id == tk["id"]) & (met.as_of == d)]
            metrics = {}
            for _, row in mm.iterrows():
                metrics.setdefault(row.window, {})[row.method] = {
                    "ret": _r(row.total_return), "vol": _r(row.vol), "mdd": _r(row.max_dd), "ww": _r(row.worst_week),
                    "sharpe": _r(row.sharpe, 2), "beta": _r(row.get("beta"), 2), "pct": _r(row.get("random_pctile"), 2)}
            e["by_date"][d] = {
                "title": th.title, "thesis": th.thesis, "cash": th.cash, "risks": th.key_risks, "invalidation": th.invalidation,
                "spotlight": th.spotlight,
                "layers": [{"tier": l.tier, "name": l.name, "role": l.role, "budget": _r(l.budget, 3), "bottleneck": l.bottleneck,
                            "rationale": l.rationale,
                            "holdings": [{"t": h["ticker"], "why": h["why"], "w0": _r(first_w.get(h["ticker"], 0)), "w": _r(last_w.get(h["ticker"], 0))}
                                         for h in l.holdings]} for l in th.layers],
                "keyword": r["theses"]["keyword"].tickers(), "start": widx[r["series"]["deep"].index[0]],
                "nav": {k: _nav(s) for k, s in r["series"].items()}, "metrics": metrics,
                "quality": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else (None if isinstance(v, float) and not np.isfinite(v) else v)) for k, v in q.items()},
                "ex_ante": {k: {kk: _r(vv) for kk, vv in v.items()} for k, v in r["ex_ante"].items()},
            }
        data["takes"].append(e)
    for d, ps in pooled_store.items():
        data["pooled"][d] = {"start": widx[ps["deep"].index[0]], **{k: _nav(s) for k, s in ps.items()}}
    data["scenario"] = []
    for sc in sc_out:
        data["scenario"].append({"id": sc["id"], "take_id": sc["take_id"], "as_of": sc["as_of"], "title": sc["title"], "note": sc["note"],
                                 "weights": sc["weights"], "naive": sc["naive"], "table": sc["table"],
                                 "start": widx[sc["series"]["hold"].index[0]], "nav": {k: _nav(s) for k, s in sc["series"].items()},
                                 "exits20": sc["exits20"], "risk": {k: {kk: _r(vv) for kk, vv in v.items()} for k, v in sc["risk"].items()}})
    site_dir = path.parent / "site"
    site_dir.mkdir(exist_ok=True)
    expanded_study = ROOT / "outputs" / "expanded_take_results.json"
    if expanded_study.is_file():
        data["expanded_study"] = json.loads(expanded_study.read_text(encoding="utf-8"))
        for cohort in data["expanded_study"]["cohorts"]:
            date = cohort["date"]
            if date in weeks and date not in data["eligible"]:
                data["eligible"][date] = m.eligible_universe(date)
    js = json.dumps(data, separators=(",", ":"))
    (site_dir / "data.json").write_text(js, encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8")
    (site_dir / "index.html").write_text(html, encoding="utf-8")
    path.write_text(html.replace('<script id="inline-data"></script>',
                                 '<script id="inline-data">window.__PICKER__=' + js.replace("<", "\\u003c") + "</script>"), encoding="utf-8")
