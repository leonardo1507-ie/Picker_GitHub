"""Reproducible expansion sensitivity using the recorded maps and fixed Codex shortlists."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picker.agent import Layer, Thesis, validate
from picker.backtest import run
from picker.data import load_market
from picker.expanded import ExpandedMarket
from picker.portfolio import ConstructionConfig

DATES = ("2025-04-14", "2025-12-29", "2026-07-06")
MAX_ADDITIONS_PER_TIER = 3
HISTORY_SOURCE = "2025-12-29"


def read(path):
    return json.loads((ROOT / path).read_text())


def augment(raw, candidates, eligible, extra):
    """Add eligible names explicitly distinct from the original selected map."""
    out = deepcopy(raw)
    used = {h["ticker"] for l in out["layers"] for h in l["holdings"]} | set(out["spotlight"])
    added = []
    for layer in out["layers"]:
        if layer.get("role") != "long" or (layer.get("tier") or 0) <= 1:
            continue
        proposed = [t for t in candidates.get(str(layer["tier"]), ())
                    if t in eligible and t in extra and t not in used]
        chosen = proposed[:MAX_ADDITIONS_PER_TIER]
        layer["holdings"] += [{"ticker": t, "why": f"Expanded candidate for {layer['name']}."} for t in chosen]
        used.update(chosen)
        added.extend(chosen)
    return out, added


def summary(bt):
    nav = bt.nav.to_numpy()
    running_max = np.maximum.accumulate(np.r_[1, nav])[1:]
    return {"ret": float(nav[-1]-1), "vol": float(bt.returns.std()*np.sqrt(52)),
            "mdd": float(np.min(nav/running_max-1))}


def main():
    spec = read("data/takes.json")
    cached = read("cache/recorded_demo.json")["responses"]
    path = ROOT / "config/expanded_take_candidates.json"
    candidates = read("config/expanded_take_candidates.json")
    price_path = ROOT / "data/expanded_us.json.gz"
    market = load_market(keep_current_week=False)
    base_r = market.returns
    weeks = [v.date().isoformat() for v in base_r.index]
    ext = ExpandedMarket.load(price_path, DATES)
    results, rows, cohorts = [], [], []
    cfg = ConstructionConfig(scheme="inverse_vol", lookback=26, rebalance_every=4, max_weight=.25)
    for date in DATES:
        base_elig = set(market.eligible_universe(date))
        eligible = base_elig | ext.eligible[date]
        cohorts.append({"date": date, "n_eligible": len(eligible), "n_new": len(ext.eligible[date])})
        for take in spec["takes"]:
            ident = take["id"]
            cached_date = HISTORY_SOURCE if date < HISTORY_SOURCE else date
            raw = json.loads(cached[f"{ident}|{cached_date}"]["text"])
            raw["spotlight"] = [t for t in raw["spotlight"] if t in base_elig and market.universe.at[t,"asset_class"]=="stock"]
            original = validate(raw, ident, date, sorted(base_elig))
            if not original.spotlight:
                raise ValueError(f"{ident} on {date}: no eligible archived spotlight")
            augmented, added = augment(raw, candidates[ident], eligible, ext.eligible[date])
            deep = validate(augmented, ident, date, sorted(eligible))
            added = [t for t in added if t in deep.tickers()]
            new = ext.selected(added, date, weeks)
            spot = Thesis(ident,date,"spotlight","Recorded spotlight","",
                          [Layer("Spotlight","long",.95,"", [{"ticker":t} for t in original.spotlight],1)],.05)
            spot_cfg = replace(cfg, max_weight=max(.25,.95/len(original.spotlight)))
            returns = pd.concat([base_r, pd.DataFrame({t: r["returns"] for t,r in new.items()}, index=base_r.index)],axis=1)
            built = {key: run(th,returns,date,cfg=config,foreign=market.foreign)
                     for key,th,config in (("expanded",deep,cfg),("spotlight",spot,spot_cfg),("original",original,cfg))}
            metrics = {k:summary(v) for k,v in built.items()}
            row = {
                "take_id": ident, "theme": take["theme"], "as_of": date, "end": weeks[-1],
                "weeks": len(built["spotlight"].returns), "eligible_count": len(eligible),
                "expanded_return": metrics["expanded"]["ret"], "spotlight_return": metrics["spotlight"]["ret"],
                "original_return": metrics["original"]["ret"], "added_count": len(added),
                "return_gap": metrics["expanded"]["ret"]-metrics["spotlight"]["ret"],
                "expansion_delta": metrics["expanded"]["ret"]-metrics["original"]["ret"],
                "expanded_vol": metrics["expanded"]["vol"], "spotlight_vol": metrics["spotlight"]["vol"],
                "expanded_drawdown": metrics["expanded"]["mdd"], "spotlight_drawdown": metrics["spotlight"]["mdd"],
                "expanded_missing": built["expanded"].missing, "spotlight_missing": built["spotlight"].missing,
            }
            rows.append({**row,"added_tickers":" ".join(added),"spotlight_tickers":" ".join(original.spotlight)})
            results.append({**row,
                "added":added,"spotlight":original.spotlight,
                "nav":{k:[1,*v.nav.to_list()] for k,v in built.items() if k != "original"},
            })
    out = ROOT/"outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"expanded_take_results.csv",index=False)
    payload = {"method":"recorded Claude maps + fixed Codex expansion shortlist", "cohorts":cohorts, "rows":results,
               "candidate_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
               "expansion_sha256":hashlib.sha256(price_path.read_bytes()).hexdigest()}
    (out/"expanded_take_results.json").write_text(json.dumps(payload,separators=(",",":"),allow_nan=False))
    for date in DATES:
        group = [r for r in results if r["as_of"]==date]
        print(date, len(group), "beat spotlight", sum(r["return_gap"]>1e-10 for r in group),
              "added",sum(r["added_count"]>0 for r in group),"improved after expansion",
              sum(r["expansion_delta"]>1e-10 for r in group))


if __name__=="__main__":
    main()
