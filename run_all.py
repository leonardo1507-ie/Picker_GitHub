"""Picker end-to-end study: takes -> supply-chain portfolios -> backtests -> evaluation -> app.

    python run_all.py                       # demo: replays recorded agent answers, no API key
    python run_all.py --provider anthropic --model <pinned-model-id> --cutoff YYYY-MM-DD
    python run_all.py --provider cache --model <same-model-id> --cutoff YYYY-MM-DD   # offline rerun

Every table and figure of the manuscript is written to outputs/.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from picker import data as tdata, evaluate as ev, site, trader, volforecast as vf, portfolio as pf  # noqa: E402
from picker.agent import prompt_hash  # noqa: E402
from picker.backtest import run  # noqa: E402
from picker.data import load_market, data_report, sha256, DATA_DIR  # noqa: E402
from picker.metrics import summary  # noqa: E402
from picker.portfolio import ConstructionConfig, target_weights  # noqa: E402

ROOT = Path(__file__).resolve().parent
LABEL = {"deep": "Picker deep supply chain", "spotlight": "Spotlight names", "keyword": "Keyword screen",
         "proxy_etf": "Theme ETF", "spy": "S&P 500"}
COLORS = {"deep": "#1f5fd1", "spotlight": "#e2552d", "keyword": "#c79a1e", "proxy_etf": "#8a8f98", "spy": "#1f1f1f"}
# What the student's Scenario C note reported (local-currency price returns, 2 Jan - 25 Nov 2026)
SCENARIO_C_CLAIMS = {"portfolio_hold": 0.318, "naive_rklb_rdw": -0.375, "stop_20": 0.806, "ratchet": 1.124,
                     "VNP.TO": 0.664, "MTRN": 0.447, "CACI": 0.171, "COHR": 0.143, "AIR.PA": 0.069, "ETN": -0.029,
                     "MCHP": -0.113, "RKLB": -0.402, "RDW": -0.348}


def _label_points(ax, xs, ys, labels, fontsize=6.5, step=7):
    """Annotate scatter points without overlapping labels.

    Each label starts just right of its point and is nudged up or down in `step`-point
    increments until its box clears every label already placed. Moved labels get a thin
    leader line back to their point.
    """
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0                                   # pixels per point
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    marker = 3.5 * px                                     # half-size of a default marker in pixels
    taken = [Bbox.from_extents(x - marker, y - marker, x + marker, y + marker) for x, y in pts]
    area = ax.get_window_extent(renderer)
    candidates = [(dx, dy) for dy in [0] + [s * k * step for k in range(1, 12) for s in (1, -1)]
                  for dx in (6, None)]                    # None = place to the left of the point
    order = sorted(range(len(xs)), key=lambda i: (-ys[i], xs[i]))
    for i in order:
        probe = ax.text(0, 0, labels[i], fontsize=fontsize)
        w, h = (lambda e: (e.width, e.height))(probe.get_window_extent(renderer))
        probe.remove()
        x0, y0 = pts[i]
        best = None
        for dx, dy in candidates:
            left = dx is None
            ox = -6 - w / px if left else dx
            box = Bbox.from_bounds(x0 + ox * px, y0 + dy * px - h / 2, w, h).padded(1)
            if area.contains(box.x0, box.y0) and area.contains(box.x1, box.y1) \
                    and not any(box.overlaps(b) for b in taken):
                best = (ox, dy, box)
                break
        if best is None:
            best = (6, 0, Bbox.from_bounds(x0 + 6 * px, y0 - h / 2, w, h))
        ox, dy, box = best
        ax.annotate(labels[i], (xs[i], ys[i]), xytext=(ox, dy), textcoords="offset points",
                    fontsize=fontsize, color="#444", va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.5, shrinkA=0, shrinkB=3)
                    if dy else None)
        taken.append(box)


def fmt_pct(x, d=1):
    return "" if pd.isna(x) else f"{x * 100:.{d}f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="recorded", choices=["recorded", "cache", "anthropic", "openai"])
    ap.add_argument("--model", default="recorded")
    ap.add_argument("--cutoff", default=None, help="model knowledge cutoff (YYYY-MM-DD); splits pre/post windows")
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--retune", action="store_true", help="rerun the hyperparameter search instead of loading the frozen config")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    if a.n_random < 1:
        ap.error("--n-random must be positive")
    t0 = time.time()
    out = ROOT / a.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    spec = json.loads((DATA_DIR / "takes.json").read_text())
    takes, dates = spec["takes"], spec["as_of_dates"]
    if a.cutoff is None:
        if a.provider != "recorded":
            raise SystemExit("--cutoff is required for live models: it defines the out-of-sample window")
        a.cutoff = json.loads((ROOT / "cache" / "recorded_demo.json").read_text())["_provenance"]["knowledge_cutoff"]
    m = load_market(keep_current_week=False)
    R, rf, spy = m.returns, m.returns["BIL"], m.returns["SPY"]
    last_week = R.index[-1]
    print(f"[data] {m.prices.shape[1]} tickers, {m.prices.index[0].date()} -> week of {last_week.date()}")

    # ---------------------------------------------------------------- 1. data
    rep = data_report(m)
    rep["currency"] = m.universe["currency"]
    rep.to_csv(out / "data_report.csv")
    pd.DataFrame(tdata.CLEANING_LOG, columns=["series", "week", "raw_value"]).to_csv(out / "data_cleaning_log.csv", index=False)
    hashes = {f: sha256(DATA_DIR / f) for f in ["prices_weekly.csv", "meta.csv", "universe_tags.csv", "takes.json", "listing_overrides.csv"]}

    # ---------------------------------------------------------------- 2. tuning (2018-2022 only)
    frozen = ROOT / "config" / "frozen_construction.json"
    if a.retune or not frozen.exists():
        print("[tune] walk-forward search on 2018-2022 keyword baskets ...")
        cfg, tune = ev.tune_construction(m, takes, spec["tuning_as_of"])
        tune.to_csv(out / "tuning_results.csv", index=False)
        frozen.parent.mkdir(exist_ok=True)
        frozen.write_text(json.dumps({"config": asdict(cfg), "selected_on": "2018-2022 folds",
                                      "data_sha256": hashes["prices_weekly.csv"]}, indent=1))
    cfg = ConstructionConfig(**json.loads(frozen.read_text())["config"])
    print(f"[tune] frozen construction config: {cfg.label()}")

    # ---------------------------------------------------------------- 2b. ML volatility forecast for sizing
    # GBM hyperparameters: folds 2019-2022 (frozen). Forecaster choice: folds 2023-2025.
    # 2026 is reported once as an untouched test and never used for any choice.
    panel = vf.build_panel(R, m.universe)
    vfile = ROOT / "config" / "frozen_volmodel.json"
    if a.retune or not vfile.exists():
        print("[vol] tuning gradient boosting on 2019-2022 folds ...")
        gbm_params, vtune = vf.tune_gbm(panel)
        vtune.to_csv(ROOT / "config" / "vol_tuning_folds.csv", index=False)
        vfile.write_text(json.dumps({"gbm_params": gbm_params, "tuned_on": "2019-2022 folds", "criterion": "QLIKE", "validation": "fully observed targets within each fold",
                                     "data_sha256": hashes["prices_weekly.csv"]}, indent=1))
    gbm_params = json.loads(vfile.read_text())["gbm_params"]
    first_decision = pd.Timestamp(min(dates))
    winner, vsel = vf.select_forecaster(panel, gbm_params, available_by=first_decision)
    _, vtest = vf.select_forecaster(panel, gbm_params, folds=(2026,))
    vsel["stage"], vtest["stage"] = "selection 2023-2025", "held-out forecast evaluation 2026"
    vol_tab = pd.concat([vsel, vtest])
    vol_tab.to_csv(out / "vol_forecast_accuracy.csv", index=False)
    vol_summary = vol_tab.groupby(["stage", "model"])[["qlike", "mse_logvol", "oos_r2_vs_trailing", "n"]].agg(
        {"qlike": "mean", "mse_logvol": "mean", "oos_r2_vs_trailing": "mean", "n": "sum"}).reset_index()
    cfg_trailing = cfg
    if winner != "trailing":
        pf.set_vol_forecast(vf.forecast_panel(panel, winner, gbm_params, start=str(first_decision.date())))
        cfg = replace(cfg, vol_source="forecast")
    print(f"[vol] forecaster selected on 2023-2025: {winner}; sizing config {cfg.label()} ({cfg.vol_source})")

    # ---------------------------------------------------------------- 3. evaluate every take x date
    results = []
    for d in dates:
        for tk in takes:
            r = ev.evaluate_take(m, tk, d, cfg, a.cutoff, a.provider, a.model, n_random=a.n_random)
            results.append(r)
            mm = {x["method"]: x for x in r["metrics"] if x["window"] == ("full" if "full" in r["windows"] else "post_cutoff")}
            print(f"[eval] {d} {tk['id']:<24} vol deep {mm['deep']['vol']:.2f} vs spotlight {mm['spotlight']['vol']:.2f} | "
                  f"return {mm['deep']['total_return']:+.1%} vs {mm['spotlight']['total_return']:+.1%}")
    met = pd.DataFrame([x for r in results for x in r["metrics"]])
    qual = pd.DataFrame([r["quality"] for r in results])
    exa = pd.DataFrame([{"take_id": r["quality"]["take_id"], "as_of": r["quality"]["as_of"], "method": k, **v}
                        for r in results for k, v in r["ex_ante"].items()])
    met.to_csv(out / "metrics_by_take.csv", index=False)
    qual.to_csv(out / "translation_quality.csv", index=False)
    exa.to_csv(out / "ex_ante_risk.csv", index=False)

    # ---------------------------------------------------------------- 4. pooled fund of takes
    pooled_rows, paired, pooled_store = [], [], {}
    for d in dates:
        ps = {k: ev.pooled(results, d, k) for k in ev.METHODS}
        pooled_store[d] = ps
        wins = ev.windows(d, a.cutoff, last_week)
        for wname, (lo, hi) in wins.items():
            for k, s in ps.items():
                ss = ev._slice(s, lo, hi)
                extra = (None, None)
                if k in ("deep", "spotlight", "keyword"):
                    sub = [r for r in results if r["quality"]["as_of"] == d]
                    extra = (pd.concat([r["backtests"][k].turnover for r in sub], axis=1).mean(axis=1),
                             pd.concat([r["backtests"][k].costs for r in sub], axis=1).mean(axis=1))
                pooled_rows.append({"cohort": d, "window": wname, "method": LABEL[k], **summary(ss, rf, spy, *extra), **ev.risk_profile(ss)})
        pt = ev.paired_tests(m, ps, wins)
        pt.insert(0, "cohort", d)
        paired.append(pt)
    pooled_df = pd.DataFrame(pooled_rows)
    paired_df = pd.concat(paired)
    pooled_df.to_csv(out / "pooled_performance.csv", index=False)
    paired_df.to_csv(out / "paired_tests.csv", index=False)

    # ---------------------------------------------------------------- 5. deep vs spotlight, take by take
    dv = met[met.method.isin(["deep", "spotlight"])].pivot_table(index=["as_of", "take_id", "theme", "window"], columns="method",
                                                                   values=["vol", "max_dd", "worst_week", "total_return", "sharpe"]).reset_index()
    dv.columns = ["_".join([c for c in col if c]) for col in dv.columns]
    dv["vol_cut"] = 1 - dv["vol_deep"] / dv["vol_spotlight"]
    dv["dd_cut"] = 1 - dv["max_dd_deep"] / dv["max_dd_spotlight"].replace(0, np.nan)
    dv.to_csv(out / "deep_vs_spotlight.csv", index=False)
    scoreboard = dv.groupby(["as_of", "window"]).agg(takes=("take_id", "count"), lower_vol=("vol_cut", lambda x: int((x > 0).sum())),
                                                     median_vol_cut=("vol_cut", "median"),
                                                     shallower_dd=("dd_cut", lambda x: int((x > 0).sum())),
                                                     median_dd_cut=("dd_cut", "median"),
                                                     higher_sharpe=("sharpe_deep", lambda x: 0)).reset_index()
    hs = dv.assign(h=dv.sharpe_deep > dv.sharpe_spotlight).groupby(["as_of", "window"]).h.sum().values
    scoreboard["higher_sharpe"] = hs
    exa_p = exa.pivot_table(index=["as_of", "take_id"], columns="method", values=["vol", "max_dd"]).reset_index()
    exa_p.columns = ["_".join([c for c in col if c]) for col in exa_p.columns]
    ex_ante_summary = {"takes": len(exa_p), "deep_lower_vol": int((exa_p.vol_deep < exa_p.vol_spotlight).sum()),
                       "median_vol_deep": float(exa_p.vol_deep.median()), "median_vol_spotlight": float(exa_p.vol_spotlight.median())}

    # ---------------------------------------------------------------- 5b. when does going deep help? (ex-ante "hot spotlight" test)
    # Trailing spotlight volatility is observable at each decision, but the pooled
    # sample median is descriptive and uses both cohorts.
    ex_sp = exa[exa.method == "spotlight"][["as_of", "take_id", "vol"]].rename(columns={"vol": "spotlight_vol_before"})
    main_win = dv[dv.window.eq(dv.as_of.map({
        d: "full" if "full" in ev.windows(d, a.cutoff, last_week) else "post_cutoff" for d in dates
    }))]
    clean_win = dv[dv.window == "post_cutoff"]
    hot_rows = []
    for label, frame in [("whole period", main_win), ("after cutoff only", clean_win)]:
        x = frame.merge(ex_sp, on=["as_of", "take_id"])
        med = x.spotlight_vol_before.median()
        x["spotlight_state"] = np.where(x.spotlight_vol_before > med, "hot spotlight", "calm spotlight")
        for st, g in x.groupby("spotlight_state"):
            hot_rows.append({"window": label, "group": st, "take_dates": len(g), "threshold": float(med),
                             "deep_calmer": int((g.vol_cut > 0).sum()), "median_vol_cut": float(g.vol_cut.median()),
                             "deep_shallower_dd": int((g.dd_cut > 0).sum()), "median_return_gap": float((g.total_return_deep - g.total_return_spotlight).median())})
        hot_rows.append({"window": label, "group": "spearman(spotlight vol before, vol cut)", "take_dates": len(x),
                         "threshold": float(med), "deep_calmer": None,
                         "median_vol_cut": float(x.spotlight_vol_before.corr(x.vol_cut, method="spearman")), "deep_shallower_dd": None, "median_return_gap": None})
    hot = pd.DataFrame(hot_rows)
    hot.to_csv(out / "hot_spotlight.csv", index=False)
    main_win.merge(ex_sp, on=["as_of", "take_id"]).to_csv(out / "hot_spotlight_points.csv", index=False)

    # ---------------------------------------------------------------- 6. leakage diagnostic
    lk = met[met.window.isin(["pre_cutoff", "post_cutoff"]) & (met.method == "deep")][["as_of", "take_id", "window", "sharpe", "random_pctile", "random_vol_pctile"]]
    lk = lk.merge(dv[["as_of", "take_id", "window", "sharpe_spotlight", "vol_cut"]], on=["as_of", "take_id", "window"])
    lk["deep_minus_spotlight_sharpe"] = lk["sharpe"] - lk["sharpe_spotlight"]
    lk.to_csv(out / "leakage_diagnostic.csv", index=False)
    leak = lk.groupby(["as_of", "window"]).agg(takes=("take_id", "count"), deep_sharpe=("sharpe", "mean"),
                                               deep_minus_spotlight=("deep_minus_spotlight_sharpe", "mean"),
                                               random_pctile=("random_pctile", "mean"), vol_cut=("vol_cut", "median")).reset_index()

    # ---------------------------------------------------------------- 7. the student's Scenario C note, on real data
    sc_out = []
    for up in spec.get("user_portfolios", []):
        d = up["as_of"]
        hold = ev.hold_weights(up["weights"], R, d)
        naive = ev.hold_weights(up["naive"], R, d)
        stop20, ex20 = ev.trailing_stop(up["weights"], R, rf, d, 0.20)
        ratch, exr = ev.trailing_stop(up["weights"], R, rf, d, 0.20, ratchet=(1.0, 0.10))
        per = {t: float(m.prices[t].iloc[-1] / m.prices.loc[d, t] - 1) for t in up["weights"]}
        rows = [{"strategy": "Scenario C, buy and hold", "measured": float((1 + hold).prod() - 1), "claimed": SCENARIO_C_CLAIMS["portfolio_hold"]},
                {"strategy": "Naive spotlight (RKLB + RDW 50/50)", "measured": float((1 + naive).prod() - 1), "claimed": SCENARIO_C_CLAIMS["naive_rklb_rdw"]},
                {"strategy": "20% trailing stop (weekly closes)", "measured": float((1 + stop20).prod() - 1), "claimed": SCENARIO_C_CLAIMS["stop_20"]},
                {"strategy": "Ratchet stop 20% -> 10% after +100% (weekly)", "measured": float((1 + ratch).prod() - 1), "claimed": SCENARIO_C_CLAIMS["ratchet"]}]
        rows += [{"strategy": f"{t} (USD total return)", "measured": v, "claimed": SCENARIO_C_CLAIMS.get(t)} for t, v in per.items()]
        tab = pd.DataFrame(rows)
        tab["gap"] = tab["measured"] - tab["claimed"]
        tab.to_csv(out / "scenario_c_replication.csv", index=False)
        sc_out.append({**up, "table": tab.round(4).to_dict("records"), "series": {"hold": hold, "naive": naive, "stop20": stop20, "ratchet": ratch},
                       "exits20": ex20, "exits_ratchet": exr,
                       "risk": {k: ev.risk_profile(s) for k, s in {"hold": hold, "naive": naive}.items()}})

    # ---------------------------------------------------------------- 8. robustness
    d0 = dates[0]
    w0 = (pd.Timestamp(d0), last_week)
    regimes = ev.regime_table(m, pooled_store[d0], *w0)
    regimes.to_csv(out / "robustness_regimes.csv", index=False)
    sub0 = [r for r in results if r["quality"]["as_of"] == d0]
    cost_rows = []
    for mult in (0, 1, 2, 4):
        c2 = ConstructionConfig(**{**asdict(cfg), "cost_bps": cfg.cost_bps * mult, "cost_bps_foreign": cfg.cost_bps_foreign * mult})
        for k in ("deep", "spotlight"):
            rs = pd.concat([run(r["theses"][k], R, d0, None, c2, foreign=m.foreign).returns for r in sub0], axis=1).mean(axis=1)
            cost_rows.append({"cost_multiple": mult, "us_bps": c2.cost_bps, "foreign_bps": c2.cost_bps_foreign, "method": LABEL[k],
                              "sharpe_full": summary(rs, rf)["sharpe"], "total_return": float((1 + rs).prod() - 1)})
    costs_df = pd.DataFrame(cost_rows)
    costs_df.to_csv(out / "robustness_costs.csv", index=False)
    sens_rows = []
    for c2 in [c for c in ev.grid_configs() if c.lookback == 26 and c.rebalance_every == 4] + [cfg_trailing, cfg]:
        rs = {k: pd.concat([run(r["theses"][k], R, d0, None, c2, foreign=m.foreign).returns for r in sub0], axis=1).mean(axis=1)
              for k in ("deep", "spotlight")}
        sens_rows.append({"config": c2.label() + f" [{c2.vol_source} vol]" + (" (frozen)" if c2 == cfg else ""),
                          "deep_vol": float(rs["deep"].std() * np.sqrt(52)), "spotlight_vol": float(rs["spotlight"].std() * np.sqrt(52)),
                          "deep_sharpe": summary(rs["deep"], rf)["sharpe"], "spotlight_sharpe": summary(rs["spotlight"], rf)["sharpe"]})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out / "robustness_construction.csv", index=False)

    # ---------------------------------------------------------------- 8b. error analysis and money terms
    err = main_win.merge(ex_sp, on=["as_of", "take_id"]).merge(qual, on=["as_of", "take_id"], how="left", suffixes=("", "_q"))
    err["return_gap"] = err.total_return_deep - err.total_return_spotlight
    err["outcome"] = np.select([err.vol_cut <= 0, err.return_gap < -0.10], ["deep NOT calmer", "calmer but lagged >10 pts"], "worked")
    keep = [c for c in ["as_of", "take_id", "outcome", "spotlight_vol_before", "vol_spotlight", "vol_deep", "vol_cut", "return_gap",
                        "n_holdings", "n_foreign", "tier1_budget", "deep_tier_budget"] if c in err.columns]
    err = err[keep].sort_values("vol_cut")
    err.to_csv(out / "error_analysis.csv", index=False)
    money = []
    for k in ("deep", "spotlight", "spy"):
        s0 = ev._slice(pooled_store[d0][k], *w0)
        nav = 100_000 * (1 + s0).cumprod()
        money.append({"method": LABEL[k], "end_value": float(nav.iloc[-1]), "worst_week_usd": float(100_000 * s0.min()),
                      "max_drawdown_usd": float((nav / nav.cummax() - 1).min() * nav.cummax()[(nav / nav.cummax() - 1).idxmin()]),
                      "weeks_down_5pct_or_more": int((s0 <= -0.05).sum())})
    money_df = pd.DataFrame(money)
    money_df.to_csv(out / "money_terms.csv", index=False)

    # ---------------------------------------------------------------- 9. figures
    fig, axes = plt.subplots(1, len(dates), figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    for ax, d in zip(np.atleast_1d(axes), dates):
        for k, s in pooled_store[d].items():
            ax.plot((1 + s).cumprod(), label=LABEL[k], color=COLORS[k], lw=2.2 if k in ("deep", "spotlight") else 1.1)
        if pd.Timestamp(a.cutoff) > pd.Timestamp(d):
            ax.axvline(pd.Timestamp(a.cutoff), color="#c0392b", ls="--", lw=1)
        ax.set_title(f"Takes dated {d}\nfund of {len(takes)} takes, growth of $1", fontsize=10)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures/fig1_pooled_nav.png", dpi=150)
    plt.close(fig)

    sub = main_win[main_win.as_of == d0].sort_values("vol_spotlight")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(sub))
    ax.hlines(y, sub.vol_deep, sub.vol_spotlight, color="#bbb", lw=2)
    ax.scatter(sub.vol_spotlight, y, color=COLORS["spotlight"], label="Spotlight names", zorder=3)
    ax.scatter(sub.vol_deep, y, color=COLORS["deep"], label="Picker deep supply chain", zorder=3)
    ax.set_yticks(y, sub.take_id, fontsize=8)
    ax.set_xlabel("Annualised volatility, 2 Jan 2026 to latest close")
    ax.set_title("Same take, two ways to own it: volatility", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figures/fig2_vol_deep_vs_spotlight.png", dpi=150)
    plt.close(fig)

    hp = main_win.merge(ex_sp, on=["as_of", "take_id"])
    fig, ax = plt.subplots(figsize=(8, 6))
    for d, mk in zip(dates, ["o", "s"]):
        g = hp[hp.as_of == d]
        ax.scatter(g.spotlight_vol_before, g.vol_cut, marker=mk, color=COLORS["deep"], alpha=.8, label=f"takes dated {d}")
    ax.axhline(0, color="#333", lw=.8)
    ax.axvline(hp.spotlight_vol_before.median(), color="#c0392b", ls="--", lw=.8)
    ax.set_xlabel("Spotlight volatility in the 52 weeks before the decision (known in advance)")
    ax.set_ylabel("Volatility cut from going deep")
    ax.set_title("Going deep helps most when the spotlight is hot", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(right=hp.spotlight_vol_before.max() + 0.16)
    fig.tight_layout()
    _label_points(ax, hp.spotlight_vol_before.tolist(), hp.vol_cut.tolist(), hp.take_id.tolist())
    fig.savefig(out / "figures/fig4_hot_spotlight.png", dpi=150)
    plt.close(fig)

    if sc_out:
        sc = sc_out[0]
        fig, ax = plt.subplots(figsize=(8, 4))
        for k, lab, col in [("hold", "Scenario C, buy and hold", COLORS["deep"]), ("naive", "Naive RKLB + RDW", COLORS["spotlight"]),
                            ("stop20", "Scenario C with 20% trailing stop", "#2e9e6b")]:
            ax.plot((1 + sc["series"][k]).cumprod(), label=lab, color=col, lw=2)
        ax.plot((1 + ev._slice(spy, pd.Timestamp(sc["as_of"]), last_week)).cumprod(), label="S&P 500", color=COLORS["spy"], lw=1, ls="--")
        ax.set_title("Your Scenario C note, rebuilt on real prices (USD, total return)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        fig.tight_layout()
        fig.savefig(out / "figures/fig3_scenario_c.png", dpi=150)
        plt.close(fig)

    # ---------------------------------------------------------------- 10. paper-trade plan for the user's take
    demo = next(r for r in results if r["quality"]["as_of"] == dates[-1] and r["quality"]["take_id"] == takes[0]["id"])
    tgt = target_weights(demo["theses"]["deep"], R, last_week, cfg)
    broker = trader.PaperBroker(last_prices=m.prices.loc[last_week].dropna().to_dict(), starting_cash=100_000)
    plan = trader.rebalance(tgt, broker, dry_run=True)
    (out / "paper_trade_plan.json").write_text(json.dumps({"take": takes[0]["id"], "week": str(last_week.date()),
                                                            "target_weights": tgt.round(4).to_dict(), **plan}, indent=1))

    # ---------------------------------------------------------------- 11. results.md + metrics.json
    show = pooled_df[["cohort", "window", "method", "total_return", "vol", "max_dd", "worst_week", "sharpe", "beta", "turnover_annual", "cost_drag_annual"]].copy()
    for c in ["total_return", "vol", "max_dd", "worst_week", "cost_drag_annual"]:
        show[c] = show[c].map(fmt_pct)
    tune_tab = pd.read_csv(out / "tuning_results.csv") if (out / "tuning_results.csv").exists() else None
    md = ["# Picker results\n",
          f"Provider `{a.provider}` · model `{a.model}` · knowledge cutoff for the split **{a.cutoff}** · prompt hash `{prompt_hash()}` · "
          f"config `{cfg.label()}` · costs {cfg.cost_bps:.0f} bps US / {cfg.cost_bps_foreign:.0f} bps non-US · data sha256 `{hashes['prices_weekly.csv'][:12]}` · "
          f"latest week {last_week.date()} · random portfolios per take {a.n_random}\n",
          "## 1. Fund of all takes, by method\n", md_table(show),
          "\n## 2. Deep vs spotlight, take by take (scoreboard)\n", md_table(scoreboard),
          f"\nEx-ante (52 weeks before the decision, day-one weights): deep had lower volatility than spotlight in {ex_ante_summary['deep_lower_vol']} of {ex_ante_summary['takes']} take-dates "
          f"(median {ex_ante_summary['median_vol_deep']:.1%} vs {ex_ante_summary['median_vol_spotlight']:.1%}).\n",
          "\n## 2b. When does going deep help? Ex-ante spotlight volatility, median split\n", md_table(hot),
          "\n## 3. Paired tests on the fund of takes (stationary block bootstrap, 2,000 draws)\n", md_table(paired_df.round(3)),
          "\n## 4. Leakage diagnostic\n", md_table(leak.round(3)),
          "\n## 5. Per take, deep vs spotlight\n", md_table(dv.round(3)),
          "\n## 6. Your Scenario C note on real data\n", md_table(pd.read_csv(out / "scenario_c_replication.csv").round(3)) if sc_out else "",
          "\n## 7. Translation quality\n", md_table(qual.round(3)),
          "\n## 8. Robustness: market regimes (cohort " + d0 + ")\n", md_table(regimes.round(3)),
          "\n## 9. Robustness: trading costs\n", md_table(costs_df.round(3)),
          "\n## 10. Robustness: construction hyperparameters and volatility source\n", md_table(sens_df.round(3)),
          f"\n## 12. ML volatility forecast (winner on 2023-2025: {winner}; GBM params {gbm_params})\n", md_table(vol_summary.round(4)),
          "\n## 13. Error analysis (main window, sorted by volatility cut)\n", md_table(err.round(3)),
          f"\n## 14. In money: $100,000 in the fund of takes from {d0}\n", md_table(money_df.round(0))]
    if tune_tab is not None:
        md += [f"\n## 11. Hyperparameter search (walk-forward folds 2018-2022, top 10 of {len(tune_tab)})\n", md_table(tune_tab.head(10).round(3))]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    metrics_json = {"provider": a.provider, "model": a.model, "cutoff": a.cutoff, "prompt_hash": prompt_hash(), "config": asdict(cfg),
                    "data_sha256": hashes, "latest_week": str(last_week.date()), "runtime_s": round(time.time() - t0, 1),
                    "pooled": pooled_df.to_dict("records"), "paired": paired_df.to_dict("records"), "scoreboard": scoreboard.to_dict("records"),
                    "ex_ante": ex_ante_summary, "leakage": leak.to_dict("records"), "hot_spotlight": hot.to_dict("records"),
                    "vol_forecast": {"winner": winner, "gbm_params": gbm_params, "table": vol_summary.to_dict("records")},
                    "error_analysis": err.to_dict("records"), "money": money_df.to_dict("records")}
    (out / "metrics.json").write_text(json.dumps(metrics_json, indent=1, default=str), encoding="utf-8")

    # ---------------------------------------------------------------- 12. app
    spec["prompt"] = (ROOT / "prompts" / "take_to_supply_chain_v2.txt").read_text(encoding="utf-8")
    site.build(out / "picker_app.html", m, results, pooled_store, met, qual, dv, scoreboard, paired_df, leak, sc_out, cfg, a, spec, plan,
               hot=hot, hot_points=main_win.merge(ex_sp, on=["as_of", "take_id"]))
    print(f"[done] {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
