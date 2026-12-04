"""Study design: does going down the supply chain give a steadier way to own a take?

For every take and decision date the agent returns two things: the SPOTLIGHT
(the famous names an investor would buy first) and a DEEP tiered supply-chain
portfolio. Both go through the same construction engine, so the only difference
is which companies are held. Benchmarks:

    deep       the agent's tiered supply-chain portfolio            (Picker)
    spotlight  the agent's own list of headline names               (the problem)
    keyword    TF-IDF keyword screener on the take                  (non-AI baseline)
    proxy_etf  the nearest thematic ETF, buy and hold               (off-the-shelf)
    spy        S&P 500, buy and hold                                (market)
    random     random stocks with the deep portfolio's exact tiers  (null distribution)

Windows (the look-ahead design): pre_cutoff = decision date to the model's
knowledge cutoff (contaminated, diagnostic only); post_cutoff = after it (clean).
"""
from __future__ import annotations

import itertools
import zlib
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import agent, rules
from .agent import Layer, Thesis
from .backtest import run, buy_and_hold
from .data import Market
from .metrics import summary, sharpe_diff_ci, stationary_bootstrap_idx, max_drawdown
from .portfolio import ConstructionConfig, target_weights

GRID = {"scheme": ["equal", "inverse_vol", "hrp"], "lookback": [13, 26, 52],
        "rebalance_every": [4, 13], "max_weight": [0.10, 0.15, 0.25]}
METHODS = ["deep", "spotlight", "keyword", "proxy_etf", "spy"]


def grid_configs(base: ConstructionConfig = ConstructionConfig()) -> list[ConstructionConfig]:
    keys = list(GRID)
    return [ConstructionConfig(**{**asdict(base), **dict(zip(keys, v))}) for v in itertools.product(*GRID.values())]


# --------------------------------------------------------------------------- tuning
def tune_construction(m: Market, takes: list[dict], as_of: str, folds=(2018, 2019, 2020, 2021, 2022),
                      configs: list[ConstructionConfig] | None = None) -> tuple[ConstructionConfig, pd.DataFrame]:
    """Walk-forward selection of construction hyperparameters on 2018-2022, using keyword
    baskets dated ``as_of`` (2017): no LLM output and no test-period data touch the tuning."""
    configs = configs or grid_configs()
    elig = m.eligible_universe(as_of)
    baskets = [rules.keyword_thesis(t, as_of, m.universe, elig) for t in takes]
    R, rf = m.returns, m.returns["BIL"]
    start, end = f"{folds[0] - 1}-12-25", f"{folds[-1]}-12-31"
    rows = []
    for cfg in configs:
        rets = pd.concat([run(b, R, start, end, cfg, foreign=m.foreign).returns.rename(b.take_id) for b in baskets], axis=1)
        for y in folds:
            ry = rets[rets.index.year == y]
            rows.append({"config": cfg.label(), "fold": y, "sharpe": float(np.nanmean([summary(ry[c], rf)["sharpe"] for c in ry]))})
    tab = pd.DataFrame(rows)
    score = tab.groupby("config")["sharpe"].agg(["mean", "std", "min"]).sort_values("mean", ascending=False)
    best = next(c for c in configs if c.label() == score.index[0])
    return best, score.reset_index()


# --------------------------------------------------------------------------- theses
def spotlight_thesis(ai: Thesis, cash: float = 0.05) -> Thesis:
    hold = [{"ticker": t, "why": "spotlight name"} for t in ai.spotlight]
    return Thesis(ai.take_id, ai.as_of, "spotlight", "Spotlight names", "",
                  [Layer("Spotlight", "long", 1 - cash, "The famous names", hold, 1)], cash)


def build_theses(m: Market, take: dict, as_of: str, provider: str, model: str) -> dict:
    elig = m.eligible_universe(as_of)
    ai, raw = agent.ai_thesis(take, as_of, m.universe, elig, provider, model)
    return {"deep": ai, "spotlight": spotlight_thesis(ai), "keyword": rules.keyword_thesis(take, as_of, m.universe, elig),
            "proxy_etf": rules.etf_thesis(take, as_of), "spy": rules.spy_thesis(take["id"], as_of),
            "_raw": raw, "_eligible": elig}


def random_like(th: Thesis, pool: list[str], rng: np.random.Generator) -> Thesis:
    """Same layers, tiers, budgets and cash as ``th``; long/short names drawn at random from ``pool``."""
    used, layers = set(), []
    for l in th.layers:
        if l.role == "hedge":
            hold = l.holdings
        else:
            cand = [p for p in pool if p not in used]
            pick = list(rng.choice(cand, size=len(l.holdings), replace=False))
            used.update(pick)
            hold = [{"ticker": p, "why": "random"} for p in pick]
        layers.append(Layer(l.name, l.role, l.budget, "", hold, l.tier))
    return Thesis(th.take_id, th.as_of, "random", "random", "", layers, th.cash)


# --------------------------------------------------------------------------- windows and risk
def windows(as_of: str, cutoff: str, end: pd.Timestamp) -> dict:
    a, c = pd.Timestamp(as_of), pd.Timestamp(cutoff)
    if a < c:
        return {"full": (a, end), "pre_cutoff": (a, c), "post_cutoff": (c, end)}
    return {"post_cutoff": (a, end)}


def _slice(s: pd.Series, lo, hi) -> pd.Series:
    return s[(s.index > lo) & (s.index <= hi)]


def risk_profile(r: pd.Series) -> dict:
    """Fragility metrics: how violently a portfolio moves, whatever its return."""
    r = r.dropna()
    if len(r) < 4:
        return {}
    q = r.quantile(0.05)
    return {"vol": float(r.std() * np.sqrt(52)), "downside_vol": float(r[r < 0].std() * np.sqrt(52)) if (r < 0).sum() > 1 else np.nan,
            "worst_week": float(r.min()), "cvar5": float(r[r <= q].mean()), "max_dd": max_drawdown(r)}


def ex_ante_risk(th: Thesis, m: Market, as_of: str, cfg: ConstructionConfig, weeks: int = 52) -> dict:
    """Risk of the portfolio's day-one weights over the year *before* the decision.
    Uses only data an investor had on the decision date, so it is not look-ahead."""
    w = target_weights(th, m.returns, pd.Timestamp(as_of), cfg).drop("BIL", errors="ignore")
    hist = m.returns.loc[:as_of, list(w.index)].tail(weeks).fillna(0.0)
    return risk_profile(hist @ w)


def evaluate_take(m: Market, take: dict, as_of: str, cfg: ConstructionConfig, cutoff: str, provider: str,
                  model: str, n_random: int = 50, seed: int = 7) -> dict:
    R, rf, spy = m.returns, m.returns["BIL"], m.returns["SPY"]
    th = build_theses(m, take, as_of, provider, model)
    bt = {k: run(th[k], R, as_of, None, cfg, foreign=m.foreign) for k in ("deep", "spotlight", "keyword")}
    series = {"deep": bt["deep"].returns, "spotlight": bt["spotlight"].returns, "keyword": bt["keyword"].returns,
              "proxy_etf": buy_and_hold(take["proxy_etf"], R, as_of), "spy": buy_and_hold("SPY", R, as_of)}
    end = series["deep"].index[-1]
    wins = windows(as_of, cutoff, end)
    proxy = series["proxy_etf"]
    pool = [t for t in th["_eligible"] if m.universe.loc[t, "asset_class"] == "stock"]
    rng = np.random.default_rng(seed + zlib.crc32(f"{take['id']}{as_of}".encode()) % 1000)
    rand = [run(random_like(th["deep"], pool, rng), R, as_of, None, cfg, foreign=m.foreign).returns for _ in range(n_random)]

    metrics = []
    for wname, (lo, hi) in wins.items():
        for meth, s in series.items():
            ss = _slice(s, lo, hi)
            if len(ss) < 4:
                continue
            extra = dict(turnover=bt[meth].turnover, costs=bt[meth].costs) if meth in bt else {}
            row = {"take_id": take["id"], "theme": take.get("theme", ""), "as_of": as_of, "window": wname, "method": meth,
                   **summary(ss, rf, spy, **extra), **risk_profile(ss), "corr_proxy": float(ss.corr(_slice(proxy, lo, hi)))}
            if meth == "deep" and rand:
                rs = [summary(_slice(r, lo, hi), rf)["sharpe"] for r in rand]
                rv = [_slice(r, lo, hi).std() * np.sqrt(52) for r in rand]
                row["random_pctile"] = float(np.mean(np.array(rs) < row["sharpe"]))
                row["random_vol_pctile"] = float(np.mean(np.array(rv) < row["vol"]))
            metrics.append(row)
    d_t, s_t, k_t = set(th["deep"].tickers()), set(th["spotlight"].tickers()), set(th["keyword"].tickers())
    tiers = {}
    for l in th["deep"].layers:
        if l.role == "long":
            tiers[l.tier or 0] = tiers.get(l.tier or 0, 0) + l.budget
    quality = {"take_id": take["id"], "theme": take.get("theme", ""), "as_of": as_of, "n_holdings": len(d_t),
               "n_spotlight": len(s_t), "n_short": len(th["deep"].tickers("short")),
               "n_foreign": len([t for t in d_t if t in m.foreign]),
               "tier1_budget": round(tiers.get(1, 0.0), 3), "deep_tier_budget": round(sum(v for k, v in tiers.items() if k and k > 1), 3),
               "invalid_rate": th["deep"].report.get("invalid_rate", 0.0),
               "dropped_tickers": " ".join(th["deep"].report.get("invalid_tickers", [])),
               "overlap_spotlight": len(d_t & s_t) / len(d_t | s_t), "jaccard_vs_keyword": len(d_t & k_t) / len(d_t | k_t),
               "missing_position_weeks": bt["deep"].missing}
    ex_ante = {k: ex_ante_risk(th[k], m, as_of, cfg) for k in ("deep", "spotlight")}
    return {"theses": th, "backtests": bt, "series": series, "random": rand, "metrics": metrics,
            "quality": quality, "windows": wins, "ex_ante": ex_ante}


# --------------------------------------------------------------------------- aggregation
def pooled(results: list[dict], as_of: str, method: str) -> pd.Series:
    """Equal-weight 'fund of takes' for one decision date: average weekly return across takes."""
    cols = [r["series"][method].rename(r["quality"]["take_id"]) for r in results if r["quality"]["as_of"] == as_of]
    return pd.concat(cols, axis=1).mean(axis=1)


def vol_ratio_ci(a: pd.Series, b: pd.Series, n_boot: int = 2000, mean_block: float = 4, seed: int = 7) -> dict:
    """Paired block-bootstrap CI for vol(a)/vol(b) - 1 on the same weeks."""
    df = pd.concat([a, b], axis=1).dropna().values
    point = df[:, 0].std(ddof=1) / df[:, 1].std(ddof=1) - 1
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = stationary_bootstrap_idx(len(df), mean_block, rng)
        bs.append(df[i, 0].std(ddof=1) / df[i, 1].std(ddof=1) - 1)
    return {"vol_change": float(point), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
            "weeks": len(df)}


def paired_tests(m: Market, ps: dict, wins: dict) -> pd.DataFrame:
    rf = m.returns["BIL"]
    rows = []
    for wname, (lo, hi) in wins.items():
        a = _slice(ps["deep"], lo, hi)
        for other in ("spotlight", "keyword", "proxy_etf", "spy"):
            b = _slice(ps[other], lo, hi)
            rows.append({"window": wname, "comparison": f"deep vs {other}", **{f"sharpe_{k}": v for k, v in sharpe_diff_ci(a, b, rf).items()},
                         **{f"vol_{k}": v for k, v in vol_ratio_ci(a, b).items() if k != "weeks"}})
    return pd.DataFrame(rows)


def regime_labels(m: Market) -> pd.DataFrame:
    """Market state at the start of each week, from SPY data up to the prior week only."""
    spy = m.returns["SPY"].fillna(0)
    nav = (1 + spy).cumprod()
    dd = (nav / nav.cummax() - 1).shift(1)
    vol = spy.rolling(13).std().shift(1)
    vol_med = vol.expanding(52).median()
    return pd.DataFrame({"drawdown": np.where(dd <= -0.05, "SPY in drawdown >5%", "SPY near highs"),
                         "volatility": np.where(vol > vol_med, "high vol", "low vol")}, index=spy.index)


def regime_table(m: Market, ps: dict, lo, hi) -> pd.DataFrame:
    lab = regime_labels(m)
    rows = []
    for dim in ("drawdown", "volatility"):
        for state in sorted(lab[dim].unique()):
            wk = lab.index[lab[dim] == state]
            for meth, s in ps.items():
                ss = _slice(s, lo, hi)
                ss = ss[ss.index.isin(wk)]
                if len(ss) < 4:
                    continue
                rows.append({"dimension": dim, "state": state, "method": meth, "weeks": len(ss),
                             "ann_return": float(ss.mean() * 52), "vol": float(ss.std() * np.sqrt(52)), "worst_week": float(ss.min())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the student's own portfolio
def hold_weights(weights: dict, R: pd.DataFrame, start, end=None) -> pd.Series:
    """Buy at the close of ``start`` and hold, no rebalancing (weights drift)."""
    r = R.loc[start:end, list(weights)].iloc[1:].fillna(0.0)
    w = pd.Series(weights, dtype=float)
    out = []
    for _, row in r.iterrows():
        rp = float((w * row).sum()) / w.sum()
        out.append(rp)
        w = w * (1 + row)
    return pd.Series(out, r.index)


def trailing_stop(weights: dict, R: pd.DataFrame, rf: pd.Series, start, stop: float = 0.20, ratchet: tuple | None = None,
                  end=None) -> tuple[pd.Series, list]:
    """Per-position trailing stop on weekly closes: sell a holding when it closes `stop` below its
    highest weekly close since purchase; proceeds earn T-bills. ``ratchet=(gain, tighter_stop)``
    tightens the stop once the holding is up more than ``gain``. Weekly closes understate
    intraweek drawdowns, so a daily stop would trigger earlier and at different prices."""
    r = R.loc[start:end, list(weights)].iloc[1:].fillna(0.0)
    val = pd.Series(weights, dtype=float)
    peak = val.copy()
    cash, out, exits = 0.0, [], []
    total = float(val.sum())
    for d, row in r.iterrows():
        cash *= 1 + float(rf.get(d, 0.0) or 0.0)
        live = val > 0
        val[live] = val[live] * (1 + row[live])
        peak = np.maximum(peak, val)
        for t in val.index[live]:
            s = stop
            if ratchet and val[t] / weights[t] - 1 > ratchet[0]:
                s = ratchet[1]
            if val[t] < peak[t] * (1 - s):
                exits.append({"ticker": t, "week": str(d.date()), "gain": float(val[t] / weights[t] - 1)})
                cash += val[t]
                val[t] = 0.0
        new_total = float(val.sum()) + cash
        out.append(new_total / total - 1)
        total = new_total
    return pd.Series(out, r.index), exits
