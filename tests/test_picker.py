"""Tests for the rules that make the study valid: no look-ahead, point-in-time universe,
validation of model output, backtest accounting, metrics and the paper trader."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picker import agent, rules, trader  # noqa: E402
from picker.agent import Layer, Thesis, validate  # noqa: E402
from picker.backtest import run  # noqa: E402
from picker.data import load_market  # noqa: E402
from picker.metrics import max_drawdown, summary  # noqa: E402
from picker.portfolio import ConstructionConfig, target_weights  # noqa: E402


@pytest.fixture(scope="module")
def m():
    return load_market()


def simple(tickers, budgets=None, roles=None, cash=0.0):
    budgets = budgets or [1.0 - cash]
    roles = roles or ["long"] * len(budgets)
    layers = [Layer(f"l{i}", r, b, "", [{"ticker": t, "why": ""} for t in ts])
              for i, (ts, b, r) in enumerate(zip(tickers, budgets, roles))]
    return Thesis("t", "2024-01-01", "test", "", "", layers, cash)


def test_no_lookahead_in_weights(m):
    """Weights at t must not change when every return after t is replaced by noise."""
    th = simple([["NVDA", "AMD", "TSM", "MU"]], cash=0.05)
    t = pd.Timestamp("2024-06-03")
    cfg = ConstructionConfig("hrp", 26, 4, 0.25)
    w1 = target_weights(th, m.returns, t, cfg)
    scrambled = m.returns.copy()
    rng = np.random.default_rng(0)
    after = scrambled.index > t
    scrambled.loc[after] = rng.normal(0, 0.2, size=scrambled.loc[after].shape)
    w2 = target_weights(th, scrambled, t, cfg)
    pd.testing.assert_series_equal(w1.sort_index(), w2.sort_index())


def test_point_in_time_universe(m):
    e24 = m.eligible_universe("2024-01-01")
    assert "GEV" not in e24 and "OKLO" not in e24            # spun off / de-SPAC'd later
    e26 = m.eligible_universe("2025-12-29")
    assert "SPCX" not in e26 and "YSS" not in e26 and "VNP.TO" in e26   # 2026 IPOs not yet tradable
    assert "NVDA" in e24 and "SPY" in e24
    e17 = m.eligible_universe("2017-01-02")
    assert "CRWD" not in e17 and "CEG" not in e17             # IPO 2019 / spin-off 2022
    assert "OKLO" in m.eligible_universe("2026-07-06")


def test_validation_repairs_and_logs():
    raw = {"title": "x", "layers": [
        {"name": "a", "role": "long", "budget": 0.6, "holdings": [{"ticker": "NVDA"}, {"ticker": "FAKE"}, {"ticker": "nvda"}]},
        {"name": "b", "role": "short", "budget": 0.9, "holdings": [{"ticker": "INTC"}]},
        {"name": "c", "role": "weird", "budget": 0.2, "holdings": [{"ticker": "AMD"}]}], "cash": 0.3}
    th = validate(raw, "t", "2024-01-01", ["NVDA", "INTC", "AMD", "BIL"])
    assert th.report["invalid_tickers"] == ["FAKE"]
    assert th.report["duplicate_tickers"] == ["NVDA"]
    assert th.cash == pytest.approx(0.10)                     # capped
    longs = sum(l.budget for l in th.layers if l.role != "short")
    assert longs + th.cash == pytest.approx(1.0)
    assert sum(l.budget for l in th.layers if l.role == "short") == pytest.approx(0.5)


def test_buy_and_hold_accounting(m):
    th = simple([["SPY"]], budgets=[1.0])
    cfg = ConstructionConfig("equal", 26, 1000, 1.0, cost_bps=0, borrow_bps=0)
    b = run(th, m.returns, "2024-01-01", "2024-12-30", cfg)
    expect = (1 + m.returns.loc["2024-01-08":"2024-12-30", "SPY"]).prod() - 1
    assert b.nav.iloc[-1] - 1 == pytest.approx(expect, rel=1e-9)


def test_costs_reduce_returns(m):
    th = simple([["NVDA", "AMD"], ["INTC"]], budgets=[0.95, 0.3], roles=["long", "short"], cash=0.05)
    free = run(th, m.returns, "2024-01-01", None, ConstructionConfig(cost_bps=0, borrow_bps=0))
    paid = run(th, m.returns, "2024-01-01", None, ConstructionConfig(cost_bps=25, borrow_bps=100))
    assert paid.nav.iloc[-1] < free.nav.iloc[-1]
    assert (paid.costs > 0).any()


def test_weights_respect_cap_and_budget(m):
    th = simple([["NVDA", "AMD", "TSM", "MU", "AVGO", "ASML"]], cash=0.05)
    w = target_weights(th, m.returns, pd.Timestamp("2025-03-03"), ConstructionConfig("inverse_vol", 26, 4, 0.15))
    assert w.drop("BIL").max() <= 0.15 + 1e-9
    assert w.sum() == pytest.approx(1.0)


def test_short_sale_proceeds_are_included_in_cash(m):
    th = simple([["NVDA"], ["INTC"]], budgets=[0.95, 0.20], roles=["long", "short"], cash=0.05)
    cfg = ConstructionConfig(max_weight=1.0)
    w = target_weights(th, m.returns, pd.Timestamp("2025-03-03"), cfg)
    assert w["INTC"] == pytest.approx(-0.20)
    assert w["BIL"] == pytest.approx(0.25)
    assert w.sum() == pytest.approx(1.0)


def test_metrics():
    r = pd.Series([0.1, -0.5, 0.2])
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series([-0.10, 0.02])) == pytest.approx(-0.10)
    s = summary(pd.Series([0.01, 0.02, -0.01, 0.015] * 13), pd.Series(0.0, index=range(52)))
    assert s["weeks"] == 52 and s["sharpe"] > 0


def test_recorded_provider_rejects_changed_prompt(m):
    spec = json.loads((ROOT / "data" / "takes.json").read_text())
    tk = dict(spec["takes"][0], text=spec["takes"][0]["text"] + " (edited)")
    d = spec["as_of_dates"][0]
    with pytest.raises(RuntimeError):
        agent.ai_thesis(tk, d, m.universe, m.eligible_universe(d), "recorded", "x")


def test_fx_conversion_to_usd():
    """A euro-listed stock's USD price = euro price x EURUSD on the same week."""
    raw = pd.read_csv(ROOT / "data" / "prices_weekly.csv", parse_dates=["date"])
    m = load_market()
    wk = pd.Timestamp("2026-03-02")
    def last_in_week(t):
        x = raw[(raw.ticker == t) & (raw.date >= wk) & (raw.date < wk + pd.Timedelta(days=7))]
        return float(x.sort_values("date").adj_close.iloc[-1])
    assert m.prices.at[wk, "AIR.PA"] == pytest.approx(last_in_week("AIR.PA") * last_in_week("EURUSD=X"), rel=1e-9)
    assert m.prices.at[wk, "7936.T"] == pytest.approx(last_in_week("7936.T") / last_in_week("JPY=X"), rel=1e-9)


def test_tier1_cap_moves_budget_deeper():
    raw = {"layers": [{"tier": 1, "role": "long", "budget": 0.6, "holdings": [{"ticker": "RKLB"}]},
                      {"tier": 3, "role": "long", "budget": 0.35, "holdings": [{"ticker": "MTRN"}]}], "cash": 0.05,
           "spotlight": ["RKLB", "NOPE"]}
    th = validate(raw, "t", "2025-12-29", ["RKLB", "MTRN"])
    budgets = {l.tier: l.budget for l in th.layers}
    assert budgets[1] == pytest.approx(0.25) and budgets[3] == pytest.approx(0.70)
    assert th.spotlight == ["RKLB"] and th.report["spotlight_invalid"] == ["NOPE"]


def test_hold_and_trailing_stop(m):
    from picker import evaluate as ev
    w = {"SPY": 1.0}
    hold = ev.hold_weights(w, m.returns, "2025-12-29")
    expect = (1 + m.returns.loc["2026-01-05":, "SPY"].fillna(0)).prod() - 1
    assert (1 + hold).prod() - 1 == pytest.approx(expect, rel=1e-9)
    # a stop so wide it never triggers equals buy and hold
    st, exits = ev.trailing_stop(w, m.returns, m.returns["BIL"], "2025-12-29", stop=0.99)
    assert exits == [] and (1 + st).prod() == pytest.approx((1 + hold).prod(), rel=1e-9)


def test_keyword_baseline_is_deterministic(m):
    tk = json.loads((ROOT / "data" / "takes.json").read_text())["takes"][1]
    e = m.eligible_universe("2024-01-01")
    a = rules.keyword_thesis(tk, "2024-01-01", m.universe, e).tickers()
    b = rules.keyword_thesis(tk, "2024-01-01", m.universe, e).tickers()
    assert a == b and len(a) == 8


def test_paper_trader_reaches_target():
    px = {"AAA": 50.0, "BBB": 20.0}
    br = trader.PaperBroker(last_prices=px, starting_cash=10_000, cost_bps=0)
    tgt = pd.Series({"AAA": 0.6, "BBB": 0.4})
    trader.rebalance(tgt, br, dry_run=False)
    pos = br.positions()
    assert pos["AAA"] * 50 == pytest.approx(6000, abs=50) and pos["BBB"] * 20 == pytest.approx(4000, abs=20)
    assert trader.rebalance(tgt, br, dry_run=True)["orders"] == []


def test_vol_forecast_purge_and_no_lookahead():
    """Training rows for a fold must have targets fully observed before the fold starts, and
    features at week t must not change when returns after t are altered."""
    from picker import volforecast as vf
    idx = pd.date_range("2018-01-01", periods=420, freq="W-MON")
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0, 0.03, (len(idx), 3)), index=idx, columns=["AAA", "BBB", "SPY"])
    uni = pd.DataFrame({"sector": ["x", "y", "z"], "currency": "USD", "asset_class": "equity"}, index=R.columns)
    p = vf.build_panel(R, uni)
    tr, te = vf._split(p, 2022)
    assert tr.week.max() <= pd.Timestamp("2022-01-01") - pd.Timedelta(weeks=vf.H)
    assert te.week.min() >= pd.Timestamp("2022-01-01")
    assert te.target_end.max() < pd.Timestamp("2023-01-01")
    assert p.loc[p.week > idx[-1-vf.H], "y"].isna().all()
    _, final = vf._split(p, 2025, available_by=pd.Timestamp("2025-11-03"))
    assert final.target_end.max() <= pd.Timestamp("2025-11-03")
    R2 = R.copy()
    R2.loc[R2.index > idx[300]] *= 5                      # change the future only
    p2 = vf.build_panel(R2, uni)
    f = lambda q: q[q.week == idx[300]].set_index("ticker")[["lv4", "lv13", "lv52", "dd52"]]
    pd.testing.assert_frame_equal(f(p), f(p2))
