"""Walk-forward weekly backtest with drift, periodic rebalancing, costs and borrow fees.

Timing convention (the look-ahead rule): target weights are computed at the
close of week t from returns up to t, trades happen at that close, and the
portfolio earns the return of week t+1. Between rebalances weights drift with
prices. The thesis itself (which names, which layers) is fixed at the take's
decision date, exactly as a published take would be.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .agent import Thesis
from .portfolio import ConstructionConfig, target_weights


@dataclass
class BacktestResult:
    returns: pd.Series                       # weekly net return
    gross: pd.Series                         # weekly return before costs and borrow
    turnover: pd.Series                      # traded value / NAV (0 between rebalances)
    costs: pd.Series                         # trading cost + borrow, as return drag
    weights: dict = field(default_factory=dict)   # rebalance date -> target weights
    missing: int = 0                         # held position-weeks with no return (treated as 0%)

    @property
    def nav(self) -> pd.Series:
        return (1 + self.returns).cumprod()


def run(th: Thesis, returns: pd.DataFrame, start, end=None, cfg: ConstructionConfig = ConstructionConfig(),
        cash_ticker: str = "BIL", foreign: frozenset = frozenset()) -> BacktestResult:
    idx = returns.loc[start:end].index
    if len(idx) < 2:
        raise ValueError("backtest window shorter than two weeks")
    tick = sorted(set(th.tickers()) | {cash_ticker})
    col = {t: i for i, t in enumerate(tick)}
    rsub = returns[tick]                    # only the columns this thesis can touch (speed)
    R = rsub.loc[idx].to_numpy()
    cash_i = col[cash_ticker]
    cost_vec = np.array([cfg.cost_bps_foreign if t in foreign else cfg.cost_bps for t in tick]) / 1e4
    n = len(idx) - 1
    out_r, out_g, out_t, out_c = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    w = np.zeros(len(tick))
    wlog, missing = {}, 0
    for k in range(n):
        tv, tc = 0.0, 0.0
        if k % cfg.rebalance_every == 0:
            tgt = target_weights(th, rsub, idx[k], cfg, cash_ticker)
            new = np.zeros(len(tick))
            for t, v in tgt.items():
                new[col[t]] = v
            d = np.abs(new - w)
            d[cash_i] = 0.0
            tv = float(d.sum())
            tc = float(d @ cost_vec)
            w = new
            wlog[idx[k]] = {t: round(float(v), 5) for t, v in tgt.items()}
        r = R[k + 1]
        nan = np.isnan(r)
        missing += int((nan & (w != 0)).sum())
        r = np.where(nan, 0.0, r)
        rp = float(w @ r)
        short = float(-w[w < 0].sum())
        c = tc + short * cfg.borrow_bps / 1e4 / 52
        out_r[k], out_g[k], out_t[k], out_c[k] = rp - c, rp, tv, c
        w = w * (1 + r)
        w[cash_i] -= c
        w /= 1 + out_r[k]  # weights drift against net NAV after costs
    s = idx[1:]
    return BacktestResult(pd.Series(out_r, s), pd.Series(out_g, s), pd.Series(out_t, s), pd.Series(out_c, s), wlog, missing)


def buy_and_hold(ticker: str, returns: pd.DataFrame, start, end=None) -> pd.Series:
    return returns.loc[start:end, ticker].iloc[1:].fillna(0.0)
