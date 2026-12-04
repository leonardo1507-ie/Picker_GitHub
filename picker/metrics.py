"""Financial performance metrics on weekly returns, and block-bootstrap inference.

All annualisation uses 52 weeks. Sharpe and Sortino are computed on returns in
excess of T-bills (BIL), which is also where uninvested cash sits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W = 52


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r).cumprod()
    return float((nav / nav.cummax().clip(lower=1.0) - 1).min())


def summary(r: pd.Series, rf: pd.Series, bench: pd.Series | None = None, turnover: pd.Series | None = None,
            costs: pd.Series | None = None) -> dict:
    r = r.dropna()
    rf = rf.reindex(r.index).fillna(0.0)
    ex = r - rf
    n = len(r)
    yrs = n / W
    total = float((1 + r).prod() - 1)
    out = {
        "weeks": n,
        "total_return": total,
        "cagr": float((1 + total) ** (1 / yrs) - 1) if yrs > 0 and total > -1 else np.nan,
        "vol": float(r.std() * np.sqrt(W)),
        "sharpe": float(ex.mean() / ex.std() * np.sqrt(W)) if ex.std() > 0 else np.nan,
        "sortino": float(ex.mean() / ex[ex < 0].std() * np.sqrt(W)) if (ex < 0).sum() > 1 else np.nan,
        "max_drawdown": max_drawdown(r),
        "hit_rate": float((r > 0).mean()),
    }
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else np.nan
    if bench is not None:
        b = bench.reindex(r.index).fillna(0.0)
        bex = b - rf
        var = bex.var()
        beta = float(ex.cov(bex) / var) if var > 0 else np.nan
        out["beta"] = beta
        out["alpha"] = float((ex.mean() - beta * bex.mean()) * W)
        act = r - b
        out["active_return"] = float(act.mean() * W)
        out["tracking_error"] = float(act.std() * np.sqrt(W))
        out["info_ratio"] = float(act.mean() / act.std() * np.sqrt(W)) if act.std() > 0 else np.nan
    if turnover is not None:
        out["turnover_annual"] = float(turnover.reindex(r.index).fillna(0).sum() / yrs) if yrs > 0 else np.nan
    if costs is not None:
        out["cost_drag_annual"] = float(costs.reindex(r.index).fillna(0).sum() / yrs) if yrs > 0 else np.nan
    return out


def stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: keeps short-run autocorrelation of weekly returns."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1 / mean_block
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
    return idx


def sharpe_diff_ci(a: pd.Series, b: pd.Series, rf: pd.Series, n_boot: int = 2000, mean_block: float = 4,
                   seed: int = 7) -> dict:
    """CI and one-sided p-value for Sharpe(a) - Sharpe(b) on the same weeks (paired)."""
    df = pd.concat([a, b, rf.reindex(a.index)], axis=1).dropna()
    ex = df.iloc[:, :2].sub(df.iloc[:, 2], axis=0).values

    def sh(x):
        s = x.std(axis=0, ddof=1)
        return np.where(s > 0, x.mean(axis=0) / s * np.sqrt(W), np.nan)

    point = sh(ex)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = stationary_bootstrap_idx(len(ex), mean_block, rng)
        s = sh(ex[i])
        diffs.append(s[0] - s[1])
    diffs = np.array(diffs)
    return {"diff": float(point[0] - point[1]), "ci_low": float(np.nanpercentile(diffs, 2.5)),
            "ci_high": float(np.nanpercentile(diffs, 97.5)), "p_le_0": float(np.nanmean(diffs <= 0)),
            "weeks": len(ex)}
