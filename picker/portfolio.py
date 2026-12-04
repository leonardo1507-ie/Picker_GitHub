"""Portfolio construction: thesis (layers + budgets) -> signed target weights.

The LLM decides *what* to hold and how much capital each layer gets. Position
sizes inside a layer come from risk, estimated only from returns up to the
rebalance date:

* ``equal``        1/n
* ``inverse_vol``  weight ~ 1 / trailing volatility
* ``hrp``          Hierarchical Risk Parity (Lopez de Prado, 2016): cluster the
                   layer's assets on correlation distance (single-linkage
                   hierarchical clustering, the unsupervised method from the
                   course) and split risk top-down between clusters.

These choices are hyperparameters of the construction engine. They are tuned
by walk-forward validation on 2017-2022 (evaluate.tune_construction) and then
frozen, so the test periods never influence them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from .agent import Thesis


@dataclass(frozen=True)
class ConstructionConfig:
    scheme: str = "inverse_vol"        # equal | inverse_vol | hrp
    lookback: int = 26                 # weeks of history for risk estimates
    rebalance_every: int = 4           # weeks between rebalances
    max_weight: float = 0.15           # cap on any single absolute position
    cost_bps: float = 10.0             # one-way trading cost, bps of traded value (US listings)
    cost_bps_foreign: float = 25.0     # non-US listings: wider spreads plus the FX conversion
    borrow_bps: float = 100.0          # annual cost of shorting, bps of short notional
    vol_source: str = "trailing"       # trailing | forecast (the ML volatility forecast, see volforecast.py)

    def label(self) -> str:
        return f"{self.scheme}/lb{self.lookback}/rb{self.rebalance_every}/cap{self.max_weight:.2f}"


_VOL_FORECAST: pd.DataFrame | None = None     # week x ticker, weekly volatility forecast known at the close of that week


def set_vol_forecast(table: pd.DataFrame | None) -> None:
    """Register walk-forward volatility forecasts (volforecast.forecast_panel) for vol_source='forecast'."""
    global _VOL_FORECAST
    _VOL_FORECAST = table


def _forecast_row(t: pd.Timestamp) -> pd.Series | None:
    if _VOL_FORECAST is None or t not in _VOL_FORECAST.index:
        return None
    return _VOL_FORECAST.loc[t]


def _vol(hist: pd.DataFrame) -> pd.Series:
    v = hist.std()
    fallback = v.median() if v.notna().any() else 0.03
    return v.fillna(fallback).replace(0, fallback)


def _hrp(hist: pd.DataFrame) -> pd.Series:
    cols = list(hist.columns)
    if len(cols) < 3:
        iv = 1 / _vol(hist) ** 2
        return iv / iv.sum()
    h = hist.fillna(0.0)
    cov = h.cov().to_numpy(copy=True)
    corr = h.corr().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))
    w = pd.Series(1.0, index=order)
    clusters = [list(order)]
    while clusters:
        clusters = [c[i:j] for c in clusters for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for k in range(0, len(clusters), 2):
            a, b = clusters[k], clusters[k + 1]
            va, vb = (_cluster_var(cov, a), _cluster_var(cov, b))
            alpha = 1 - va / (va + vb) if (va + vb) > 0 else 0.5
            w[a] *= alpha
            w[b] *= 1 - alpha
    w.index = [cols[i] for i in w.index]
    return (w / w.sum()).reindex(cols)


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    c = cov[np.ix_(idx, idx)]
    iv = 1 / np.clip(np.diag(c), 1e-12, None)
    iv /= iv.sum()
    return float(iv @ c @ iv)


def _cap(w: pd.Series, cap: float) -> pd.Series:
    """Cap weights (as fractions of the layer) and redistribute the excess pro rata."""
    w = w.copy()
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap)
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    return w


def layer_weights(tickers: list[str], hist: pd.DataFrame, scheme: str, fc: pd.Series | None = None) -> pd.Series:
    h = hist[tickers]
    if scheme == "equal" or len(tickers) == 1:
        return pd.Series(1 / len(tickers), index=tickers)
    if scheme == "inverse_vol":
        v = _vol(h)
        if fc is not None:                   # forecast where available, trailing estimate otherwise
            f = fc.reindex(tickers)
            v = f.where(f.notna() & (f > 0), v)
        iv = 1 / v
        return iv / iv.sum()
    if scheme == "hrp":
        return _hrp(h)
    raise ValueError(scheme)


def target_weights(th: Thesis, returns: pd.DataFrame, t: pd.Timestamp, cfg: ConstructionConfig,
                   cash_ticker: str = "BIL") -> pd.Series:
    """Signed weights at the close of week t, using returns up to and including t."""
    hist = returns.loc[:t].tail(cfg.lookback)
    fc = _forecast_row(t) if cfg.vol_source == "forecast" else None
    out: dict[str, float] = {}
    leftover = th.cash
    for layer in th.layers:
        # tradable on t: a price this week and at least 4 weeks of history to size it
        tick = [h["ticker"] for h in layer.holdings
                if pd.notna(returns.at[t, h["ticker"]]) and hist[h["ticker"]].notna().sum() >= 4]
        if not tick:
            leftover += layer.budget if layer.role != "short" else 0.0
            continue
        w = layer_weights(tick, hist, cfg.scheme, fc)
        # cap is on the absolute portfolio weight, so convert it to a share of the layer
        frac_cap = min(1.0, cfg.max_weight / layer.budget) if layer.budget > 0 else 1.0
        if frac_cap * len(tick) < 1:        # too few names to fill the layer under the cap
            used = frac_cap * len(tick)
            w = pd.Series(frac_cap, index=tick)
            if layer.role != "short":
                leftover += layer.budget * (1 - used)
        else:
            w = _cap(w, frac_cap)
        if layer.role == "short":
            leftover += layer.budget * float(w.sum())  # short-sale proceeds held in the cash sleeve
        sign = -1.0 if layer.role == "short" else 1.0
        for k, v in w.items():
            out[k] = out.get(k, 0.0) + sign * layer.budget * float(v)
    out[cash_ticker] = out.get(cash_ticker, 0.0) + leftover
    s = pd.Series(out)
    return s[s.abs() > 1e-10]
