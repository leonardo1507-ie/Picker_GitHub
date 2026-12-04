"""Supervised volatility forecasting for position sizing.

The construction engine sizes each position by 1 / expected volatility. This
module asks whether a learned forecast of next-quarter volatility sizes
positions better than the simple trailing estimate. Three forecasters are
compared on a pooled panel of every ticker-week:

    trailing   log trailing 13-week volatility, carried forward (the naive benchmark)
    har        Heterogeneous Autoregressive model (Corsi, 2009): OLS of future
               log volatility on 4-, 13- and 52-week log volatility and market volatility
    gbm        gradient-boosted trees (scikit-learn HistGradientBoostingRegressor)
               on HAR-style features plus drawdown, skew, market state, sector and
               listing currency; hyperparameters tuned by time-series cross-validation

Target: log realised volatility over the NEXT 13 weeks, y_t = log sd(r_{t+1..t+13}).
Features use returns up to and including week t only.

Leakage control: a model fitted at date T trains only on rows with
t <= T - 13 weeks, so every training target was fully observed by T (a purge
equal to the target horizon). Validation and test folds are calendar years
after the fit date; the 2026 study period is never used for tuning or selection.

    tuning     GBM hyperparameters: expanding-window folds 2019, 2020, 2021, 2022
    selection  the three forecasters compared out of sample on 2023, 2024, 2025
    use        the winner sizes positions in the 2026 study, refitted every 13 weeks

The trailing forecast also gets a fair scale: all three predict log volatility, and the
trailing one is unbiased only if volatility is a random walk, so selection by QLIKE
(which penalises under-prediction more) is the decisive criterion.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

H = 13                      # forecast horizon and purge, weeks
HAR_COLS = ["lv4", "lv13", "lv52", "mkt_lv13"]
GBM_COLS = ["lv1", "lv4", "lv13", "lv26", "lv52", "dd52", "skew26", "mom13", "mkt_lv4", "mkt_lv13", "sector", "foreign", "etf"]
GBM_GRID = {"learning_rate": [0.05, 0.1], "max_depth": [3, 6], "max_iter": [200, 400]}
EPS = 1e-4


def build_panel(R: pd.DataFrame, universe: pd.DataFrame, market: str = "SPY") -> pd.DataFrame:
    """Long panel (week, ticker) of features known at week t and the next-13-week target."""
    lv = lambda w: np.log(R.rolling(w, min_periods=max(3, int(w * 0.75))).std() + EPS)
    feats = {"lv1": np.log(R.abs() + EPS), "lv4": lv(4), "lv13": lv(13), "lv26": lv(26), "lv52": lv(52)}
    nav = (1 + R.fillna(0)).cumprod()
    feats["dd52"] = nav / nav.rolling(52, min_periods=13).max() - 1
    feats["skew26"] = R.rolling(26, min_periods=13).skew()
    feats["mom13"] = nav / nav.shift(13) - 1
    # target: realised volatility over weeks t+1..t+13 (needs at least 10 observed weeks)
    fwd = R[::-1].rolling(H, min_periods=10).std()[::-1].shift(-1)
    target_end = pd.Series(R.index, index=R.index).shift(-H)
    y = np.log(fwd + EPS).where(target_end.notna(), axis=0)
    long = {k: v.stack(future_stack=True) for k, v in feats.items()}
    df = pd.DataFrame(long)
    df["y"] = y.stack(future_stack=True)
    df.index.names = ["week", "ticker"]
    df = df.reset_index()
    df["target_end"] = df["week"].map(target_end)
    m = R[market]
    mk = pd.DataFrame({"mkt_lv4": np.log(m.rolling(4).std() + EPS), "mkt_lv13": np.log(m.rolling(13).std() + EPS)})
    df = df.join(mk, on="week")
    u = universe
    df["sector"] = df["ticker"].map(u["sector"]).astype("category").cat.codes
    df["foreign"] = (df["ticker"].map(u["currency"]).fillna("USD") != "USD").astype(int)
    df["etf"] = df["ticker"].map(u["asset_class"]).isin(["etf", "inverse_etf", "cash"]).astype(int)
    df = df.dropna(subset=["lv13", "lv52"])
    df = df[~df.ticker.isin(u.index[u.asset_class == "cash"])]          # T-bill ETFs: near-zero vol, not sized
    return df


def _fit(kind: str, tr: pd.DataFrame, params: dict | None = None):
    tr = tr.dropna(subset=["y"])
    if kind == "har":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), LinearRegression()).fit(
            tr[HAR_COLS], tr["y"]
        )
    if kind == "gbm":
        p = {"learning_rate": 0.1, "max_depth": 3, "max_iter": 200, **(params or {})}
        # sample to keep each fit fast; trees are fitted on a fixed random subset (seeded)
        tr = tr.sample(min(len(tr), 150_000), random_state=7)
        cat = [GBM_COLS.index("sector")]
        return HistGradientBoostingRegressor(categorical_features=cat, min_samples_leaf=200, l2_regularization=1.0,
                                             random_state=7, **p).fit(tr[GBM_COLS], tr["y"])
    return None


def _predict(kind: str, model, X: pd.DataFrame) -> np.ndarray:
    if kind == "trailing":
        return X["lv13"].to_numpy()
    if kind == "har":
        return model.predict(X[HAR_COLS])
    return model.predict(X[GBM_COLS])


def losses(y: np.ndarray, yhat: np.ndarray) -> dict:
    """MSE on log volatility, QLIKE on variance (robust to noisy volatility proxies; Patton, 2011),
    and out-of-sample R^2 is computed against the trailing forecast by the caller."""
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    ratio = np.exp(2 * (y - yhat))
    return {"mse_logvol": float(np.mean((y - yhat) ** 2)), "qlike": float(np.mean(ratio - np.log(ratio) - 1)), "n": int(ok.sum())}


def _split(panel: pd.DataFrame, year: int, available_by: pd.Timestamp | None = None):
    start = pd.Timestamp(f"{year}-01-01")
    stop = pd.Timestamp(f"{year + 1}-01-01")
    tr = panel[panel.target_end < start]
    te = panel[(panel.week >= start) & (panel.target_end < stop)]
    if available_by is not None:
        te = te[te.target_end <= available_by]
    te = te.dropna(subset=["y"])
    return tr, te


def tune_gbm(panel: pd.DataFrame, folds=(2019, 2020, 2021, 2022)) -> tuple[dict, pd.DataFrame]:
    rows = []
    for vals in itertools.product(*GBM_GRID.values()):
        p = dict(zip(GBM_GRID, vals))
        for yr in folds:
            tr, te = _split(panel, yr)
            mdl = _fit("gbm", tr, p)
            rows.append({**p, "fold": yr, **losses(te["y"].to_numpy(), _predict("gbm", mdl, te))})
    tab = pd.DataFrame(rows)
    score = tab.groupby(list(GBM_GRID))["qlike"].mean().sort_values()
    best = dict(zip(GBM_GRID, score.index[0]))
    best = {k: (int(v) if k != "learning_rate" else float(v)) for k, v in best.items()}
    return best, tab


def select_forecaster(panel: pd.DataFrame, gbm_params: dict, folds=(2023, 2024, 2025), available_by: pd.Timestamp | None = None) -> tuple[str, pd.DataFrame]:
    rows = []
    for yr in folds:
        tr, te = _split(panel, yr, available_by)
        for kind in ("trailing", "har", "gbm"):
            mdl = _fit(kind, tr, gbm_params)
            rows.append({"model": kind, "fold": yr, **losses(te["y"].to_numpy(), _predict(kind, mdl, te))})
    tab = pd.DataFrame(rows)
    base = tab[tab.model == "trailing"].set_index("fold")["mse_logvol"]
    tab["oos_r2_vs_trailing"] = 1 - tab["mse_logvol"] / tab["fold"].map(base)
    winner = tab.groupby("model")["qlike"].mean().idxmin()
    return winner, tab


def forecast_panel(panel: pd.DataFrame, kind: str, gbm_params: dict, start: str, refit_weeks: int = 13) -> pd.DataFrame:
    """Walk-forward forecasts of WEEKLY volatility (week x ticker) from ``start`` on.
    The model is refitted every ``refit_weeks`` on rows whose targets were fully observed."""
    weeks = sorted(panel.week.unique())
    weeks = [w for w in weeks if w >= pd.Timestamp(start)]
    out = []
    for i in range(0, len(weeks), refit_weeks):
        t0 = weeks[i]
        block = panel[panel.week.isin(weeks[i:i + refit_weeks])]
        mdl = _fit(kind, panel[panel.target_end <= t0], gbm_params)
        out.append(pd.DataFrame({"week": block.week, "ticker": block.ticker,
                                 "vol": np.exp(_predict(kind, mdl, block))}))
    f = pd.concat(out)
    return f.pivot(index="week", columns="ticker", values="vol")
