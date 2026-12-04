"""Non-AI benchmark: a keyword screener.

This is what a thematic stock screener does: match the words of the take
against company descriptions (TF-IDF cosine similarity) and buy the top-N
matches, equally budgeted. It reads the same take and the same point-in-time
universe as the AI agent, but it cannot infer direction (who loses), second-order
effects (who supplies the winners) or hedges. If the AI agent cannot beat this,
the LLM adds nothing.
"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .agent import Layer, Thesis


def keyword_thesis(take: dict, as_of: str, universe: pd.DataFrame, eligible: list[str], top_n: int = 8,
                   cash: float = 0.05) -> Thesis:
    pool = [t for t in eligible if universe.loc[t, "asset_class"] == "stock"]
    docs = [f"{universe.loc[t, 'name']} {universe.loc[t, 'sector']} {universe.loc[t, 'description']}" for t in pool]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(docs + [take["text"]])
    sim = cosine_similarity(X[-1], X[:-1]).ravel()
    ranked = sorted(zip(pool, sim), key=lambda x: -x[1])[:top_n]
    hold = [{"ticker": t, "why": f"keyword similarity {s:.2f}"} for t, s in ranked if s > 0]
    layer = Layer("Keyword matches", "long", 1 - cash, "Top TF-IDF matches between the take and company descriptions", hold)
    return Thesis(take["id"], as_of, "keyword", f"Keyword screen: {take['id']}", "", [layer], cash,
                  report={"similarities": {t: round(float(s), 3) for t, s in ranked}})


def etf_thesis(take: dict, as_of: str, cash: float = 0.0) -> Thesis:
    """Naive alternative an investor already has: buy the nearest thematic ETF."""
    t = take["proxy_etf"]
    return Thesis(take["id"], as_of, "proxy_etf", f"Buy {t}", "", [Layer(t, "long", 1.0, "", [{"ticker": t, "why": ""}])], cash)


def spy_thesis(take_id: str, as_of: str) -> Thesis:
    return Thesis(take_id, as_of, "spy", "Buy SPY", "", [Layer("SPY", "long", 1.0, "", [{"ticker": "SPY", "why": ""}])], 0.0)
