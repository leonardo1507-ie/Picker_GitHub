"""The AI layer: turn a plain-language take into a structured, validated thesis.

Pipeline:  take text + decision date + point-in-time universe
           -> prompt (prompts/take_to_portfolio_v1.txt)
           -> LLM (temperature 0, JSON only)
           -> parse -> validate against the universe and the budget rules
           -> repair (drop invalid tickers, renormalise budgets) and log every repair

Providers
---------
``anthropic``  calls the Anthropic Messages API (needs ANTHROPIC_API_KEY)
``openai``     calls the OpenAI Chat Completions API (needs OPENAI_API_KEY)
``cache``      replays responses saved under cache/llm/ by an earlier run; no network
``recorded``   replays the demo responses in cache/recorded_demo.json (see its _provenance)

Every live response is written to cache/llm/<sha256(model|prompt)>.json, so a
grader can rerun the whole study offline (``--provider cache``) and get the same
numbers. The prompt hash is stored with every result.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "take_to_supply_chain_v2.txt"
CACHE_DIR = ROOT / "cache" / "llm"
RECORDED_PATH = ROOT / "cache" / "recorded_demo.json"

ROLES = ("long", "short", "hedge")


def prompt_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def prompt_hash() -> str:
    return hashlib.sha256(prompt_template().encode()).hexdigest()[:12]


def universe_block(universe: pd.DataFrame, tickers: list[str]) -> str:
    rows = []
    for t in tickers:
        r = universe.loc[t]
        name = r.get("name") if isinstance(r.get("name"), str) else ""
        cur = r.get("currency") if isinstance(r.get("currency"), str) else "USD"
        rows.append(f"{t} | {name} | {r['asset_class']} | {r['sector']} | {cur}")
    return "\n".join(rows)


def build_prompt(take: dict, as_of: str, universe: pd.DataFrame, eligible: list[str]) -> str:
    return prompt_template().format(as_of=as_of, author=take.get("author", "a user"), take=take["text"],
                                    universe=universe_block(universe, eligible))


# --------------------------------------------------------------------------- providers
def _call_anthropic(prompt: str, model: str, max_tokens: int = 2000, *,
                    api_key: str | None = None, temperature: float | None = 0) -> tuple[str, dict]:
    import requests  # only needed for live calls
    payload = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        payload["temperature"] = temperature
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=(10, 100), allow_redirects=False, headers={
        "x-api-key": api_key or os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
        "content-type": "application/json"}, json=payload)
    r.raise_for_status()
    j = r.json()
    if j.get("stop_reason") not in {"end_turn", "stop_sequence"}:
        raise ValueError("Claude did not finish the response.")
    text = "".join(b.get("text", "") for b in j["content"] if b.get("type") == "text")
    return text, j.get("usage", {})


def _call_openai(prompt: str, model: str, max_tokens: int = 2000) -> tuple[str, dict]:
    import requests
    r = requests.post("https://api.openai.com/v1/chat/completions", timeout=120, headers={
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={"model": model, "temperature": 0, "max_tokens": max_tokens,
              "response_format": {"type": "json_object"},
              "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"], j.get("usage", {})


def complete(prompt: str, provider: str, model: str, key: str | None = None) -> dict:
    """Return {"text", "usage", "model", "cached"}; live calls are cached by prompt hash."""
    h = hashlib.sha256(f"{model}|{prompt}".encode()).hexdigest()
    path = CACHE_DIR / f"{h}.json"
    if provider == "recorded":
        rec = json.loads(RECORDED_PATH.read_text(encoding="utf-8"))
        entry = rec["responses"][key]
        if entry["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
            raise RuntimeError(f"recorded response for {key} was made with a different prompt or universe")
        return {"text": entry["text"], "usage": {}, "model": rec["_provenance"]["model"], "cached": True}
    if path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
    if provider == "cache":
        raise FileNotFoundError(f"no cached response for {key} ({h[:10]}); run once with a live provider")
    call = {"anthropic": _call_anthropic, "openai": _call_openai}[provider]
    t0 = time.time()
    text, usage = call(prompt, model)
    out = {"text": text, "usage": usage, "model": model, "latency_s": round(time.time() - t0, 2),
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {**out, "cached": False}


# --------------------------------------------------------------------------- validation
@dataclass
class Layer:
    name: str
    role: str
    budget: float
    rationale: str
    holdings: list[dict]
    tier: int | None = None
    bottleneck: str = ""


@dataclass
class Thesis:
    take_id: str
    as_of: str
    method: str
    title: str
    thesis: str
    layers: list[Layer]
    cash: float
    key_risks: list[str] = field(default_factory=list)
    invalidation: str = ""
    report: dict = field(default_factory=dict)   # what validation had to fix
    spotlight: list[str] = field(default_factory=list)

    def tickers(self, role: str | None = None) -> list[str]:
        return [h["ticker"] for l in self.layers if role in (None, l.role) for h in l.holdings]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def parse_json(text: str) -> dict:
    """Take the outermost {...} block; models sometimes wrap JSON in prose or fences."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in response")
    return json.loads(m.group(0))


def validate(raw: dict, take_id: str, as_of: str, eligible: list[str], method: str = "ai",
             max_short: float = 0.5, max_cash: float = 0.10, max_tier1: float = 0.25) -> Thesis:
    """Enforce the universe and budget rules; record every repair in ``report``."""
    elig = set(eligible)
    rep = {"invalid_tickers": [], "duplicate_tickers": [], "dropped_layers": [], "budget_rescaled": False,
           "n_proposed": 0}
    seen, layers = set(), []
    for l in raw.get("layers", []):
        role = str(l.get("role", "long")).lower()
        if role not in ROLES:
            rep["dropped_layers"].append(l.get("name", "?"))
            continue
        hold = []
        for h in l.get("holdings", []):
            t = str(h.get("ticker", "")).upper().strip()
            if t not in elig and t.replace(".", "-") in elig:     # BRK.B -> BRK-B
                t = t.replace(".", "-")
            rep["n_proposed"] += 1
            if t not in elig:
                rep["invalid_tickers"].append(t)
                continue
            if t in seen:
                rep["duplicate_tickers"].append(t)
                continue
            seen.add(t)
            hold.append({"ticker": t, "why": str(h.get("why", ""))})
        if hold:
            tier = l.get("tier")
            layers.append(Layer(str(l.get("name", role)), role, max(0.0, float(l.get("budget", 0))),
                                str(l.get("rationale", "")), hold,
                                int(tier) if str(tier).isdigit() else None, str(l.get("bottleneck", ""))))
        else:
            rep["dropped_layers"].append(l.get("name", "?"))
    if not any(l.role == "long" for l in layers):
        raise ValueError(f"{take_id}@{as_of}: no valid long holdings after validation")
    cash = min(max(float(raw.get("cash", 0.0)), 0.0), max_cash)
    gross_long = sum(l.budget for l in layers if l.role != "short")
    if gross_long <= 0:
        for l in layers:
            if l.role != "short":
                l.budget = 1.0
        gross_long = sum(l.budget for l in layers if l.role != "short")
    if abs(gross_long + cash - 1) > 1e-6:
        rep["budget_rescaled"] = True
        s = (1 - cash) / gross_long
        for l in layers:
            if l.role != "short":
                l.budget *= s
    short = sum(l.budget for l in layers if l.role == "short")
    if short > max_short:
        rep["budget_rescaled"] = True
        for l in layers:
            if l.role == "short":
                l.budget *= max_short / short
    # Tier 1 (the spotlight layer) is capped at 25% of capital; any excess moves pro rata to deeper long tiers
    t1 = sum(l.budget for l in layers if l.role == "long" and l.tier == 1)
    deep = [l for l in layers if l.role == "long" and (l.tier or 0) > 1]
    if t1 > max_tier1 + 1e-9 and deep:
        rep["tier1_capped"] = round(t1, 3)
        excess, dsum = t1 - max_tier1, sum(l.budget for l in deep)
        for l in layers:
            if l.role == "long" and l.tier == 1:
                l.budget *= max_tier1 / t1
        for l in deep:
            l.budget += excess * l.budget / dsum
    spot_raw = [str(t).upper().strip() for t in raw.get("spotlight", [])]
    spot_raw = [t.replace(".", "-") if t not in elig and t.replace(".", "-") in elig else t for t in spot_raw]
    spotlight = [t for t in spot_raw if t in elig]
    rep["spotlight_invalid"] = [t for t in spot_raw if t not in elig]
    rep["n_valid"] = sum(len(l.holdings) for l in layers)
    rep["invalid_rate"] = round(len(rep["invalid_tickers"]) / max(rep["n_proposed"], 1), 3)
    return Thesis(take_id, as_of, method, str(raw.get("title", take_id)), str(raw.get("thesis", "")),
                  layers, cash, list(raw.get("key_risks", [])), str(raw.get("invalidation", "")), rep, spotlight)


def ai_thesis(take: dict, as_of: str, universe: pd.DataFrame, eligible: list[str], provider: str,
              model: str) -> tuple[Thesis, dict]:
    prompt = build_prompt(take, as_of, universe, eligible)
    key = f"{take['id']}|{as_of}"
    resp = complete(prompt, provider, model, key=key)
    th = validate(parse_json(resp["text"]), take["id"], as_of, eligible, method="ai")
    th.report.update({"model": resp["model"], "prompt_hash": prompt_hash(), "cached": resp.get("cached"),
                      "usage": resp.get("usage", {})})
    return th, {"prompt": prompt, **resp}
