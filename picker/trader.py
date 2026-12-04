"""Trading agent: turn target weights into orders against a broker.

A take-to-portfolio app executes through a connected brokerage. This module keeps the
same shape with a safe default: a ``PaperBroker`` that simulates fills at the
last close. A real broker adapter only needs to implement ``positions()``,
``prices()``, ``cash()`` and ``submit()``. No real-money adapter ships with this
repository on purpose: placing live orders needs the investor's own account,
compliance checks and a human sign-off, which are out of scope for a capstone.

Guards that every adapter goes through:
* orders below ``min_trade_usd`` are skipped (avoids paying costs for noise);
* only whole shares; shorts only if ``allow_short``;
* a dry run returns the order list without submitting anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Order:
    ticker: str
    side: str          # buy | sell
    qty: int
    est_price: float

    @property
    def notional(self) -> float:
        return self.qty * self.est_price


class Broker:
    def positions(self) -> dict[str, int]: ...
    def prices(self, tickers: list[str]) -> dict[str, float]: ...
    def cash(self) -> float: ...
    def submit(self, orders: list[Order]) -> list[dict]: ...


@dataclass
class PaperBroker(Broker):
    last_prices: dict[str, float]
    starting_cash: float = 10_000.0
    cost_bps: float = 10.0
    _pos: dict[str, int] = field(default_factory=dict)
    _cash: float | None = None
    log: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self._cash = self.starting_cash

    def positions(self):
        return dict(self._pos)

    def prices(self, tickers):
        return {t: self.last_prices[t] for t in tickers}

    def cash(self):
        return self._cash

    def submit(self, orders):
        fills = []
        for o in orders:
            sgn = 1 if o.side == "buy" else -1
            fee = o.notional * self.cost_bps / 1e4
            self._pos[o.ticker] = self._pos.get(o.ticker, 0) + sgn * o.qty
            self._cash -= sgn * o.notional + fee
            fills.append({"ticker": o.ticker, "side": o.side, "qty": o.qty, "price": o.est_price, "fee": round(fee, 2)})
        self.log.extend(fills)
        return fills


def nav(broker: Broker) -> float:
    pos = broker.positions()
    px = broker.prices(list(pos)) if pos else {}
    return broker.cash() + sum(q * px[t] for t, q in pos.items())


def plan_orders(target: pd.Series, broker: Broker, min_trade_usd: float = 25.0, allow_short: bool = True,
                cash_ticker: str = "BIL") -> list[Order]:
    """Orders that move the account from its current positions to ``target`` weights."""
    target = target.drop(cash_ticker, errors="ignore")
    if not allow_short:
        target = target.clip(lower=0)
    pos = broker.positions()
    tick = sorted(set(target.index) | set(pos))
    px = broker.prices(tick)
    v = nav(broker)
    orders = []
    for t in tick:
        want = math.trunc(target.get(t, 0.0) * v / px[t])
        delta = want - pos.get(t, 0)
        if delta == 0 or abs(delta) * px[t] < min_trade_usd:
            continue
        orders.append(Order(t, "buy" if delta > 0 else "sell", abs(delta), px[t]))
    # sells first, so a cash account never goes negative mid-rebalance
    return sorted(orders, key=lambda o: o.side != "sell")


def rebalance(target: pd.Series, broker: Broker, dry_run: bool = True, **kw) -> dict:
    orders = plan_orders(target, broker, **kw)
    if dry_run:
        return {"dry_run": True, "orders": [o.__dict__ for o in orders]}
    return {"dry_run": False, "fills": broker.submit(orders), "nav_after": nav(broker)}
