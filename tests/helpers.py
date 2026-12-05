"""Shared test fixtures: tiny hand-made price series where every number can be checked by hand."""
import copy

import numpy as np
import pandas as pd

from supertrader.costs import buy_fees, sell_fees
from supertrader.data import make_bars
from supertrader.rails import make_rails

COSTS = {
    "fees": {"commission_per_trade": 0.0, "sec_fee_rate": 0.0000206, "taf_per_share": 0.000195,
             "taf_max_per_trade": 9.79, "cat_per_share": 0.000003},
    "slippage": {"base_pct": 0.10, "liquid_dollar_volume": 1e9, "max_liquidity_mult": 5.0, "edge_hour_mult": 1.5},
    # Whole shares by default here so the hand-checked share counts stay simple; fractional tests turn it on.
    "account": {"cash_settlement": True, "tax_rate": 0.25, "flat_by_enabled": False, "fractional_shares": False},
}
SLIP = 0.001          # base slippage: what a liquid stock pays outside the first/last hour
P = {"stop_pct": 2.0, "take_profit_pct": 4.0, "size_frac": 1.0}
HOURS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


def stop_risk(price, stop_pct=2.0, max_loss=10.0):
    """(loss per share at the stop, fee reserve), worked out the way the engine sizes a trade: the stop is
    assumed to sell in the worst (first/last) hour, and the trade's biggest possible fees are kept out of the max loss."""
    fill = price * (1 + SLIP)
    stop = fill * (1 - stop_pct / 100)
    risk = fill - stop * (1 - SLIP * COSTS["slippage"]["edge_hour_mult"])
    most = max_loss / risk
    return risk, buy_fees(most, COSTS["fees"]) + sell_fees(most, most * stop, COSTS["fees"])


def costs(**account):
    c = copy.deepcopy(COSTS)
    c["account"].update(account)
    return c


def rails(**over):
    """The user's real limits by default: $1,000 budget, $10 max loss, $30 a day, 3 trades a day."""
    cfg = {"budget": 1000, "max_loss_per_trade_usd": 10, "max_daily_loss_usd": 30, "max_trades_per_day": 3}
    return make_rails({**cfg, **over})


def bars(rows, enter=(), exit=(), edge=False):
    """rows: [(time, open, high, low, close)]. enter/exit: bar indexes where the scripted strategy signals.
    edge=False switches off the first/last-hour slippage so prices are easy to check by hand."""
    t, o, h, l, c = zip(*rows)
    n = len(rows)
    b = make_bars(t, o, h, l, c, np.full(n, 1e6), np.full(n, 1e10), intraday=len(t[0]) > 10)
    if not edge:
        b["edge"] = np.zeros(n, dtype=bool)
    b["enter_at"] = np.isin(np.arange(n), enter)
    b["exit_at"] = np.isin(np.arange(n), exit)
    return b


def flat(times, price=100.0):
    """Bars that never move: open = high = low = close = price."""
    return [(t, price, price, price, price) for t in times]


def day(date, hours=HOURS):
    return [f"{date} {h}" for h in hours]


def walk(n_days, seed):
    """A random-walk stock with 7 hourly bars a day, for lookahead tests."""
    rng = np.random.default_rng(seed)
    times = [f"{d} {h}" for d in pd.bdate_range("2024-01-02", periods=n_days).strftime("%Y-%m-%d") for h in HOURS]
    n = len(times)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    return make_bars(times, open_, high, low, close, np.full(n, 1e6), np.full(n, 1e10), True)


def scramble_after(b, cut, seed):
    """Copy of the bars with every price from bar `cut` on replaced by a different random walk."""
    other = walk(len(b["close"]) // 7, seed)
    s = dict(b)
    for k in ("open", "high", "low", "close"):
        s[k] = np.concatenate([b[k][:cut], other[k][cut:]])
    return s
