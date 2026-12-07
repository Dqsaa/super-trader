"""Portfolio research: rank many stocks, hold the best few, rebalance on a schedule.

THE ENGINE (backtest) — one paper cash account, on daily bars:
  close of day t  : on a decision day the strategy looks at prices up to this close and names target weights.
                    Orders = only the DIFFERENCE between the targets and what we hold (tiny ones skipped).
  open of day t+1 : sells fill first (open x (1 - slippage), minus SEC/TAF/CAT fees). Their cash settles the next
                    trading day (T+1, cash account), so buys can only use cash that has already settled; a buy that
                    doesn't fit waits for the next open. This is why a full rebalance takes two days.
  every close     : the account is marked to market (for drawdown, % invested and daily returns).
  window end      : everything is sold at the last close, so each window ends in cash and is taxed on its own.
Costs come from costs.py (the same slippage and fees as Parts 1-2: daily bars fill at the open with the wider
opening slippage). Shares are fractional (Alpaca's rules). Taxes: backtest.after_tax on each window's result.

YOUR RISK RULES FOR A PORTFOLIO (approved 2026-12-06; config/sim.json "portfolio"):
  1. at most max_stock_pct (20%) of the account in one stock at each rebalance
  2. at least min_holdings (5): each pick gets 1/k of the money, k >= 5; empty slots stay in cash
  3. the 10% cash buffer from trader/config.json: targets use 90% of the account
  4. long only, no margin, no shorting, only settled cash buys anything
  5. skip orders under min_order_usd ($5), cap orders at max_order_usd ($4,000)
  6. no stop-loss and no daily loss limit inside portfolios (max drawdown is reported vs both benchmarks instead)
  7. no daily order / day-trade (PDT) limits on rebalance days

STRATEGIES (each with very few settings; textbook values first, see config/sim.json):
  momentum : the k stocks with the best return over the last `lookback_months`, skipping the latest
             `skip_months` (last month's winners tend to bounce back: that's the next strategy). Monthly.
  reversal : the k stocks that fell the most over the last `lookback_weeks`. Weekly.
  drift    : post-earnings drift. After an earnings release, the stock's 3-day move around it minus SPY's
             (the "reaction"); buy releases in the top `top_frac` of the past year's reactions, hold `hold_days`
             trading days, at most k at a time. Checked weekly.
A month = 21 trading days, a week = 5 (shortcut: close enough for ranking; holidays shift it by a day).
"""
import math

import numpy as np

from . import costs as C
from .backtest import affordable, after_tax
from .rails import round_qty

MONTH, WEEK, YEAR = 21, 5, 252


# ---- panels and views ---------------------------------------------------------------------------------------
def view(P, n_days, cols):
    """A COPY of the panel with only the first n_days and the given ticker columns (plus SPY), like
    evolve.training_data: research never holds test-period or held-out prices in memory at all."""
    cols = sorted(set(cols) | {P["spy"]})
    out = {"dates": P["dates"][:n_days].copy(), "tickers": P["tickers"][cols].copy()}
    for k in ("open", "close", "adv", "member"):
        out[k] = P[k][:n_days][:, cols].copy()
    new = {j: i for i, j in enumerate(cols)}
    out["spy"] = new[P["spy"]]
    out["events"] = [(new[j], r) for j, r in P.get("events", []) if j in new and r + 1 < n_days]
    return finish(out)


def finish(P):
    """Add what the engine needs: the last day each column has a price (for delistings)."""
    has = np.isfinite(P["close"])
    n = len(P["dates"])
    P["last"] = np.where(has.any(axis=0), n - 1 - np.argmax(has[::-1], axis=0), -1)
    return P


def year_windows(dates, years):
    """{year: (first day index, first index of the next year)} for the years that exist in dates."""
    y = np.array([int(d[:4]) for d in dates])
    return {Y: (int(np.searchsorted(y, Y)), int(np.searchsorted(y, Y + 1))) for Y in years if (y == Y).any()}


# ---- strategies ---------------------------------------------------------------------------------------------
def month_ends(P, a, b):
    """Decision days for a monthly strategy: the close before the window, then every month's last trading day."""
    d = P["dates"]
    return [a - 1] + [t for t in range(a, b - 1) if d[t][5:7] != d[t + 1][5:7]]


def week_ends(P, a, b):
    """Decision days for a weekly strategy: the close before the window, then every week's last trading day."""
    d = P["dates"].astype("datetime64[D]")
    wk = (d - np.datetime64("1970-01-05")).astype(int) // 7          # week number (weeks start on Monday)
    return [a - 1] + [t for t in range(a, b - 1) if wk[t] != wk[t + 1]]


def top_k(score, k, best="high"):
    """Columns of the k best finite scores (high or low), best first."""
    ok = np.flatnonzero(np.isfinite(score))
    order = ok[np.argsort(-score[ok] if best == "high" else score[ok], kind="stable")]
    return order[:k]


class Momentum:
    def __init__(self, lookback_months=12, skip_months=1, k=10):
        self.L, self.S, self.k = int(lookback_months) * MONTH, int(skip_months) * MONTH, int(k)

    def decisions(self, P, a, b):
        return month_ends(P, a, b)

    def targets(self, P, t, held):
        if t - self.L < 0:
            return {}, set()
        c = P["close"]
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(P["member"][t], c[t - self.S] / c[t - self.L] - 1, np.nan)
        return {int(j): 1 / self.k for j in top_k(score, self.k)}, set()


class Reversal:
    def __init__(self, lookback_weeks=1, k=10):
        self.L, self.k = int(lookback_weeks) * WEEK, int(k)

    def decisions(self, P, a, b):
        return week_ends(P, a, b)

    def targets(self, P, t, held):
        if t - self.L < 0:
            return {}, set()
        c = P["close"]
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(P["member"][t], c[t] / c[t - self.L] - 1, np.nan)
        return {int(j): 1 / self.k for j in top_k(score, self.k, best="low")}, set()


class Drift:
    """Post-earnings drift. Needs P["events"] = [(column, reaction day r)]: the release could first move the price
    on day r. Reaction = return from the close of r-2 to the close of r+1 (days r-1, r, r+1) minus SPY's over
    the same days, so it's known at the close of r+1 and can only be traded from the next open."""

    def __init__(self, hold_days=60, k=10, top_frac=0.1):
        self.hold, self.k, self.top = int(hold_days), int(k), float(top_frac)
        self.book, self.prev = {}, None          # {column: decision day it was bought}, last decision day

    def decisions(self, P, a, b):
        return week_ends(P, a, b)

    def reactions(self, P):
        """(known day, column, reaction) for every usable event, sorted by known day (cached per panel)."""
        if P.get("_reactions") is None:
            c, s, rows = P["close"], P["spy"], []
            for j, r in P["events"]:
                if r - 2 >= 0 and r + 1 < len(c):
                    ar = (c[r + 1, j] / c[r - 2, j] - 1) - (c[r + 1, s] / c[r - 2, s] - 1)
                    if np.isfinite(ar):
                        rows.append((r + 1, j, ar))
            rows.sort()
            P["_reactions"] = (np.array([x[0] for x in rows], dtype=int), np.array([x[1] for x in rows], dtype=int),
                               np.array([x[2] for x in rows]))
        return P["_reactions"]

    def targets(self, P, t, held):
        kd, col, ar = self.reactions(P)
        prev = self.prev if self.prev is not None else t - WEEK
        self.prev = t
        self.book = {j: e for j, e in self.book.items() if j in held and t - e < self.hold}   # drop expired/missed
        past = ar[(kd > t - YEAR) & (kd <= t)]
        if len(past) < 50:                                         # too little history to say what "strong" is
            return {}, set(self.book)
        bar = np.quantile(past, 1 - self.top)
        new = np.flatnonzero((kd > prev) & (kd <= t) & (ar >= bar) & (ar > 0))
        new = [i for i in new[np.argsort(-ar[new], kind="stable")] if P["member"][t, col[i]]]
        buys = {}
        for i in new:
            j = int(col[i])
            if len(self.book) + len(buys) >= self.k:
                break
            if j not in self.book and j not in buys:
                buys[j] = 1 / self.k
        keep = set(self.book)
        self.book.update({j: t for j in buys})
        return buys, keep


class BuyHold:
    """A benchmark: buy once at the window's first open, never rebalance. spy=True: SPY only; else equal weight
    in every member of the universe that day."""

    def __init__(self, spy):
        self.spy = spy

    def decisions(self, P, a, b):
        return [a - 1]

    def targets(self, P, t, held):
        if self.spy:
            return {P["spy"]: 1.0}, set()
        cols = np.flatnonzero(P["member"][t] & np.isfinite(P["close"][t]))
        return {int(j): 1 / len(cols) for j in cols}, set()


STRATEGIES = {"momentum": Momentum, "reversal": Reversal, "drift": Drift}


# ---- the engine ---------------------------------------------------------------------------------------------
def slip_row(adv_row, cfg):
    """Slippage per side for one day's fills: the cost model (costs.py), or cfg["slippage"]["flat_pct"] for every
    stock (the cost-sensitivity check)."""
    flat = cfg["slippage"].get("flat_pct")
    if flat is not None:
        return np.full(len(adv_row), flat / 100)
    return C.slippage_pct(adv_row, True, cfg["slippage"])


def backtest(P, strat, a, b, cfg, rails, scale=1.0, max_pct=None, delist_return=None, slip_days=None,
             tax_on_sale=False):
    """Run `strat` on days a..b-1 (needs a >= 1: the first decision is at the close of day a-1).
    scale: budget multiplier (benchmarks with hundreds of stocks run on 100x the money, see pf_benchmark_note).
    max_pct: max % of the account per stock (rule 1), None for benchmarks.
    delist_return: if set (e.g. -0.30), a held stock whose prices stop for good is sold at its last close x
    (1 + delist_return) instead of its last close (the survivorship stress test).
    Returns metrics: ret, after_tax, max_dd, invested (average share of the account in stocks), trades,
    costs (slippage + fees), daily (daily returns), all in units of the $1,000 account (scale undone).
    slip_days: optional slippage per side for each day of P (a fraction, the same for every stock): honest costs by era
    over a multi-year window.
    tax_on_sale: pay tax at each sale with a gain (average cost per stock, losses carried forward, no refund at the
    end) instead of once on the window's result; then after_tax = ret. Also returns curve (account value: start,
    each close, after the final sale), costs_day / taxes_day (per day a..b-1) and taxes, all scale undone."""
    if a < 1 or b - a < 2:
        raise ValueError(f"window needs a >= 1 and 2+ days, got {a}..{b}")
    o, c, adv, last = P["open"], P["close"], P["adv"], P["last"]
    fees, frac = cfg["fees"], cfg["account"]["fractional_shares"]
    settle, tax = cfg["account"]["cash_settlement"], cfg["account"]["tax_rate"]
    budget = rails["budget"] * scale
    # The $5 minimum order is NOT scaled: a 100x benchmark stands for a fund, whose $225 slices must still trade.
    min_order, max_order = rails["min_order_usd"], rails["max_order_usd"] * scale
    keep_cash = rails["cash_buffer_pct"] / 100
    qty = np.zeros(c.shape[1])
    px = np.where(np.isfinite(c[a - 1]), c[a - 1], np.nan)        # last known price of each column
    cash, unsettled, pend_sell, pend_buy = budget, {}, {}, {}
    trades, slip_paid, fees_paid, fills = 0, 0.0, 0.0, []      # fills: (day, column, +bought / -sold, price)
    delisted = 0                                                # held stocks whose prices stopped for good
    curve, invested = [budget], []
    basis, carry = np.zeros(c.shape[1]), [0.0]                  # tax_on_sale: cost of what's held, losses to use
    costs_day, taxes_day = np.zeros(b - a), np.zeros(b - a)

    def sell(i, j, q, raw, s):
        nonlocal cash, trades, slip_paid, fees_paid
        value = q * raw * (1 - s)
        fee = C.sell_fees(q, value, fees)
        t = 0.0
        if tax_on_sale:
            part = basis[j] * min(q / qty[j], 1.0)
            basis[j] -= part
            gain = value - fee - part
            if gain < 0:
                carry[0] -= gain
            else:
                t = tax * max(0.0, gain - carry[0])
                carry[0] = max(0.0, carry[0] - gain)
            taxes_day[i - a] += t
        costs_day[i - a] += q * raw * s + fee
        if settle:
            unsettled[i + 1] = unsettled.get(i + 1, 0.0) + value - fee - t
        else:
            cash += value - fee - t
        qty[j] = 0.0 if q >= qty[j] - 1e-12 else qty[j] - q
        fills.append((i, j, -q, raw * (1 - s)))
        trades, slip_paid, fees_paid = trades + 1, slip_paid + q * raw * s, fees_paid + fee

    def decide(t, eq):
        """Turn the strategy's targets at the close of t into orders for the next open."""
        held = set(np.flatnonzero(qty).tolist())
        targets, keep = strat.targets(P, t, held)
        pend_sell.clear()
        pend_buy.clear()
        money = eq * (1 - keep_cash)
        cap = eq * max_pct / 100 if max_pct else math.inf
        for j in held | set(targets):
            if j in keep:
                continue
            want = min(targets.get(j, 0.0) * money, cap)
            have = qty[j] * px[j] if j in held else 0.0
            if j in held and want <= 0:
                pend_sell[j] = qty[j]                                  # exit completely, whatever the size
            elif have - want >= min_order:
                pend_sell[j] = (have - want) / px[j]
            elif want - have >= min_order:
                pend_buy[j] = min(want - have, max_order)

    strat_days = set(strat.decisions(P, a, b))
    decide(a - 1, budget)
    for i in range(a, b):
        cash += unsettled.pop(i, 0.0)                                  # yesterday's sales have settled
        slip = slip_row(adv[i], cfg) if slip_days is None else np.full(c.shape[1], slip_days[i])   # (wide) open
        for j in np.flatnonzero(qty):                                  # delisted: no price ever again
            if last[j] < i:
                delisted += 1
                sell(i, j, qty[j], c[last[j], j] * (1 + (delist_return or 0.0)),
                     slip[j] if np.isfinite(adv[last[j], j]) else slip.max())
                pend_sell.pop(j, None)
                pend_buy.pop(j, None)
        for j in list(pend_sell):                                      # 1) sells at the open
            if np.isfinite(o[i, j]) and qty[j] > 0:
                sell(i, j, min(pend_sell.pop(j), qty[j]), o[i, j], slip[j])
            elif qty[j] <= 0:
                pend_sell.pop(j)
        for j in sorted(pend_buy, key=lambda j: -pend_buy[j]):        # 2) buys with settled cash, biggest first
            if not np.isfinite(o[i, j]):
                continue
            fill = o[i, j] * (1 + slip[j])
            spend = min(pend_buy[j], cash)
            if spend < min_order:
                continue
            n, fee = affordable(round_qty(spend / fill, frac), fill, cash, fees, frac)
            if n <= 0:
                continue
            cash -= n * fill + fee
            qty[j] += n
            basis[j] += n * fill + fee
            costs_day[i - a] += n * o[i, j] * slip[j] + fee
            fills.append((i, j, n, fill))
            trades, slip_paid, fees_paid = trades + 1, slip_paid + n * o[i, j] * slip[j], fees_paid + fee
            rest = pend_buy[j] - n * fill
            if rest < min_order:
                del pend_buy[j]
            else:
                pend_buy[j] = rest                                     # the rest waits for settled cash
        px = np.where(np.isfinite(c[i]), c[i], px)
        h = np.flatnonzero(qty)
        value = float(np.sum(qty[h] * px[h]))
        eq = cash + sum(unsettled.values()) + value
        curve.append(eq)
        invested.append(value / eq if eq > 0 else 0.0)
        if i < b - 1 and i in strat_days:
            decide(i, eq)
    slip = slip_row(adv[b - 1], cfg) if slip_days is None else np.full(c.shape[1], slip_days[b - 1])
    for j in np.flatnonzero(qty):                                      # window end: sell everything at the close
        sell(b - 1, j, qty[j], px[j], slip[j] if np.isfinite(slip[j]) else slip.max())
    final = cash + sum(unsettled.values())
    curve.append(final)                                                # the last step = the selling costs
    eqc = np.array(curve)
    peak = np.maximum.accumulate(eqc)
    ret = final / budget - 1
    return {"ret": ret, "after_tax": ret if tax_on_sale else after_tax(ret, tax),
            "max_dd": float(np.max((peak - eqc) / peak)), "curve": eqc / scale, "costs_day": costs_day / scale,
            "taxes_day": taxes_day / scale, "taxes": float(taxes_day.sum()) / scale, "invested_day": np.array(invested),
            "invested": float(np.mean(invested)), "trades": trades, "costs": (slip_paid + fees_paid) / scale,
            "daily": np.diff(eqc) / eqc[:-1], "fills": fills, "delisted": delisted,
            "start": str(P["dates"][a]), "end": str(P["dates"][b - 1])}
