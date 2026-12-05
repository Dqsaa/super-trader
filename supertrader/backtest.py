"""The backtester: one strategy, one stock, one paper account.

run_backtest is a pure function: the same bars, strategy, params, costs and rails always give the
same result, and it touches no files or network, so it is safe to run in many processes at once.

The timeline for every bar i (this ordering is what prevents lookahead):
  open of bar i  : orders decided at the close of bar i-1 fill here (exits first, then entries).
                   If the price gapped past the stop or target overnight, we fill at the open.
  during bar i   : the stop-loss or take-profit can trigger. If the bar touched both, we can't
                   know which came first, so we assume the stop (the worst case).
  close of bar i : the strategy looks at bars 0..i and decides what to do at bar i+1's open.
"""
import datetime

import numpy as np

from . import costs as C
from . import rails as R
from .strategies import STRATEGIES


def after_tax(ret, rate):
    """Profits are taxed as short-term gains; losses are left as they are (no tax refund assumed)."""
    return ret * (1 - rate) if ret > 0 else ret


def affordable(n, fill, avail, fees, fractional):
    """Shrink n so the shares plus the buy fee fit in `avail`. Returns (shares, fee).
    One step is enough: fewer shares never cost a bigger fee."""
    fee = C.buy_fees(n, fees)
    if n * fill + fee > avail:
        n = max(0, R.round_qty((avail - fee) / fill, fractional))
        fee = C.buy_fees(n, fees)
    return n, fee


def buy_and_hold(o, c, slip, start, end, cfg, rails):
    """The benchmark, with the same account, costs, share rules and taxes as the bots: buy with all
    cash above the buffer at the first open, sell at the last close. (Settlement can't bite here:
    there is only one sale, at the very end.) Returns (total return, max drawdown, average share of the
    account invested), the last two measured on bar closes like the bot's."""
    budget, fees, frac = rails["budget"], cfg["fees"], cfg["account"]["fractional_shares"]
    avail = budget * (1 - rails["cash_buffer_pct"] / 100)
    fill = o[start] * (1 + slip[start])
    n, fee = affordable(R.round_qty(avail / fill, frac), fill, avail, fees, frac)
    if n == 0:
        return 0.0, 0.0, 0.0
    value = n * c[end - 1] * (1 - slip[end - 1])
    proceeds = value - C.sell_fees(n, value, fees)
    left = budget - n * fill - fee                      # the cash buffer (and rounding) stays uninvested
    held = n * np.asarray(c[start:end])
    curve = np.concatenate(([budget], left + held, [left + proceeds]))
    peak = np.maximum.accumulate(curve)
    return (left + proceeds) / budget - 1, float(np.max((peak - curve) / peak)), float(np.mean(held / (left + held)))


def run_backtest(bars, strategy, params, cfg, rails, start=0, end=None):
    """Trade `strategy` with `params` on bars[start:end]. Returns (metrics dict, list of trades).

    bars:   dict of numpy arrays from data.load() (or data.make_bars() in tests)
    params: validated genes (strategies.check_params); cfg: config/sim.json; rails: rails.make_rails()
    Indicators may use bars before `start` (that's the past, so it's allowed) but never bars at or
    after `end`: the strategy only ever sees bars[:end]."""
    end = len(bars["close"]) if end is None else end
    if end - start < 2:
        raise ValueError(f"backtest window needs at least 2 bars, got start={start} end={end}")
    view ={k: v[:end] if isinstance(v, np.ndarray) else v for k, v in bars.items()}
    enter, exit_ = STRATEGIES[strategy]["signals"](view, params)
    slip = C.slippage_pct(view["adv"], view["edge"], cfg["slippage"])

    # Plain Python lists: much faster than numpy for element-by-element access in a loop.
    o, h, l, c = (view[k].tolist() for k in ("open", "high", "low", "close"))
    day, minute, last_of_day = view["day"].tolist(), view["minute"].tolist(), view["last_of_day"].tolist()
    sl, ent, ext, times = slip.tolist(), enter.tolist(), exit_.tolist(), view["time"]
    edge, edge_mult = view["edge"], cfg["slippage"]["edge_hour_mult"]   # only read when a trade opens
    intraday = view["intraday"]

    fees, acct = cfg["fees"], cfg["account"]
    settle, flat_by, frac = acct["cash_settlement"], acct["flat_by_enabled"], acct["fractional_shares"]
    tp_on = params.get("take_profit_on", True)          # off: the target is out of reach (infinite)
    stop_pct, tp_pct = params["stop_pct"] / 100, params["take_profit_pct"] / 100 if tp_on else float("inf")
    size_frac, rr = params["size_frac"], params["take_profit_pct"] / params["stop_pct"] if tp_on else float("inf")
    budget = float(rails["budget"])
    buffer = budget * rails["cash_buffer_pct"] / 100
    max_loss = rails["max_loss_per_trade_usd"]
    win_lo, win_hi, flat_min = rails["_win_lo"], rails["_win_hi"], rails["_flat_min"]

    cash = budget                 # settled cash: the only money we may spend
    unsettled = []                # [(trading-day number it settles on, amount)]
    unsettled_total = 0.0
    qty = 0
    entry_px = entry_fee = entry_slip = stop_px = tp_px = entry_risk = 0.0
    entry_i = -1
    cur_day, trades_today, risk_today = -1, 0, 0.0
    daytrades = []                # trading-day numbers of same-day round trips (for the PDT count)
    pend_entry = pend_exit = False
    peak, max_dd = budget, 0.0
    bars_in, invested = 0, 0.0    # bars that closed holding a position; sum of (position value / equity) at closes
    trades, blocked = [], {}
    slip_paid = fees_paid = 0.0
    # Trades that lost more than max_loss. No rule can prevent these: a price gap past the stop, or exit
    # slippage wider than estimated at entry because the stock's trading volume fell while the trade was open.
    over = {"gap": 0, "slippage": 0}

    def close_position(i, raw, why):
        nonlocal cash, unsettled_total, qty, slip_paid, fees_paid
        fill = raw * (1 - sl[i])
        value = qty * fill
        fee = C.sell_fees(qty, value, fees)
        proceeds = value - fee
        if settle:                # cash account: proceeds settle on the next trading day (T+1)
            unsettled.append((day[i] + 1, proceeds))
            unsettled_total += proceeds
        else:
            cash += proceeds
        pnl = proceeds - qty * entry_px - entry_fee
        if day[i] == day[entry_i]:
            daytrades.append(day[i])
        if pnl < -max_loss - 0.005:
            over["gap" if why == "stop_gap" else "slippage"] += 1
        exit_slip = qty * raw * sl[i]
        slip_paid += exit_slip
        fees_paid += fee
        trades.append({"entry_time": times[entry_i], "exit_time": times[i], "qty": qty,
                       "entry_price": entry_px, "exit_price": fill, "pnl": pnl,
                       "fees": entry_fee + fee, "slippage": entry_slip + exit_slip, "reason": why,
                       "risk": entry_risk, "r": pnl / entry_risk})     # r: profit in units of the money risked
        qty = 0

    for i in range(start, end):
        d = day[i]
        if d != cur_day:          # a new trading day: reset the day's counters, release settled cash
            cur_day, trades_today, risk_today = d, 0, 0.0
            if unsettled:
                ready = sum(a for sd, a in unsettled if sd <= d)
                cash += ready
                unsettled_total -= ready
                unsettled[:] = [(sd, a) for sd, a in unsettled if sd > d]

        # 1) At the open: a gap through the stop/target, or an exit decided at the last close.
        exited = False
        if qty:
            op = o[i]
            if op <= stop_px:
                close_position(i, op, "stop_gap")     # gapped through the stop: we get the open, not the stop
            elif op >= tp_px:
                close_position(i, op, "target_gap")
            elif pend_exit:
                close_position(i, op, "signal")
            elif flat_by and minute[i] >= flat_min:
                close_position(i, op, "flat_by")
            exited = qty == 0

        # 2) At the open: a new entry, if every rail allows it.
        waiting = False
        if pend_entry and not qty and not exited:
            m = minute[i]
            if intraday and ((win_lo is not None and m < win_lo) or (win_hi is not None and m > win_hi)
                             or (flat_by and m >= flat_min)):
                waiting = True                         # outside the entry window: retry at the next open
            else:
                s = sl[i]
                fill = o[i] * (1 + s)
                stop = fill * (1 - stop_pct)
                worst = s if edge[i] else s * edge_mult     # slippage if the stop fills in the first/last hour
                risk_share = fill - stop * (1 - worst)      # loss per share if the stop fills
                most = max_loss / risk_share                # upper bound on shares, so the fees below are an upper bound
                fee_res = C.buy_fees(most, fees) + C.sell_fees(most, most * stop, fees)
                n = R.size_entry(fill, risk_share, cash, rails, size_frac, frac, fee_res)
                n, fee = affordable(n, fill, cash - buffer, fees, frac)
                trade_risk = n * risk_share + fee_res       # the most this entry can lose at its stop
                daytrades[:] = [x for x in daytrades if d - x < 5]
                pdt_count = trades_today + sum(1 for x in daytrades if x != d)
                why = R.entry_block(rails, rr, n, n * fill, trades_today, risk_today, trade_risk, pdt_count)
                if why:
                    blocked[why] = blocked.get(why, 0) + 1
                else:
                    qty, entry_px, entry_fee, entry_i, entry_risk = n, fill, fee, i, trade_risk
                    stop_px, tp_px = stop, fill * (1 + tp_pct)
                    entry_slip = n * o[i] * s
                    cash -= n * fill + fee
                    trades_today += 1
                    risk_today += trade_risk
                    slip_paid += entry_slip
                    fees_paid += fee

        # 3) During the bar: stop-loss or take-profit. Stop first: if both were touched, assume the worst.
        if qty:
            if l[i] <= stop_px:
                close_position(i, stop_px, "stop")
            elif h[i] >= tp_px:
                close_position(i, tp_px, "target")
            elif flat_by and last_of_day[i]:
                close_position(i, c[i], "flat_by")

        eq = cash + unsettled_total + qty * c[i]
        if qty:
            bars_in += 1
            invested += qty * c[i] / eq
        if eq > peak:
            peak = eq
        elif (peak - eq) / peak > max_dd:
            max_dd = (peak - eq) / peak

        # 4) At the close: the strategy decides what happens at the next open. An exit signal wins over an entry.
        pend_exit = ext[i]
        pend_entry = (ent[i] or waiting) and not ext[i]

    if qty:                       # end of the period: sell at the last close so every run ends in cash
        close_position(end - 1, c[end - 1], "end")
    final = cash + unsettled_total
    max_dd = max(max_dd, (peak - final) / peak)

    ret = final / budget - 1
    bh, bh_dd, bh_inv = buy_and_hold(o, c, sl, start, end, cfg, rails)
    tax = acct["tax_rate"]
    wins = sum(1 for t in trades if t["pnl"] > 0)
    # Expectancy in R: the average trade's profit divided by what it risked (its max loss at the stop, fees
    # included). It doesn't depend on position size. Tax: profits taxed, losses not refunded, like the returns.
    exp_r = float(np.mean([t["r"] for t in trades])) if trades else 0.0
    return {
        "total_return": ret, "after_tax_return": after_tax(ret, tax),
        "bh_return": bh, "bh_after_tax_return": after_tax(bh, tax),
        "vs_bh": ret - bh, "vs_bh_after_tax": after_tax(ret, tax) - after_tax(bh, tax),
        "max_drawdown": max_dd, "trades": len(trades),
        "win_rate": wins / len(trades) if trades else 0.0,
        "slippage_paid": slip_paid, "fees_paid": fees_paid, "costs_paid": slip_paid + fees_paid,
        "blocked": blocked, "gap_overshoots": over["gap"], "slippage_overshoots": over["slippage"],
        "worst_trade": min((t["pnl"] for t in trades), default=0.0),
        "expectancy_r": exp_r, "expectancy_r_after_tax": after_tax(exp_r, tax),
        "rs": [t["r"] for t in trades],          # each trade's R, for the fitness (which caps big ones)
        "days": (datetime.date.fromisoformat(str(times[end - 1])[:10])
                 - datetime.date.fromisoformat(str(times[start])[:10])).days,    # calendar length of the window
        # Exposure, measured at bar closes over the whole window (out of the market counts as 0% invested).
        "time_in_market": bars_in / (end - start), "avg_invested": invested / (end - start),
        "bh_time_in_market": 1.0, "bh_avg_invested": bh_inv, "bh_max_drawdown": bh_dd,
    }, trades


def split_points(times, ref_times, train_frac):
    """(first bar, first test bar, end) for one stock. The dates come from the reference (SPY), so
    every stock is split on the same day: older train_frac is train, the newest part is test."""
    cut = ref_times[int(len(ref_times) * train_frac)]
    return int(np.searchsorted(times, ref_times[0])), int(np.searchsorted(times, cut)), len(times)


def evaluate(data, ref_times, strategy, params, cfg, rails, holdout, train_frac, peek=False):
    """Backtest one strategy on every stock. Returns one row per (stock, period):
    train = normal stocks, older part; test = normal stocks, newest part;
    holdout = held-out stocks, newest part only (never seen in training at all).
    Test and holdout are only backtested with peek=True (the caller must log the peek)."""
    rows = []
    for sym, bars in data.items():
        if sym in rails["blocked"]:
            continue
        a, cut, b = split_points(bars["time"], ref_times, train_frac)
        held = sym in holdout
        for group, s, e in (("train", a, cut), ("test", cut, b)):
            if (held and group == "train") or (group == "test" and not peek) or e - s < 2:
                continue
            m, trades = run_backtest(bars, strategy, params, cfg, rails, s, e)
            rows.append({"ticker": sym, "group": "holdout" if held else group,
                         "start": str(bars["time"][s]), "end": str(bars["time"][e - 1]),
                         **m, "trade_list": trades})
    return rows


def exposure(rows):
    """Exposure and fairer comparisons over many accounts, for the bot and for buy & hold (after tax):
    in_market   share of bars that closed holding a position
    invested    average share of the account in the market (0 while out)
    per_dollar  return per dollar actually invested = average return / average share invested
    ret_dd      average return / average max drawdown (how much it earned per unit of pain)
    Ratios of averages, not averages of ratios: one stock with a tiny position can't blow them up."""
    m = lambda k: float(np.mean([r[k] for r in rows]))
    ratio = lambda a, b: a / b if b > 0 else float("nan")
    return {who: {"in_market": m(p + "time_in_market"), "invested": m(p + "avg_invested"),
                  "per_dollar": ratio(m(p + "after_tax_return"), m(p + "avg_invested")),
                  "ret_dd": ratio(m(p + "after_tax_return"), m(p + "max_drawdown"))}
            for who, p in (("bot", ""), ("bh", "bh_"))}


def summarize(rows):
    """Average the rows of each group (train / test / holdout) into one line of scores."""
    out = {}
    for g in ("train", "test", "holdout"):
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        n_trades = sum(r["trades"] for r in rs)
        blocked = {}
        for r in rs:
            for k, v in r["blocked"].items():
                blocked[k] = blocked.get(k, 0) + v
        out[g] = {
            "tickers": len(rs), "start": min(r["start"] for r in rs), "end": max(r["end"] for r in rs),
            **{k: float(np.mean([r[k] for r in rs])) for k in (
                "total_return", "after_tax_return", "bh_return", "bh_after_tax_return",
                "vs_bh", "vs_bh_after_tax", "max_drawdown")},
            "trades": n_trades,
            "win_rate": sum(r["win_rate"] * r["trades"] for r in rs) / n_trades if n_trades else 0.0,
            "costs_paid": sum(r["costs_paid"] for r in rs),
            "beat_bh": sum(r["vs_bh_after_tax"] > 0 for r in rs),
            "gap_overshoots": sum(r["gap_overshoots"] for r in rs),
            "slippage_overshoots": sum(r["slippage_overshoots"] for r in rs),
            "worst_trade": min(r["worst_trade"] for r in rs),
            "blocked": blocked, "exposure": exposure(rs),
        }
    return out
