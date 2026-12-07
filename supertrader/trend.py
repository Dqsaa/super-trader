"""SPY trend filter: hold SPY above its N-month moving average, cash below. Aimed at smaller crashes.

PRE-REGISTERED (docs/trend-filter-preregistration.md, config/sim.json "trend", committed before this file existed):
the rule, the 3 trials (10 months textbook, 8 and 12 sensitivity), the four pass/fail criteria and the assumptions.

THE RULE: at each month-end close, SMA = mean of the last N month-end closes (this one included). Close above the
SMA: hold SPY (90% of the account: the 10% cash buffer rail). Otherwise hold cash. Orders fill at the next open.

THE ACCOUNT (simulate): one $1,000 cash account compounding over the whole research period (1994-2015):
  - sells fill at the open minus slippage and fees; their cash settles the next trading day (T+1), and buys use
    settled cash only, at most max_order_usd a day (the rest of a buy waits for the next open)
  - TAX AT EACH SALE: 25% of the realized gain (after losses carried forward) leaves the account right away, so the
    filter's taxes shrink what compounds afterwards. Buy & hold sells once (window end) and pays only then.
  - cash interest (optional): each night earns the previous trading day's T-bill rate, taxed at 25% as it accrues
  - window end: everything is sold at the last close
Prices are dividend-adjusted (total return); research never loads days after last_year.
"""
import io
import math
import os
import time
import urllib.request

import numpy as np
import pandas as pd

from . import costs as C
from . import data, tradelog
from .backtest import affordable
from .pfresearch import luck_bar, sharpe
from .rails import round_qty

TBILL = os.path.join(data.CACHE, "tbill_{}.csv")


def ndays(x, y):
    """Calendar days from date x to date y ('YYYY-MM-DD')."""
    return int((np.datetime64(str(y), "D") - np.datetime64(str(x), "D")) // np.timedelta64(1, "D"))


# ---- data ---------------------------------------------------------------------------------------------------
def download_tbill(series, path=None):
    """FRED's free CSV (no key). Saves date,rate (% per year) to the cache; backtests read only the cache."""
    path = path or TBILL.format(series)
    req = urllib.request.Request(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
                                 headers={"User-Agent": data.UA, "Accept": "*/*"})   # without Accept FRED stalls
    for attempt in range(3):                                   # FRED sometimes stalls a read: retry
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                df = pd.read_csv(io.BytesIO(r.read()), na_values=".")
            break
        except (TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(5)
    df.columns = ["date", "rate"]
    df = df.dropna()
    if len(df) < 1000:
        raise RuntimeError(f"FRED {series}: only {len(df)} rows, expected decades of daily data")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path, df


def load_spy(tc):
    """SPY daily bars up to the end of last_year only (the rest is dropped right after reading)."""
    b = data.load(tc["ticker"], "1d")
    keep = b["time"] < f"{tc['last_year'] + 1}-01-01"
    return {"dates": b["time"][keep], "open": b["open"][keep], "close": b["close"][keep], "adv": b["adv"][keep]}


def tbill_rates(dates, series, path=None):
    """Rate (% per year) known on each of our days (FRED's latest value on or before it)."""
    df = pd.read_csv(path or TBILL.format(series), index_col="date", parse_dates=True)
    out = df["rate"].reindex(pd.to_datetime(dates), method="ffill").to_numpy()
    if np.isnan(out).any():
        raise ValueError("T-bill rates missing for some days (download again: python -m supertrader trend-download)")
    return out


def honest_slip(dates, sim):
    """Honest slippage per side for each day (pre-registered era levels), as a fraction of price."""
    eras = sim["trend"]["honest_costs_early"] + sim["portfolio"]["robustness"]["honest_costs"]
    years = np.array([int(d[:4]) for d in dates])
    out = np.full(len(dates), np.nan)
    for e in eras:
        out[(years >= e["from"]) & (years <= e["to"])] = e["pct"] / 100
    return out


# ---- the rule -----------------------------------------------------------------------------------------------
def signals(dates, close, months):
    """{day index: True (hold SPY) / False (cash)} on each month-end close, once `months` month-ends exist.
    A day is a month end when the next trading day is in another month (the calendar is known in advance; the
    very last day of the data is never a decision day)."""
    ends = [t for t in range(len(dates) - 1) if dates[t][:7] != dates[t + 1][:7]]
    out = {}
    for k in range(months - 1, len(ends)):
        t = ends[k]
        out[t] = bool(close[t] > np.mean(close[[ends[i] for i in range(k - months + 1, k + 1)]]))
    return out


# ---- the account --------------------------------------------------------------------------------------------
def simulate(dates, o, c, slip, a, b, hold, cfg, rails, tax, rate=None):
    """Run days a..b-1 (first decision at the close of a-1). hold = {day: True/False} decisions at closes
    (buy & hold = {a-1: True}). slip = slippage per side for each day. rate = T-bill % per year per day, or None.
    Returns final value, curve (account value: start, each close, after the final sale), taxes, costs, switches,
    whipsaws, fills."""
    if a < 1 or (a - 1) not in hold:
        raise ValueError("need a decision at the close before the first day")
    fees, frac, settle = cfg["fees"], cfg["account"]["fractional_shares"], cfg["account"]["cash_settlement"]
    invest = 1 - rails["cash_buffer_pct"] / 100
    min_order, max_order = rails["min_order_usd"], rails["max_order_usd"] or math.inf
    st = {"cash": float(rails["budget"]), "qty": 0.0, "basis": 0.0, "carry": 0.0, "taxes": 0.0, "costs": 0.0}
    unsettled, fills = {}, []                                 # fills: (day, +shares bought / -sold, raw open/close)
    sell_next, to_buy, switches, whipsaws, last_exit, first_fill = False, 0.0, 0, 0, None, False
    curve, invested = [float(rails["budget"])], []

    def sell(i, raw):
        q = st["qty"]
        value = q * raw * (1 - slip[i])
        fee = C.sell_fees(q, value, fees)
        gain = value - fee - st["basis"]
        if gain < 0:
            st["carry"] -= gain                                # a loss waits for later gains (no refund)
            t = 0.0
        else:
            t = tax * max(0.0, gain - st["carry"])
            st["carry"] = max(0.0, st["carry"] - gain)
        st["taxes"] += t
        st["costs"] += q * raw * slip[i] + fee
        if settle:
            unsettled[i + 1] = unsettled.get(i + 1, 0.0) + value - fee - t
        else:
            st["cash"] += value - fee - t
        fills.append((i, -q, raw))
        st["qty"] = st["basis"] = 0.0

    for i in range(a - 1, b):
        if i >= a:
            if rate is not None:                               # last night's interest at yesterday's rate
                earned = (st["cash"] + sum(unsettled.values())) * rate[i - 1] / 100 * ndays(dates[i - 1], dates[i]) / 365
                st["cash"] += earned * (1 - tax)
                st["taxes"] += earned * tax
            st["cash"] += unsettled.pop(i, 0.0)
            if sell_next and st["qty"] > 0:
                sell(i, o[i])
                last_exit, sell_next = o[i], False
            spend = min(to_buy, st["cash"], max_order)
            if to_buy >= min_order and spend >= min_order:
                fill = o[i] * (1 + slip[i])
                n, fee = affordable(round_qty(spend / fill, frac), fill, st["cash"], fees, frac)
                if n > 0:
                    st["cash"] -= n * fill + fee
                    st["qty"] += n
                    st["basis"] += n * fill + fee
                    st["costs"] += n * o[i] * slip[i] + fee
                    to_buy = to_buy - n * fill if to_buy - n * fill >= min_order else 0.0
                    fills.append((i, n, o[i]))
                    if first_fill and last_exit is not None and o[i] > last_exit:
                        whipsaws += 1                          # got out, then back in at a higher price
                    first_fill = False
            eq = st["cash"] + sum(unsettled.values()) + st["qty"] * c[i]
            curve.append(eq)
            invested.append(st["qty"] * c[i] / eq if eq > 0 else 0.0)
        else:
            eq = st["cash"]
        if i < b - 1 and i in hold:
            in_ = st["qty"] > 0 or to_buy > 0
            if hold[i] and not in_:
                to_buy, first_fill, switches = eq * invest, True, switches + 1
            elif not hold[i] and in_:
                sell_next, to_buy, switches = st["qty"] > 0, 0.0, switches + 1
    if st["qty"] > 0:                                          # window end: sell everything at the last close
        sell(b - 1, c[b - 1])
    final = st["cash"] + sum(unsettled.values())
    curve.append(final)
    return {"final": final, "curve": np.array(curve), "invested": float(np.mean(invested)), "taxes": st["taxes"],
            "costs": st["costs"], "switches": switches, "whipsaws": whipsaws, "fills": fills}


def metrics(r, dates, a, b, budget):
    """Totals and risk numbers of one simulate() result."""
    cv = r["curve"]
    peak = np.maximum.accumulate(cv)
    years = ndays(dates[a - 1], dates[b - 1]) / 365.25
    ret = r["final"] / budget - 1
    return {**r, "ret": ret, "usd": r["final"] - budget, "cagr": (1 + ret) ** (1 / years) - 1 if ret > -1 else -1.0,
            "max_dd": float(np.max((peak - cv) / peak)), "sharpe": sharpe([np.diff(cv) / cv[:-1]]),
            "daily": np.diff(cv) / cv[:-1]}


def span(curve, dates, a, y1, y2):
    """Return and max drawdown of an account curve from the last close of y1-1 to the last close of y2."""
    years = np.array([int(d[:4]) for d in dates])
    t0, t1 = int(np.searchsorted(years, y1)) - 1, int(np.searchsorted(years, y2 + 1)) - 1
    seg = curve[1 + t0 - a: 2 + t1 - a] if t0 >= a - 1 else None
    if seg is None or len(seg) < 2:
        raise ValueError(f"span {y1}-{y2} is outside the run")
    peak = np.maximum.accumulate(seg)
    return {"ret": float(seg[-1] / seg[0] - 1), "max_dd": float(np.max((peak - seg) / peak))}


def criteria(f, bh, f_spans, bh_spans, tc):
    """The four pre-registered tests. f/bh = metrics of the before-tax run with after-tax cagr in 'cagr_after'."""
    cr = tc["criteria"]
    ratio = lambda m: m["cagr_after"] / m["max_dd"] if m["max_dd"] > 0 else math.inf
    rows = [("Max drawdown at least 30% smaller",
             f"{f['max_dd']:.1%} vs {bh['max_dd']:.1%} (needs <= {(1 - cr['dd_cut']) * bh['max_dd']:.1%})",
             f["max_dd"] <= (1 - cr["dd_cut"]) * bh["max_dd"]),
            ("Return / max drawdown better (annualized, after tax)",
             f"{ratio(f):.3f} vs {ratio(bh):.3f}", ratio(f) > ratio(bh)),
            (f"Sharpe no more than {cr['sharpe_slack']} lower",
             f"{f['sharpe']:.3f} vs {bh['sharpe']:.3f}", f["sharpe"] >= bh["sharpe"] - cr["sharpe_slack"])]
    ok, why = True, []
    for name in cr["crashes"]:
        a_, b_ = f_spans[name], bh_spans[name]
        good = a_["max_dd"] < b_["max_dd"] and a_["ret"] > b_["ret"]
        ok &= good
        why.append(f"{name[:7]}: DD {a_['max_dd']:.1%} vs {b_['max_dd']:.1%}, return {a_['ret']:+.1%} vs {b_['ret']:+.1%}")
    rows.append(("Helps in BOTH crashes (smaller drawdown AND higher return)", "; ".join(why), ok))
    return rows


# ---- the experiment -----------------------------------------------------------------------------------------
def run(S, sim, rails, rate=None, record=tradelog.record_trial):
    """Every variant on the research period. S = load_spy(); rate = tbill_rates() or None (skips the T-bill check).
    Returns {(months or 'bh', costs, cash, taxed): metrics} and the index range."""
    tc, tax = sim["trend"], sim["account"]["tax_rate"]
    d, o, c = S["dates"], S["open"], S["close"]
    years = np.array([int(x[:4]) for x in d])
    a, b = int(np.searchsorted(years, tc["first_year"])), len(d)
    if years[-1] != tc["last_year"] or a < 1:
        raise ValueError(f"SPY data must cover {tc['first_year'] - 1}..{tc['last_year']}")
    slips = {"honest": honest_slip(d, sim), "harsh": C.slippage_pct(S["adv"], True, sim["slippage"])}
    if np.isnan(slips["honest"][a:]).any():                     # fills happen from day a on
        raise ValueError("an honest cost level is missing for some research year")
    rates = {"0%": None, "T-bill": rate} if rate is not None else {"0%": None}
    months = [tc["textbook_months"]] + tc["sensitivity_months"]
    holds = {m: signals(d, c, m) for m in months}
    for m in months:
        if a - 1 not in holds[m]:
            raise ValueError(f"{m}-month average not warmed up by the close before {tc['first_year']}")
    holds["bh"] = {a - 1: True}
    out = {}
    for m, h in holds.items():
        for cost, sl in slips.items():
            for cash, rt in rates.items():
                for taxed in (False, True):
                    r = simulate(d, o, c, sl, a, b, h, sim, rails, tax if taxed else 0.0, rt)
                    out[(m, cost, cash, taxed)] = metrics(r, d, a, b, rails["budget"])
                if m != "bh":
                    main = cost == "honest" and cash == "0%"
                    record("trend", f"months={m}" + ("" if main else f", costs={cost}, cash={cash}"),
                           kind="strategy" if main else "robustness")
    for key, m in out.items():                                 # after-tax cagr next to the before-tax risk numbers
        m["cagr_after"] = out[key[:3] + (True,)]["cagr"]
    return out, a, b


def report(out, a, b, S, sim, n_trials, n_robust):
    """The plain-English report. Returns (text, verdict dict)."""
    tc, budget = sim["trend"], 1000.0
    d = S["dates"]
    m0 = tc["textbook_months"]
    months = [m0] + tc["sensitivity_months"]
    has_tbill = any(k[2] == "T-bill" for k in out)
    years = ndays(d[a - 1], d[b - 1]) / 365.25
    L = [f"SPY TREND FILTER on the research period {d[a]}..{d[b - 1]} ({years:.1f} years), one $1,000 account "
         "compounding the whole time.",
         "Pre-registered: docs/trend-filter-preregistration.md (committed before any code or result). Hidden test "
         f"period (from {sim['portfolio']['test_start']}) never used: SPY's rows after {tc['last_year']} are dropped right "
         "after reading.",
         "Rule: at each month-end close, SPY above its N-month average (of month-end closes) -> hold SPY (90% of the "
         "account), else cash. Fills at the next open.", ""]

    def table(cost, cash):
        rows = [("", "after tax", "before tax", "max DD", "CAGR/DD", "total/DD", "Sharpe", "invested", "switches",
                 "whipsaws", "costs", "taxes")]
        for m in months + ["bh"]:
            bt, at = out[(m, cost, cash, False)], out[(m, cost, cash, True)]
            rows.append((f"{m}-month filter" if m != "bh" else "SPY buy & hold",
                         f"${at['final']:,.0f} ({at['ret']:+.0%})", f"${bt['final']:,.0f} ({bt['ret']:+.0%})",
                         f"{bt['max_dd']:.1%}", f"{at['cagr'] / bt['max_dd']:.3f}", f"{at['ret'] / bt['max_dd']:.2f}",
                         f"{bt['sharpe']:.3f}", f"{bt['invested']:.0%}", str(bt["switches"]), str(bt["whipsaws"]),
                         f"${at['costs']:,.0f}", f"${at['taxes']:,.0f}"))
        w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        return ["  " + "  ".join(x.rjust(w[i]) if i else x.ljust(w[i]) for i, x in enumerate(r)) for r in rows]

    L += ["1) MAIN RESULT (honest costs by era, cash earns 0%, 25% tax at each sale with a gain)",
          "   'after tax' = account value at the end after every tax paid; max DD, Sharpe and invested come from the "
          "before-tax run;",
          "   CAGR/DD = annualized after-tax return / max DD (the pre-registered measure); total/DD for information."]
    L += table("honest", "0%")
    bh = out[("bh", "honest", "0%", False)]
    L += ["", "2) BY PERIOD (main assumptions, before tax; each period from the previous year's last close)"]
    hdr = ["   period          " + "".join(f"{(str(m) + '-month' if m != 'bh' else 'buy & hold'):>24}"
                                           for m in months + ["bh"]) + "   10-month vs buy & hold"]
    L += hdr
    spans = {m: {name: span(out[(m, "honest", "0%", False)]["curve"], d, a, *yy) for name, yy in tc["periods"].items()}
             for m in months + ["bh"]}
    for name in tc["periods"]:
        cells = "".join(f"{spans[m][name]['ret']:>+12.1%} DD {spans[m][name]['max_dd']:>6.1%}  " for m in months + ["bh"])
        f, h = spans[m0][name]["ret"], spans["bh"][name]["ret"]
        if "crash" in name:
            note = ("buy & hold didn't lose here" if h >= 0 else f"avoided ALL of the loss and gained {f:+.0%}" if f >= 0
                    else f"avoided {1 - f / h:.0%} of the loss")
        else:
            note = f"missed {(h - f) * 100:.0f} points of the gain" if h > f else f"beat it by {(f - h) * 100:.0f} points"
        L.append(f"   {name:<15} {cells} {note}")
    L += ["", "3) WHIPSAWS (an exit followed by a re-entry at a higher price: a false alarm that cost money)"]
    for m in months:
        r = out[(m, "honest", "0%", False)]
        exits = r["switches"] // 2                                          # switches alternate: entry, exit, ...
        L.append(f"   {m}-month: {r['whipsaws']} of {exits} exits were whipsaws; {r['switches']} switches in "
                 f"{years:.0f} years")
    L += ["", f"4) PRE-REGISTERED CRITERIA ({m0}-month rule, main assumptions, vs SPY buy & hold with the same costs "
              "and taxes)"]
    main = criteria(out[(m0, "honest", "0%", False)], bh, spans[m0], spans["bh"], tc)
    for name, detail, ok in main:
        L.append(f"   {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    passed = all(ok for _, _, ok in main)
    L += [f"   VERDICT: {'PASS' if passed else 'FAIL'} ({sum(ok for _, _, ok in main)} of 4 criteria met)", ""]

    L += ["5) ASSUMPTION CHECKS (not new trials): the same four criteria under other costs and cash interest"]
    checks = {}
    for cost in ("honest", "harsh"):
        for cash in (("0%", "T-bill") if has_tbill else ("0%",)):
            b_ = out[("bh", cost, cash, False)]
            bsp = {n: span(b_["curve"], d, a, *tc["periods"][n]) for n in tc["criteria"]["crashes"]}
            for m in months:
                f_ = out[(m, cost, cash, False)]
                fsp = {n: span(f_["curve"], d, a, *tc["periods"][n]) for n in tc["criteria"]["crashes"]}
                rows = criteria(f_, b_, fsp, bsp, tc)
                checks[(m, cost, cash)] = all(ok for _, _, ok in rows)
                fails = [str(i + 1) for i, (_, _, ok) in enumerate(rows) if not ok]
                L.append(f"   {cost:>6} costs, cash {cash:>6}, {m:>2}-month: {'PASS' if not fails else 'FAIL'}"
                         + (f" (fails criterion {', '.join(fails)})" if fails else "")
                         + f"   after tax ${out[(m, cost, cash, True)]['final']:,.0f} vs buy & hold "
                           f"${out[('bh', cost, cash, True)]['final']:,.0f}; max DD {f_['max_dd']:.1%} vs {b_['max_dd']:.1%}")
    if has_tbill:
        L += ["", "   With cash at the T-bill rate (main costs):"] + table("honest", "T-bill")
    L += ["", "   With the old harsh cost model (cash 0%):"] + table("harsh", "0%")

    bar = luck_bar(n_trials, years)
    excess = sharpe([out[(m0, "honest", "0%", False)]["daily"] - bh["daily"]])
    L += ["", "6) LUCK",
          f"   Strategy trials on research data so far: {n_trials} (portfolio 14 + trend 3); robustness re-scorings: "
          f"{n_robust} (not counted).",
          f"   Luck bar over these {years:.0f} years: Sharpe {bar:.2f} (sqrt(2 ln {n_trials}) / sqrt({years:.0f})). "
          f"The portfolio phase's 14-year bar becomes {luck_bar(n_trials, 14):.2f}.",
          f"   The {m0}-month filter's Sharpe is {out[(m0, 'honest', '0%', False)]['sharpe']:.2f} (buy & hold "
          f"{bh['sharpe']:.2f}); the Sharpe of its daily edge over buy & hold is {excess:+.2f}.",
          "   The filter's goal is smaller crashes, not beating the bar; the bar says how much of any Sharpe gain "
          "could be luck.", "",
          "CAVEATS: dividends are reinvested inside adjusted prices and never taxed (real dividends are taxed every "
          "year; this flatters buy & hold, which holds SPY more of the time). Taxes are paid at the moment of each "
          "sale (in reality next April). One period, two big crashes: a small sample for crash protection."]
    return "\n".join(L), {"passed": passed, "criteria": main, "checks": checks, "luck_bar": bar}
