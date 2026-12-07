"""Robustness checks for the portfolio strategies, on research years only (no test period, no held-out stocks).

1. COST SENSITIVITY: the textbook settings re-run with a flat slippage per side (0.02% ... 0.25%; SEC/TAF/CAT fees
   still charged), with no costs at all, with the honest cost of each era (config "portfolio.robustness",
   chosen from published research BEFORE this check ran), with twice that, and with our usual cost model.
   Equal-weight buy & hold always pays the same cost level. Break-even = the flat cost per side at which the
   strategy's total after-tax $ falls to equal weight's (found by bisection).

2. SURVIVORSHIP STRESS (reversal): members missing from our data are mostly the worst outcomes. We can't see their
   prices, so we add their effect by hand:
     events   members that left the index and have no usable data: either the known bankruptcies (their final
              ticker ends in "Q": Enron = ENRNQ, Lehman = LEHMQ, ...) or, harsher, EVERY missing exit (most were
              actually buyouts, which don't lose money)
     reversal assume it caught each event in its final week (a collapsing stock is a top weekly loser): one slot,
              1/k of the 90% invested, earns the delisting return d instead of roughly nothing
     benchmark equal weight would have held each event that was a member at the year's start, with weight
              1/(all members) of the 90%, and loses d on it
   With "every missing exit", stocks in our data whose prices stop while held also get d (engine delist_return).
   Shortcuts: amounts are on the starting $1,000 (equity drifts during the year); a stock caught for several weeks
   on its way down is only covered by the -100% case.
"""
import math

import numpy as np

from . import pfdata, tradelog
from .backtest import after_tax
from .pfresearch import BENCH, label, luck_bar, pct, sharpe, usd
from .portfolio import STRATEGIES, BuyHold, backtest, year_windows


# ---- costs --------------------------------------------------------------------------------------------------
def with_cost(cfg, level):
    """cfg for one cost level: None = our cost model, "none" = no slippage and no fees, a number = flat % per side."""
    if level is None:
        return cfg
    if level == "none":
        return cfg | {"slippage": cfg["slippage"] | {"flat_pct": 0.0}, "fees": {k: 0.0 for k in cfg["fees"]
                                                                                  if not k.startswith("_")}}
    return cfg | {"slippage": cfg["slippage"] | {"flat_pct": float(level)}}


def honest_pct(Y, eras, mult=1.0):
    """The honest flat cost per side for year Y (from config), times mult."""
    for e in eras:
        if e["from"] <= Y <= e["to"]:
            return e["pct"] * mult
    raise ValueError(f"no honest cost for {Y} in config portfolio.robustness.honest_costs")


def level_of(level, Y, eras):
    """A cost level for year Y: "honest" / "honest x2" look up the era, the rest pass through."""
    if level == "honest":
        return honest_pct(Y, eras)
    if level == "honest x2":
        return honest_pct(Y, eras, 2.0)
    return level


class Runner:
    """Runs a strategy and equal weight year by year at a cost level, caching equal weight (it doesn't depend on
    the strategy)."""

    def __init__(self, R, cfg, rails, pfc):
        self.R, self.cfg, self.rails, self.pfc = R, cfg, rails, pfc
        self.eras = pfc["robustness"]["honest_costs"]
        self.win = year_windows(R["dates"], range(1990, pfc["last_research_year"] + 1))
        self._ew = {}

    def strategy(self, name, settings, years, level, delist=None):
        out = {}
        for Y in years:
            a, b = self.win[Y]
            out[Y] = backtest(self.R, STRATEGIES[name](**settings), a, b, with_cost(self.cfg, level_of(level, Y, self.eras)),
                              self.rails, max_pct=self.pfc["max_stock_pct"], delist_return=delist)
        return out

    def ew(self, years, level, delist=None):
        out = {}
        for Y in years:
            key = (Y, level, delist)
            if key not in self._ew:
                a, b = self.win[Y]
                self._ew[key] = backtest(self.R, BuyHold(False), a, b, with_cost(self.cfg, level_of(level, Y, self.eras)),
                                         self.rails, scale=self.pfc["benchmark_scale"], delist_return=delist)
            out[Y] = self._ew[key]
        return out


def totals(res, years, budget, tax, extra=None):
    """(total $ before tax, total $ after tax) over the years; extra = {year: $ added before tax} (stress test)."""
    extra = extra or {}
    before = [res[Y]["ret"] + extra.get(Y, 0.0) / budget for Y in years]
    return float(sum(before) * budget), float(sum(after_tax(r, tax) for r in before) * budget)


def break_even(run, name, settings, years, budget, tax, hi=1.0, steps=16):
    """The flat slippage % per side where the strategy's total after-tax $ equals equal weight's. None if it trails
    even at zero slippage; '>hi' if it still leads at hi%."""
    def gap(c):
        s, e = run.strategy(name, settings, years, c), run.ew(years, c)
        return sum(after_tax(s[Y]["ret"], tax) - after_tax(e[Y]["ret"], tax) for Y in years) * budget
    if gap(0.0) <= 0:
        return None
    if gap(hi) > 0:
        return f">{hi}"
    lo_, hi_ = 0.0, hi
    for _ in range(steps):
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if gap(mid) > 0 else (lo_, mid)
    return (lo_ + hi_) / 2


# ---- survivorship -------------------------------------------------------------------------------------------
def missing_exits(R, sp, hidden, years):
    """{year: [(ticker, exit date, known bankruptcy?)]} for members that left the index while we have no usable
    prices for them, and {year: number of all members (with or without data) at the year's first day}.
    Held-out tickers are left out entirely."""
    col = {t: j for j, t in enumerate(R["tickers"])}
    exits, members = {Y: [] for Y in years}, {}
    for Y in years:
        day = f"{Y}-01-01"
        members[Y] = sum(1 for t, ss in sp.items() if t not in hidden
                         for s, e in ss if s <= day and (e is None or e >= day))
    for t, ss in sp.items():
        if t in hidden:
            continue
        for s, e in ss:
            if not e or int(e[:4]) not in exits:
                continue
            j = col.get(t)
            if j is not None:
                a, b = (int(np.searchsorted(R["dates"], x)) for x in (s, e))
                if R["member"][a:b + 1, j].any():
                    continue                                    # we have its prices: not missing
            exits[int(e[:4])].append((t, e, len(t) >= 4 and t.endswith("Q"), s <= f"{e[:4]}-01-01"))
    return exits, members


def stress_extra(exits, members, d, k, only_bankrupt, budget, invest=0.9):
    """({year: $ change for reversal}, {year: $ change for equal weight}) for delisting return d."""
    rev, ew = {}, {}
    for Y, ev in exits.items():
        ev = [x for x in ev if x[2] or not only_bankrupt]
        rev[Y] = len(ev) * invest * budget / k * d
        ew[Y] = sum(1 for x in ev if x[3]) * invest * budget / members[Y] * d
    return rev, ew


# ---- the report ---------------------------------------------------------------------------------------------
def robustness(R, cfg, rails, pfc, sp, hidden, record=tradelog.record_trial):
    """Run both checks. Returns the report text."""
    rb, budget, tax = pfc["robustness"], rails["budget"], cfg["account"]["tax_rate"]
    run = Runner(R, cfg, rails, pfc)
    levels = ["none"] + rb["cost_levels_pct"] + ["honest", "honest x2", None]
    names = {"none": "no costs at all", None: "our cost model", "honest": "honest by era", "honest x2": "honest x2"}
    nm = lambda lv: names[lv] if lv in names else f"{lv:.2f}%"
    L = ["PORTFOLIO ROBUSTNESS CHECKS (research years only; test period and held-out stocks stay hidden)",
         "Textbook settings only. Each year is a fresh $1,000 account; totals add the years up. Equal-weight buy & hold "
         "pays the same cost level.", "",
         "1. COST SENSITIVITY: slippage per side as shown (flat for every stock), plus SEC/TAF/CAT fees (rounded up per "
         "order to the cent: ~0.03% on a $90 sale, so fees matter at the lowest levels)."]
    verdict = {}
    for name, s in pfc["strategies"].items():
        tb = s["textbook"]
        years = list(range(s["first_test_year"], pfc["last_research_year"] + 1))
        L += [f"\n  {name.upper()} ({label(tb)}), {years[0]}-{years[-1]}:",
              f"  {'cost per side':22}{'before $':>10}{'after $':>10}{'EW after $':>12}{'vs EW $':>10}"
              f"{'Sharpe':>8}{'vs EW Sh.':>10}{'beat EW':>9}"]
        for lv in levels:
            record(name, f"{label(tb)} | cost {nm(lv)}", kind="robustness")
            res, ew = run.strategy(name, tb, years, lv), run.ew(years, lv)
            b, a = totals(res, years, budget, tax)
            _, ea = totals(ew, years, budget, tax)
            ex = sharpe([res[Y]["daily"] - ew[Y]["daily"] for Y in years])
            beat = sum(after_tax(res[Y]["ret"], tax) > after_tax(ew[Y]["ret"], tax) for Y in years)
            L.append(f"  {nm(lv):22}{usd(b):>10}{usd(a):>10}{usd(ea):>12}{usd(a - ea):>10}"
                     f"{sharpe([res[Y]['daily'] for Y in years]):>8.2f}{ex:>10.2f}{beat:>6}/{len(years)}")
            if lv == "honest":
                verdict[name] = {"after": a, "ew_after": ea, "excess": ex, "beat": beat, "years": len(years)}
        be = break_even(run, name, tb, years, budget, tax)
        verdict[name]["break_even"] = be
        L.append(f"  break-even cost (where it stops beating equal weight after tax): "
                 + ("none: it trails equal weight even with zero slippage" if be is None else
                    f"above {be[1:]}% per side" if isinstance(be, str) else f"{be:.3f}% per side"))
    L.append("\n  HONEST COST PER SIDE BY ERA (from published research; fixed in config/sim.json before this check ran):")
    for e in rb["honest_costs"]:
        L.append(f"  {e['from']}-{e['to']}: {e['pct']:.2f}%  {e['why']}")
    L.append("  Our usual cost model charges 0.15%-0.75% per side in these years (opening fills x1.5, thin-stock multiplier "
             "on dividend-adjusted volume): roughly 2-10x the honest level for S&P 500 stocks.")

    # survivorship stress for reversal
    s = pfc["strategies"]["reversal"]
    tb, k = s["textbook"], s["textbook"]["k"]
    years = list(range(s["first_test_year"], pfc["last_research_year"] + 1))
    exits, members = missing_exits(R, sp, hidden, years)
    nq, na = sum(x[2] for v in exits.values() for x in v), sum(len(v) for v in exits.values())
    L += ["", f"2. SURVIVORSHIP STRESS TEST FOR REVERSAL ({label(tb)}), {years[0]}-{years[-1]}, BEFORE COSTS",
          f"  Members that left the index with no usable prices in our data: {na} ({nq} known bankruptcies, ticker ending "
          f"in Q). Per year: " + ", ".join(f"{Y} {len(exits[Y])}" for Y in years) + ".",
          "  Assumption (harsh on reversal): it bought every such stock in its final week. Delisting returns: -30% "
          "(Shumway 1997, NYSE stocks delisted for performance), -55% (Shumway & Warther 1999, Nasdaq), -100% (worthless).",
          "  'EVERY missing exit' is an impossible upper bound, not a realistic case: most of those members were bought "
          "out (their price jumps UP in the final weeks, so reversal wouldn't pick them) or just moved out of the index.",
          f"  {'scenario':46}{'reversal $':>11}{'EW $':>9}{'edge $':>9}{'edge change':>13}"]
    base = run.strategy("reversal", tb, years, "none")
    base_ew = run.ew(years, "none")
    b0, _ = totals(base, years, budget, tax)
    e0, _ = totals(base_ew, years, budget, tax)
    L.append(f"  {'as measured (no adjustment)':46}{usd(b0):>11}{usd(e0):>9}{usd(b0 - e0):>9}{'':>13}")
    stress = {}
    for only_bankrupt in (True, False):
        for d in rb["delisting_returns"]:
            tag = f"{'known bankruptcies' if only_bankrupt else 'EVERY missing exit (bound)'}, delisting {d:.0%}"
            record("reversal", f"{label(tb)} | survivorship {tag}", kind="robustness")
            rev = base if only_bankrupt else run.strategy("reversal", tb, years, "none", delist=d)
            ewr = base_ew if only_bankrupt else run.ew(years, "none", delist=d)
            xr, xe = stress_extra(exits, members, d, k, only_bankrupt, budget)
            b, _ = totals(rev, years, budget, tax, xr)
            e, _ = totals(ewr, years, budget, tax, xe)
            stress[(only_bankrupt, d)] = (b, e)
            L.append(f"  {tag:46}{usd(b):>11}{usd(e):>9}{usd(b - e):>9}{usd((b - e) - (b0 - e0)):>13}")

    # the combined answer: honest costs AND realistic survivorship (known bankruptcies at -30%)
    held_end = sum(m["delisted"] for m in base.values())
    L.append(f"  Stocks in our data whose prices stopped while reversal held them: {held_end} (so the effect comes only from "
             f"the missing members above).")
    L += ["", "3. REVERSAL UNDER HONEST COSTS AND REALISTIC SURVIVORSHIP (after tax, totals over the years)"]
    for only_bankrupt, d, what in ((True, -0.30, "realistic: known bankruptcies at -30%"),
                                   (False, -0.30, "harsher: every missing exit at -30%")):
        for lv in ("honest", "honest x2"):
            rev = run.strategy("reversal", tb, years, lv, delist=None if only_bankrupt else d)
            ewr = run.ew(years, lv, delist=None if only_bankrupt else d)
            xr, xe = stress_extra(exits, members, d, k, only_bankrupt, budget)
            _, a = totals(rev, years, budget, tax, xr)
            _, e = totals(ewr, years, budget, tax, xe)
            yrs = sum(after_tax(rev[Y]["ret"] + xr[Y] / budget, tax) > after_tax(ewr[Y]["ret"] + xe[Y] / budget, tax)
                      for Y in years)
            L.append(f"  {what}, costs {names[lv]:14}: reversal {usd(a)} vs equal weight {usd(e)} "
                     f"({usd(a - e)}; beat it in {yrs}/{len(years)} years)")
            if only_bankrupt and lv == "honest":
                verdict["reversal_combined"] = (a, e, yrs, len(years))
                by_year = {Y: (after_tax(rev[Y]["ret"] + xr[Y] / budget, tax)
                               - after_tax(ewr[Y]["ret"] + xe[Y] / budget, tax)) * budget for Y in years}

    crisis = sum(v for Y, v in by_year.items() if Y in (2008, 2009))
    L += ["  Edge over equal weight by year (realistic case, honest costs): "
          + ", ".join(f"{Y} {usd(v)}" for Y, v in by_year.items()) + ".",
          f"  2008-2009 alone: {usd(crisis)} of the {usd(sum(by_year.values()))}; the other {len(years) - 2} years together: "
          f"{usd(sum(by_year.values()) - crisis)}.",
          "  Caveat raised AFTER seeing these results (so not built into the fixed honest level): reversal buys the "
          "biggest weekly losers, which trade at wider spreads than the typical S&P 500 stock (Chen & Velikov 2023: "
          "anomaly portfolios hold stocks with ~4x the median spread), and 2008's spreads spiked most for exactly those "
          "stocks. The 'honest x2' rows are the fairer guess for reversal's own trades."]
    n_strat, n_rob = tradelog.count_trials(), tradelog.count_trials(kind="robustness")
    L += ["", f"4. MULTIPLE TESTING: {n_strat} strategy/setting combinations (unchanged by these checks) and {n_rob} "
              f"robustness runs recorded in pf_trials (kind 'robustness').",
          f"  The robustness runs re-score the same three textbook strategies under other assumptions; nothing is picked "
          f"among them, and the honest cost level was fixed from research before they ran, so they are not counted as "
          f"new strategies. If you did count them, the 14-year luck bar would rise from {luck_bar(n_strat, 14):.2f} to "
          f"{luck_bar(n_strat + n_rob, 14):.2f} Sharpe."]
    return "\n".join(L), verdict
