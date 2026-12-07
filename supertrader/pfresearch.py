"""Walk-forward research for the portfolio strategies, its report, and the logged final test.

WALK-FORWARD: every calendar year is its own window: a fresh $1,000 account, everything sold at the year's last
close, taxed on its own. For each test year Y two versions are reported:
  textbook      the textbook settings, the same every year (the main result; nothing was fitted)
  walk-forward  the setting (textbook or a nearby value) with the best return / max drawdown over the previous
                `decide_years` years (average after-tax return / average max drawdown), used for year Y only.
                So each year's choice only uses the past.
Research years end before the frozen test start (config "portfolio.test_start") and never include the held-out
stocks: research only gets a view() of the panel without them, like evolution's training_data.

LUCK: try N strategy/setting combinations and the best one looks good by chance. The best of N random strategies
has a Sharpe ratio of about sqrt(2 ln N) / sqrt(years) from luck alone (expected maximum of N normal draws).
Every combination ever run on research data is counted in SQLite (table pf_trials), across sessions.
"""
import json
import math
import os

import numpy as np

from . import pfdata, tradelog
from .portfolio import STRATEGIES, BuyHold, backtest, finish, view, year_windows

BENCH = {"spy": "SPY buy & hold", "ew": "equal-weight buy & hold"}


def pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.1%}"


def usd(x):
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def num(x, f="+.2f"):
    return "n/a" if x is None or not np.isfinite(x) else format(x, f)


# ---- data ---------------------------------------------------------------------------------------------------
def load(pfc, sim, pf=pfdata.PF):
    """(full panel with events, research view, held-out view). Only final-test may use the full panel."""
    P = pfdata.load_panel(pf)
    P["spy"] = int(np.flatnonzero(P["tickers"] == "SPY")[0])
    P["events"] = pfdata.load_earnings(P["dates"], P["tickers"], pf)
    finish(P)
    hidden = set(pfdata.held_out(list(pfdata.spans(pf)), sim["universe"]["holdout"], pfc["holdout_share"]))
    cut = int(np.searchsorted(P["dates"], pfc["test_start"]))
    research = [j for j, t in enumerate(P["tickers"]) if t not in hidden and t != "SPY"]
    held = [j for j, t in enumerate(P["tickers"]) if t in hidden]
    return P, view(P, cut, research), held


def variants(pfc, name):
    """[textbook settings, then each nearby value] for one strategy."""
    s = pfc["strategies"][name]
    return [dict(s["textbook"])] + [s["textbook"] | nb for nb in s["nearby"]]


def label(settings):
    return ", ".join(f"{k}={v:g}" for k, v in settings.items())


def run_years(P, name, settings, years, cfg, rails, pfc):
    """{year: metrics} for one strategy setting, one fresh account per year."""
    out = {}
    for Y, (a, b) in year_windows(P["dates"], years).items():
        if a >= 1 and b - a >= 2:
            out[Y] = backtest(P, STRATEGIES[name](**settings), a, b, cfg, rails, max_pct=pfc["max_stock_pct"])
    return out


def run_benchmarks(P, years, cfg, rails, pfc):
    """{"spy": {year: metrics}, "ew": {...}}. Equal weight holds hundreds of stocks, so it runs on
    benchmark_scale x the money (fees round up per order to the cent: at $1,000 a $2 position would mostly pay
    rounding) and is reported per $1,000. SPY runs on the real $1,000."""
    out = {}
    for key, scale in (("spy", 1), ("ew", pfc["benchmark_scale"])):
        out[key] = {Y: backtest(P, BuyHold(key == "spy"), a, b, cfg, rails, scale=scale)
                    for Y, (a, b) in year_windows(P["dates"], years).items() if a >= 1 and b - a >= 2}
    return out


# ---- numbers ------------------------------------------------------------------------------------------------
def sharpe(daily):
    """Annualized Sharpe ratio of daily returns (no risk-free rate: shortcut, it lowers every strategy and
    benchmark alike). 0 if there's no variation."""
    d = np.concatenate(daily) if daily else np.zeros(0)
    sd = d.std()
    return float(d.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0


def combine(res, years, budget, bench=None):
    """One summary line over many yearly windows (each a fresh $1,000 account)."""
    ys = [Y for Y in years if Y in res]
    g = lambda k: np.array([res[Y][k] for Y in ys])
    out = {"years": len(ys), "usd_before": float(g("ret").sum() * budget), "usd_after": float(g("after_tax").sum() * budget),
           "compounded": float(np.prod(1 + g("after_tax")) - 1), "avg_dd": float(g("max_dd").mean()),
           "worst_dd": float(g("max_dd").max()), "invested": float(g("invested").mean()),
           "trades": float(g("trades").mean()), "costs": float(g("costs").mean()),
           "sharpe": sharpe([res[Y]["daily"] for Y in ys])}
    out["ret_dd"] = float(g("after_tax").mean() / out["avg_dd"]) if out["avg_dd"] > 0 else float("nan")
    for k, b in (bench or {}).items():
        out[f"beat_{k}"] = sum(res[Y]["after_tax"] > b[Y]["after_tax"] for Y in ys if Y in b)
        out[f"excess_{k}"] = sharpe([res[Y]["daily"] - b[Y]["daily"] for Y in ys if Y in b])
    return out


def pick(results, Y, decide):
    """Index of the setting with the best average after-tax return / average max drawdown over the `decide`
    years before Y (past only). None if any of those years is missing."""
    past = range(Y - decide, Y)
    best, score = None, -math.inf
    for i, res in enumerate(results):
        if any(y not in res for y in past):
            return None
        dd = np.mean([res[y]["max_dd"] for y in past])
        s = np.mean([res[y]["after_tax"] for y in past]) / dd if dd > 0 else -math.inf
        if s > score:
            best, score = i, s
    return best


def luck_bar(n_trials, years):
    """The Sharpe the best of n_trials random strategies reaches by luck over `years` years."""
    return math.sqrt(2 * math.log(max(n_trials, 2))) / math.sqrt(years)


# ---- the research run ---------------------------------------------------------------------------------------
def research(R, cfg, rails, pfc, record=tradelog.record_trial):
    """Run every strategy setting and both benchmarks on the research view R. Returns a results dict for
    research_text. record(name, settings) logs each combination in pf_trials (the multiple-testing count)."""
    first = min(s["first_test_year"] for s in pfc["strategies"].values()) - pfc["decide_years"]
    years = list(range(first, pfc["last_research_year"] + 1))
    out = {"bench": run_benchmarks(R, years, cfg, rails, pfc), "strategies": {}}
    for name, s in pfc["strategies"].items():
        vs = variants(pfc, name)
        ys = list(range(s["first_test_year"] - pfc["decide_years"], pfc["last_research_year"] + 1))
        results = []
        for v in vs:
            record(name, label(v))
            results.append(run_years(R, name, v, ys, cfg, rails, pfc))
        tests = list(range(s["first_test_year"], pfc["last_research_year"] + 1))
        picks = {Y: pick(results, Y, pfc["decide_years"]) for Y in tests}
        wf = {Y: results[i][Y] for Y, i in picks.items() if i is not None and Y in results[i]}
        out["strategies"][name] = {"variants": vs, "results": results, "tests": tests, "picks": picks, "wf": wf}
    return out


DESCRIBE = {
    "momentum": lambda s: (f"rank by the return over the last {s['lookback_months']} months skipping the latest "
                           f"{s['skip_months']}, hold the top {s['k']}, rebalance monthly"),
    "reversal": lambda s: f"buy the {s['k']} biggest losers of the last {s['lookback_weeks']} week(s), rebalance weekly",
    "drift": lambda s: (f"after earnings, buy the top {s['top_frac']:.0%} 3-day reactions (vs SPY), hold "
                        f"{s['hold_days']} trading days, at most {s['k']} at a time (checked weekly)"),
}


def window_rows(res, bench, years, budget, wf=None, picks=None, variants=None):
    """The per-window table: every year, good or bad."""
    L = [f"  {'year':4}{'before $':>10}{'after $':>9}{'after %':>9}{'maxDD':>7}{'ret/DD':>8}{'invest':>8}{'trades':>7}"
         f"{'costs $':>8} |{'SPY $':>7}{'EW $':>7}" + (" | walk-forward pick (after $)" if wf is not None else "")]
    for Y in years:
        if Y not in res:
            continue
        m = res[Y]
        row = (f"  {Y:4}{usd(m['ret'] * budget):>10}{usd(m['after_tax'] * budget):>9}{pct(m['after_tax']):>9}"
               f"{m['max_dd']:>7.1%}{num(m['after_tax'] / m['max_dd'] if m['max_dd'] > 0 else float('nan')):>8}"
               f"{m['invested']:>8.0%}{m['trades']:>7}{m['costs']:>8.2f} |"
               f"{usd(bench['spy'][Y]['after_tax'] * budget):>7}{usd(bench['ew'][Y]['after_tax'] * budget):>7}")
        if wf is not None:
            i = picks.get(Y)
            row += (f" | {'textbook' if i == 0 else label(variants[i])} ({usd(wf[Y]['after_tax'] * budget)})"
                    if i is not None and Y in wf else " | n/a")
        L.append(row)
    return L


def summary_rows(rows, budget):
    """The combined table: name -> combine() dict."""
    L = [f"  {'':24}{'total $':>9}{'total $':>9}{'compound':>9}{'avg':>7}{'worst':>7}{'ret/':>7}{'in-':>6}"
         f"{'trades':>7}{'costs':>7}{'Sharpe':>7}{'vs EW':>7}{'beat':>6}{'beat':>5}",
         f"  {'':24}{'before':>9}{'after':>9}{'after':>9}{'maxDD':>7}{'maxDD':>7}{'DD':>7}{'vest':>6}"
         f"{'/yr':>7}{'$/yr':>7}{'':>7}{'Sharpe':>7}{'SPY':>6}{'EW':>5}"]
    for name, s in rows:
        L.append(f"  {name:24}{usd(s['usd_before']):>9}{usd(s['usd_after']):>9}{pct(s['compounded']):>9}"
                 f"{s['avg_dd']:>7.1%}{s['worst_dd']:>7.1%}{num(s['ret_dd']):>7}{s['invested']:>6.0%}"
                 f"{s['trades']:>7.0f}{s['costs']:>7.2f}{num(s['sharpe']):>7}{num(s.get('excess_ew')):>7}"
                 + (f"{s['beat_spy']:>3}/{s['years']:<2}{s['beat_ew']:>3}/{s['years']:<2}" if "beat_spy" in s else ""))
    return L


def strategy_block(name, st, bench, budget, n_trials):
    """Everything about one strategy: windows, combined summary, 2008, nearby settings, luck bar."""
    tb, years = st["variants"][0], st["tests"]
    res = st["results"][0]
    span = f"{years[0]}-{years[-1]}"
    L = [f"\n{'=' * 118}\n{name.upper()}: {DESCRIBE[name](tb)}",
         f"Textbook settings: {label(tb)}. Nearby values tried: "
         + "; ".join(label({k: v for k, v in s.items() if tb.get(k) != v}) for s in st["variants"][1:]),
         f"\nPER WINDOW (each year = a fresh ${budget:,.0f} account; $ after {''}tax unless marked):"]
    L += window_rows(res, bench, years, budget, st["wf"], st["picks"], st["variants"])
    rows = [("textbook", combine(res, years, budget, bench)),
            ("walk-forward pick", combine(st["wf"], years, budget, bench)),
            (BENCH["spy"], combine(bench["spy"], years, budget, {"ew": bench["ew"]})),
            (BENCH["ew"], combine(bench["ew"], years, budget))]
    L += [f"\nCOMBINED {span} ({len(years)} windows; totals add up each year's $1,000 account; compound = "
          f"reinvesting every year):"] + summary_rows(rows, budget)
    if 2008 in res:
        m, w, s_, e = res[2008], st["wf"].get(2008), bench["spy"][2008], bench["ew"][2008]
        f = lambda x: f"{usd(x['after_tax'] * budget)} ({pct(x['after_tax'])}, max drawdown {x['max_dd']:.0%})"
        note = "" if 2008 in years else f" (a decision year, before its first test year {years[0]}: for reference)"
        L.append(f"\n2008 (the financial crisis){note}: textbook {f(m)}"
                 + (f"; walk-forward {f(w)}" if w else "") + f"; SPY {f(s_)}; equal weight {f(e)}.")
    L.append(f"\nNEARBY SETTINGS (same {len(years)} windows; small sensitivity check, not a search):")
    L += summary_rows([("textbook" if i == 0 else label({k: v for k, v in v_.items() if tb.get(k) != v}),
                        combine(r, years, budget, bench)) for i, (v_, r) in enumerate(zip(st["variants"], st["results"]))],
                      budget)
    tb_sum = rows[0][1]
    bar = luck_bar(n_trials, len(years))
    L.append(f"\nLUCK BAR for {len(years)} years and {n_trials} combinations tried: Sharpe {bar:.2f}. Textbook Sharpe "
             f"{tb_sum['sharpe']:.2f} (equal-weight buy & hold {rows[3][1]['sharpe']:.2f}); its Sharpe on the "
             f"difference vs equal weight (the part that is the strategy, not the market) {tb_sum['excess_ew']:.2f}.")
    return L, {"sharpe": tb_sum["sharpe"], "excess_ew": tb_sum["excess_ew"], "excess_spy": tb_sum["excess_spy"],
               "bar": bar, "years": len(years), "usd_after": tb_sum["usd_after"],
               "ew_usd_after": rows[3][1]["usd_after"], "spy_usd_after": rows[2][1]["usd_after"],
               "beat_ew": tb_sum["beat_ew"], "beat_spy": tb_sum["beat_spy"],
               "costs_total": tb_sum["costs"] * len(years), "ew_costs_total": rows[3][1]["costs"] * len(years),
               "gross": tb_sum["usd_before"] + tb_sum["costs"] * len(years),
               "ew_gross": rows[3][1]["usd_before"] + rows[3][1]["costs"] * len(years)}


def coverage_text(cov, years):
    """Share of each year's S&P 500 members we have trustworthy prices for."""
    parts = [f"{Y} {cov[Y][0] / cov[Y][1]:.0%}" for Y in years if Y in cov]
    return "  " + "\n  ".join(", ".join(parts[i:i + 10]) for i in range(0, len(parts), 10))


def research_text(out, R, cov, cfg, rails, pfc, n_trials, held_count):
    budget = rails["budget"]
    L = [f"PORTFOLIO RESEARCH (walk-forward on research years only; test period from {pfc['test_start']} and "
         f"{held_count} held-out tickers stay hidden)",
         f"Universe: S&P 500 members on each decision day (past members, not today's list), minus the held-out 20%. "
         f"Daily bars; fills at the next open.",
         f"Account: ${budget:,.0f}, fractional shares, {rails['cash_buffer_pct']}% cash buffer, at most "
         f"{pfc['max_stock_pct']}% per stock, k >= {pfc['min_holdings']} holdings, orders >= ${rails['min_order_usd']}, "
         f"T+1 settlement {'ON' if cfg['account']['cash_settlement'] else 'OFF'}, slippage >= "
         f"{cfg['slippage']['base_pct']}%/side (wider at the open and for thin stocks), SEC/TAF/CAT fees, "
         f"{cfg['account']['tax_rate']:.0%} tax on each year's profit.",
         f"Benchmarks get the same costs, buffer, settlement and taxes. {BENCH['ew'].capitalize()} buys every member "
         f"at the year's first open and holds; it runs on {pfc['benchmark_scale']}x the money (fee rounding) and is "
         f"shown per $1,000.",
         "Sharpe = annualized return / volatility of daily returns (no risk-free rate). 'vs EW Sharpe' = Sharpe of the "
         "daily difference vs equal weight."]
    verdicts = {}
    for name, st in out["strategies"].items():
        block, verdicts[name] = strategy_block(name, st, out["bench"], budget, n_trials)
        L += block
    L.append(f"\n{'=' * 118}\nDATA COVERAGE: share of each year's S&P 500 members with trustworthy Yahoo prices "
             f"(the rest are mostly companies that went bankrupt, were bought, or changed ticker):")
    L.append(coverage_text(cov, range(1996, pfc["last_research_year"] + 1)))
    L.append(f"\nWARNING (survivorship bias): the missing members above are mostly the worst outcomes (bankruptcies "
             f"at -100% are exactly what Yahoo drops), so every result here is too good. 'Buy the losers' (reversal) "
             f"is flattered most: its biggest losers were sometimes about to go to zero, and those are missing. Drift only "
             f"has earnings dates for companies SEC still lists under the same ticker, which is worse. Comparing with "
             f"equal-weight buy & hold of the SAME stocks cancels part of this, not all.")
    L.append(f"\nWARNING (luck): {n_trials} strategy/setting combinations have been tried on research data so far "
             f"(SQLite table pf_trials, every session counts). Try that many and the best looks good by chance: like "
             f"{n_trials} people each flipping a coin for years, one of them will look like a genius. The luck bar is the "
             f"Sharpe the best of {n_trials} random strategies reaches by chance alone.")
    L.append("\nVERDICT (research years only; test period and held-out stocks unseen):")
    for name, v in verdicts.items():
        clears = v["excess_ew"] >= v["bar"]
        L.append(f"  {name:9} Sharpe {v['sharpe']:.2f}, vs equal weight {v['excess_ew']:+.2f}, luck bar {v['bar']:.2f} "
                 f"({v['years']} years): {'CLEARS the bar' if clears else 'does not clear the bar'} on its edge over "
                 f"equal weight.\n{'':12}{usd(v['usd_after'])} after tax in total vs equal weight {usd(v['ew_usd_after'])} "
                 f"and SPY {usd(v['spy_usd_after'])}; beat equal weight in {v['beat_ew']}/{v['years']} years.\n"
                 f"{'':12}Costs ${v['costs_total']:,.0f} in total (equal weight ${v['ew_costs_total']:,.0f}). Before costs "
                 f"and tax it would have made about {usd(v['gross'])} (equal weight {usd(v['ew_gross'])}): "
                 + ("costs are what sink it." if v["gross"] > v["ew_gross"] else "it trails even before costs."))
    return "\n".join(L), verdicts


# ---- final test (logged peek) -------------------------------------------------------------------------------
def final_test_text(P, held, name, settings, cfg, rails, pfc, peek, peek_this):
    """The strategy on the hidden test period (research stocks) and on the held-out stocks (research years and test
    period). Returns (text, scores for the peek log)."""
    budget, cut = rails["budget"], int(np.searchsorted(P["dates"], pfc["test_start"]))
    research_cols = [j for j in range(len(P["tickers"])) if j not in set(held) and j != P["spy"]]
    end_year = int(P["dates"][-1][:4])
    test_years = list(range(int(pfc["test_start"][:4]), end_year + 1))

    def windows_from_cut(V):
        w = year_windows(V["dates"], test_years)
        y0 = test_years[0]
        if y0 in w:
            w[y0] = (max(w[y0][0], cut), w[y0][1])
        return w

    def run(V, years, cut_first):
        win = windows_from_cut(V) if cut_first else year_windows(V["dates"], years)
        res, bench = {}, {"spy": {}, "ew": {}}
        for Y, (a, b) in win.items():
            if a >= 1 and b - a >= 2:
                res[Y] = backtest(V, STRATEGIES[name](**settings), a, b, cfg, rails, max_pct=pfc["max_stock_pct"])
                bench["spy"][Y] = backtest(V, BuyHold(True), a, b, cfg, rails)
                bench["ew"][Y] = backtest(V, BuyHold(False), a, b, cfg, rails, scale=pfc["benchmark_scale"])
        return res, bench, sorted(res)

    parts = [("TEST PERIOD, research stocks", view(P, len(P["dates"]), research_cols), test_years, True),
             ("HELD-OUT STOCKS, research years", view(P, cut, held), list(range(2002, pfc["last_research_year"] + 1)), False),
             ("HELD-OUT STOCKS, test period", view(P, len(P["dates"]), held), test_years, True)]
    L = [f"PORTFOLIO FINAL TEST: {name} ({label(settings)}): {DESCRIBE[name](settings)}",
         f"Peek #{peek} overall, #{peek_this} at this strategy/setting (log: table evo_final_tests).",
         f"Test period starts {pfc['test_start']} (the first window is partial). Each window = a fresh ${budget:,.0f} "
         f"account, after tax."]
    scores = {}
    for title, V, years, cut_first in parts:
        res, bench, ys = run(V, years, cut_first)
        L += [f"\n{title}:"] + window_rows(res, bench, ys, budget)
        s = combine(res, ys, budget, bench)
        L += summary_rows([("strategy", s), (BENCH["spy"], combine(bench["spy"], ys, budget, {"ew": bench["ew"]})),
                           (BENCH["ew"], combine(bench["ew"], ys, budget))], budget)
        scores[title] = s
    t, h = scores[parts[0][0]], scores[parts[2][0]]
    L.append(f"\nWARNING (luck): this is peek #{peek}. Test and held-out results stay honest only while you rarely "
             f"peek and never pick or tweak a strategy because of them.")
    return "\n".join(L), {"test_fitness": t["sharpe"], "holdout_fitness": h["sharpe"],
                          "test_after_tax": t["usd_after"] / budget / max(t["years"], 1),
                          "holdout_after_tax": h["usd_after"] / budget / max(h["years"], 1)}
