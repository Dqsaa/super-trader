"""Command line:  python -m supertrader download | backtest | bench | evolve | resume | show-champion | sensitivity |
compare | final-test | pf-download | pf-research | pf-robustness | pf-final-test | trend-download | trend | trend-final-test | insider-download | insider (add -h to any for help)."""
import argparse
import datetime
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from . import agree, data, evolve, ga, pfdata, pfresearch, tradelog
from .backtest import evaluate, exposure, run_backtest, split_points, summarize
from .rails import load_rails
from .strategies import STRATEGIES, check_params, describe, random_params

SIM = os.path.join("config", "sim.json")
RUNS = os.path.join("data", "runs")
WARNING = ("WARNING (survivorship bias): the basket is stocks that still trade today. Companies that went "
           "bankrupt or were\ndelisted can't be included, so results look better than reality. The "
           "'laggards' in the basket were also\npicked with hindsight (we already knew they did badly), "
           "which is its own bias. Past results don't predict future ones.")


def load_sim():
    with open(SIM, encoding="utf-8") as fh:
        return json.load(fh)


def universe(sim):
    u = sim["universe"]
    return u["etfs"] + u["large_caps"] + u["laggards_picked_with_hindsight"]


def load_data(tickers, interval):
    try:
        return {t: data.load(t, interval) for t in tickers}, data.load("SPY", interval)["time"]
    except FileNotFoundError as e:
        raise SystemExit(f"No cached data ({e.filename}). Run: python -m supertrader download")


def parse_params(text):
    """'fast=10,slow=50' -> {'fast': 10.0, 'slow': 50.0}"""
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def pct(x):
    return f"{x:+.1%}"


def usd(x):
    return f"{'-' if x < 0 else '+'}${abs(x):,.2f}"


def scale_note(rails):
    budget = rails["budget"]
    return (f"\nHow this scales: your loss rails are % of the budget ({rails['max_loss_per_trade_usd'] / budget:.0%} a "
            f"trade, {rails['max_daily_loss_usd'] / budget:.0%} a day; config/sim.json), so with fractional\nshares "
            f"the % carries over to a bigger account: on $10,000, multiply the $ by about 10. Not exact: fees round "
            f"to the cent,\nand max_order_usd (${rails['max_order_usd']:,.0f}) starts to cap positions above a "
            f"${rails['max_order_usd'] / rails['max_position_pct'] * 100:,.0f} budget.")


EXPO_HEAD = f"{'in market':>10}{'invested':>9}{'per $ invested':>15}{'return/maxDD':>13}"
EXPO_NOTE = ("Exposure: in market = share of bars that closed holding a position; invested = average share of the "
             "account in the\nmarket (0% while out); per $ invested = return / invested; return/maxDD = return / max "
             "drawdown. After tax, averages\nover the accounts first. These compare bots that sit in cash with buy & "
             "hold more fairly than raw returns do.")


def expo(e):
    """One row under EXPO_HEAD, from backtest.exposure()'s "bot" or "bh" part (n/a when nothing was invested)."""
    na = lambda x, f: "n/a" if np.isnan(x) else f(x)
    return (f"{e['in_market']:>10.0%}{e['invested']:>9.0%}{na(e['per_dollar'], pct):>15}"
            f"{na(e['ret_dd'], lambda x: format(x, '+.2f')):>13}")


def report_text(rows, strategy, params, interval, sim, rails, peek=False):
    """The Part 1 backtest report. Without peek, rows hold the train period only (see evaluate)."""
    acct, budget = sim["account"], rails["budget"]
    on = lambda k: "ON" if acct[k] else "OFF"
    L = [f"\n{strategy} on {interval} bars: " + " ".join(f"{k}={v:g}" for k, v in params.items()),
         f"Costs: slippage >= {sim['slippage']['base_pct']}%/side (wider for thin stocks and the first/last hour); "
         f"SEC/TAF/CAT fees (checked {sim['fees']['_checked_on']}).\n"
         f"Fractional shares: {on('fractional_shares')}. Cash account T+1 settlement: {on('cash_settlement')}. "
         f"flat_by: {on('flat_by_enabled')}. Tax on profits: {acct['tax_rate']:.0%}.\n"
         f"Each stock trades in its own ${budget:,.0f} paper account. $ = average result per account. "
         f"Buy & hold (B&H) gets the same costs, share rules and taxes.\n{EXPO_NOTE}"]
    for g, s in summarize(rows).items():
        L.append(f"\n{g.upper():8} {s['start'][:10]}..{s['end'][:10]}  {s['tickers']} stocks, {s['trades']} trades, "
                 f"win rate {s['win_rate']:.0%}, avg max drawdown {s['max_drawdown']:.1%}")
        L.append(f"{'':16}{'before tax':>19}{'after ' + format(acct['tax_rate'], '.0%') + ' tax':>21}")
        for label, before, after in (("bot", s["total_return"], s["after_tax_return"]),
                                     ("buy & hold", s["bh_return"], s["bh_after_tax_return"]),
                                     ("bot - B&H", s["vs_bh"], s["vs_bh_after_tax"])):
            L.append(f"  {label:14}{pct(before):>8}{usd(before * budget):>11}{pct(after):>10}{usd(after * budget):>11}")
        L.append(f"  {'exposure':14}{EXPO_HEAD}")
        L += [f"    {label:12}{expo(s['exposure'][who])}" for label, who in (("bot", "bot"), ("buy & hold", "bh"))]
        L.append(f"  costs paid ${s['costs_paid'] / s['tickers']:,.2f} per account; "
                 f"beat B&H after tax on {s['beat_bh']}/{s['tickers']} stocks")
        if s["blocked"]:
            L.append("  entries blocked by rails: " + ", ".join(f"{k} {v}" for k, v in sorted(s["blocked"].items())))
        if s["gap_overshoots"] or s["slippage_overshoots"]:
            L.append(f"  lost more than the ${rails['max_loss_per_trade_usd']:g} max loss: {s['gap_overshoots']} trades "
                     f"when the price gapped past the stop, {s['slippage_overshoots']} by cents\n  (exit slippage wider "
                     f"than estimated at entry: the stock's volume fell). Worst single trade: {usd(s['worst_trade'])}")
    table = [r for r in rows if r["group"] != "train"] if peek else rows
    L.append(f"\nPer stock, {'newest period (test + holdout)' if peek else 'train period'}, on ${budget:,.0f}:\n"
             f"{'':8}{'bot':>8}{'$':>10}{'after tax':>11}{'| B&H':>9}{'after tax':>11}{'| maxDD':>8}{'trades':>7}"
             f"{'win%':>6}{'in mkt':>8}")
    for r in sorted(table, key=lambda r: -r["vs_bh_after_tax"]):
        tag = " (holdout)" if r["group"] == "holdout" else ""
        L.append(f"{r['ticker']:8}{pct(r['total_return']):>8}{usd(r['total_return'] * budget):>10}"
                 f"{usd(r['after_tax_return'] * budget):>11}{pct(r['bh_return']):>9}"
                 f"{usd(r['bh_after_tax_return'] * budget):>11}{r['max_drawdown']:>8.1%}{r['trades']:>7}"
                 f"{r['win_rate']:>6.0%}{r['time_in_market']:>8.0%}{tag}")
    if not peek:
        L.append("\nThe test period and the held-out stocks are hidden. --peek shows them, and every peek is logged like "
                 "final-test\n(they stay honest only while you rarely look; never pick genes by them).")
    L += [scale_note(rails), "\n" + WARNING]
    return "\n".join(L)


def peek_scores(test, holdout, sim):
    """What one peek logs: fitness and average after-tax return on the test rows and on the holdout rows."""
    fit, tax = sim["evolution"]["fitness"], sim["account"]["tax_rate"]
    f = lambda rows: ga.fitness(rows, fit, tax) if rows else 0.0
    m = lambda rows: float(np.mean([x["after_tax_return"] for x in rows])) if rows else 0.0
    return {"test_fitness": f(test), "holdout_fitness": f(holdout), "test_after_tax": m(test),
            "holdout_after_tax": m(holdout)}


def cmd_download(a, sim):
    data.download(a.tickers or universe(sim))
    print("\n" + WARNING)


def cmd_backtest(a, sim):
    rails = load_rails(sim["rails_pct_of_budget"])
    params = check_params(a.strategy, parse_params(a.params))
    bars, ref = load_data(a.tickers or universe(sim), a.interval)
    rows = evaluate(bars, ref, a.strategy, params, sim, rails, set(sim["universe"]["holdout"]), sim["train_frac"],
                    a.peek)
    text = report_text(rows, a.strategy, params, a.interval, sim, rails, a.peek)
    if a.peek:
        total, this = tradelog.count_final_tests("backtest", tradelog.DB)
        text = (f"PEEK #{total + 1} overall (#{this + 1} with the backtest command): this report shows the test period "
                f"and the held-out\nstocks. Logged in {tradelog.DB} (table evo_final_tests), like final-test.\n" + text)
        scores = peek_scores([r for r in rows if r["group"] == "test"], [r for r in rows if r["group"] == "holdout"],
                             evolve.with_window(sim, evolve.cut_times(ref, sim)))      # the same fitness as evolution
        tradelog.log_final_test("backtest", {"strategy": a.strategy, "params": params}, evolve.VERSION, scores, text,
                                tradelog.DB)
    print(text)
    if not a.no_log:
        n = tradelog.save(rows, a.strategy, params, a.interval)
        print(f"\nSaved {len(rows)} runs and {n} trades to {tradelog.DB}")


# ---- benchmark: worker processes load the cache once, then run many backtests ----------------------------
_W = {}


def _init(tickers, interval, sim, rails):
    """Runs once in each worker process (Windows 'spawn' starts them fresh, so everything is passed in)."""
    bars, ref = load_data(tickers, interval)
    _W.update(bars=bars, ref=ref, sim=sim, rails=rails)


def _job(genome):
    """One fitness evaluation: a genome backtested on the train period of every train stock."""
    strategy, params = genome
    n = 0
    for bars in _W["bars"].values():
        a, cut, _ = split_points(bars["time"], _W["ref"], _W["sim"]["train_frac"])
        if cut - a >= 2:          # a stock listed after the cut has no train period
            run_backtest(bars, strategy, params, _W["sim"], _W["rails"], a, cut)
            n += 1
    return n


def cmd_bench(a, sim):
    rails = load_rails(sim["rails_pct_of_budget"])
    tickers = [t for t in universe(sim) if t not in set(sim["universe"]["holdout"])]
    rng = np.random.default_rng(0)
    names = list(STRATEGIES)
    genomes = [(n, random_params(n, rng)) for n in names * (a.genomes // len(names))]

    _init(tickers, a.interval, sim, rails)
    bars_per = int(np.mean([split_points(b["time"], _W["ref"], sim["train_frac"])[1] for b in _W["bars"].values()]))
    t0 = time.perf_counter()
    single = sum(_job(g) for g in genomes[:a.genomes // 4])
    t_single = time.perf_counter() - t0

    procs = a.processes or os.cpu_count()
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(tickers, a.interval, sim, rails)) as pool:
        pool.map(_job, genomes[:procs])              # warm-up: wait until every worker has loaded the data
        t0 = time.perf_counter()
        multi = sum(pool.imap_unordered(_job, genomes))
        t_multi = time.perf_counter() - t0

    print(f"Benchmark: {a.interval} bars, {len(tickers)} train stocks, ~{bars_per} bars each, random genomes of {names}")
    print(f"  1 process : {single / t_single:8.0f} backtests/s  ({single} in {t_single:.1f}s)")
    print(f"  {procs} processes: {multi / t_multi:7.0f} backtests/s  ({multi} in {t_multi:.1f}s)"
          f"  = {len(genomes) / t_multi:.1f} genomes/s, each scored on every train stock")


# ---- evolution (Part 2) ----------------------------------------------------------------------------------
BARS = {"hourly": "1h", "daily": "1d"}


def genes_text(params):
    return ", ".join(f"{k}={v:g}" for k, v in params.items())


def rr(x):
    """An expectancy in R, e.g. +0.052R."""
    return f"{x:+.3f}R"


def _header(state, why=None, bot=None):
    """Who the bot is (the run's champion, or a consensus bot from compare), in plain English, plus the basics."""
    champ, budget, c = bot or state["champion"], state["rails"]["budget"], state["cuts"]
    sp, took = champ["strategy"], state["elapsed"] / 60
    bars = "hourly" if state["interval"] == "1h" else "daily"
    if "cluster" in champ:
        who = [f"CONSENSUS BOT {champ['cluster']} of batch {state['group']} ({bars} bars): the median genes of the "
               f"champions of seeds {', '.join(map(str, champ['seeds']))}.",
               f"The batch scored {champ['evals']:,} bots on training data. Scored with {evolve.fitness_label(state)}."]
    else:
        who = [f"EVOLUTION RUN {state['run_id']} ({bars} bars, seed {state['seed']}): {state['gen']} generations in "
               f"{f'{took:.0f} min' if took < 90 else f'{took / 60:.1f} h'}" + (f", stopped because {why}" if why else ""),
               f"{state['evals']:,} bots scored on training data, {state['val_evals']:,} validation exams. "
               f"Scored with {evolve.fitness_label(state)}.",
               f"\nCHAMPION: a {sp} bot from generation {champ['gen']} (the best validation score of the run, "
               f"not simply the last generation)"]
    return who + [
            describe(sp, champ["params"], state["interval"]),
            f"Genes: {genes_text(champ['params'])}",
            f"Untuned default {sp} genes, for comparison: {genes_text(check_params(sp, {}))}",
            f"\nPeriods: train {c['start'][:10]}..{c['val'][:10]}, validation ..{c['test'][:10]}. Money = average per "
            f"${budget:,.0f} account (each stock trades in its own account), after all costs."]


def results_tables(state, ch, de, periods):
    """Signal quality in R (what evolution optimizes) and money per account: champion vs default genes vs B&H."""
    sim, budget = state["sim"], state["rails"]["budget"]
    fit, tax = sim["evolution"]["fitness"], sim["account"]["tax_rate"]
    avg = lambda rows, k: float(np.mean([x[k] for x in rows])) if rows else float("nan")
    L = [f"\nSIGNAL QUALITY{'stocks':>8}{'fitness: champion':>19}{'default':>9}{'trades/stock':>14}"
         f"{'win rate':>10}{'avg position':>14}"]
    for p in periods:
        if ch[p]:
            n = sum(x["trades"] for x in ch[p])
            wins = sum(x["win_rate"] * x["trades"] for x in ch[p])
            L.append(f"  {p:12}{len(ch[p]):>8}{rr(ga.fitness(ch[p], fit, tax)):>19}{rr(ga.fitness(de[p], fit, tax)):>9}"
                     f"{n / len(ch[p]):>14.1f}{(wins / n if n else 0):>10.0%}"
                     f"{'$' + format(avg(ch[p], 'avg_position'), ',.0f'):>14}")
    cap = fit.get("r_cap")
    L.append(f"  fitness = the typical (median) stock's average profit per trade, in units of the money that trade "
             f"risked (R),\n  after costs and {tax:.0%} tax"
             + (f", each trade counted at most +{cap:g}R" if cap is not None else "")
             + f", minus a penalty of up to {fit['few_trades_penalty']:g}R under {fit['min_trades']} trades"
             + (f"\n  per {fit['min_trades_days']} days (the training window; shorter windows need proportionally fewer)"
                if fit.get("min_trades_days") else "")
             + ".\n  +0.10R = the average trade earned 10% of what it risked.")
    for label, k, bk in (("MONEY, BEFORE TAX", "total_return", "bh_return"),
                         (f"MONEY, AFTER {tax:.0%} TAX", "after_tax_return", "bh_after_tax_return")):
        L.append(f"\n{label:20}{'champion':>21}{'default genes':>21}{'buy & hold':>21}")
        for p in periods:
            vals = (avg(ch[p], k), avg(de[p], k), avg(ch[p], bk))
            L.append(f"  {p:18}" + "".join(f"{pct(x):>9}{usd(x * budget):>12}" for x in vals))
    L.append(f"\nEXPOSURE{'':16}{EXPO_HEAD}")
    for p in periods:
        if ch[p]:
            e = exposure(ch[p])
            L += [f"  {p:12}{'champion':10}{expo(e['bot'])}", f"  {'':12}{'buy & hold':10}{expo(e['bh'])}"]
    L.append(EXPO_NOTE)
    return L


def run_summary(state, train, why):
    """End-of-run report from TRAINING data only (train + validation). Test and holdout stay hidden."""
    sp, params = state["champion"]["strategy"], state["champion"]["params"]
    bars = {s: d["bars"] for s, d in train.items()}
    ch = evolve.period_rows(state, bars, sp, params, evolve.TRAIN_VAL)
    de = evolve.period_rows(state, bars, sp, check_params(sp, {}), evolve.TRAIN_VAL)
    return "\n".join(_header(state, why) + results_tables(state, ch, de, evolve.TRAIN_VAL) + [
        f"\nBoth scores are optimistic: evolution fitted the training period, and validation picked this bot out of "
        f"{state['val_evals']:,} exams.\nTest and held-out scores are hidden on purpose. To peek (every peek is "
        f"logged): python -m supertrader final-test {state['run_id']}"])


def final_test_report(state, bars, peek, peek_run, bot=None):
    """A bot (default: the run's champion; or a consensus bot from compare) on all four periods, test and holdout
    included. Returns (text, scores for the peek log)."""
    bot = bot or state["champion"]
    sp, params, consensus = bot["strategy"], bot["params"], "cluster" in bot
    ch = evolve.period_rows(state, bars, sp, params)
    de = evolve.period_rows(state, bars, sp, check_params(sp, {}))
    end = max(str(b["time"][-1]) for b in bars.values())
    months = (datetime.date.fromisoformat(end[:10]) - datetime.date.fromisoformat(state["cuts"]["test"][:10])).days / 30.4
    m = lambda rows, k="after_tax_return": float(np.mean([x[k] for x in rows])) if rows else 0.0
    scores = peek_scores(ch["test"], ch["holdout"], state["sim"])
    L = _header(state, bot=bot) + [
        f"Test ..{end[:10]} (~{months:.0f} months); holdout = {len(ch['holdout'])} held-out stocks over the test dates.",
        f"\nFINAL TEST: peek #{peek} overall, #{peek_run} at this {'bot' if consensus else 'run'} "
        f"(log: table evo_final_tests)."]
    if not consensus and not evolve.stop_reason(state):
        L.append("Note: this run hasn't finished, so its champion may still change.")
    L += results_tables(state, ch, de, evolve.PERIODS)
    t, h = scores["test_fitness"], scores["holdout_fitness"]
    if t > 0 and h > 0:
        what = (f"test and holdout both show a positive expectancy after costs and tax. Encouraging, but it's one\n"
                f"~{months:.0f}-month stretch, a small sample: paper-trade it before trusting it.")
    elif t > 0 or h > 0:
        what = "mixed: one of test and holdout is positive, the other isn't. Luck produces that as often as skill."
    else:
        what = ("test and holdout are both negative: what it learned in training didn't carry over to new data.\n"
                "That's what luck or memorizing looks like: don't trust this bot.")
    L += ["", f"WARNING (luck): {'this batch' if consensus else 'this run'} scored {bot.get('evals', state['evals']):,} "
              f"bots. Try that many and some look great on old data "
              f"by pure chance,\nlike flipping thousands of coins: a few land heads ten times in a row. Train and "
              f"validation helped PICK this bot,\nso its scores there are inflated. Test and holdout are honest only "
              f"while you rarely peek: every peek that changes\nwhat you do next (tweaking settings, choosing among "
              f"runs) leaks them into your choices. This is peek #{peek}.",
          f"WHAT THE HONEST SCORES SAY: {what}\nAfter tax, per ${state['rails']['budget']:,.0f}: test "
          f"{usd(scores['test_after_tax'] * state['rails']['budget'])} (default genes "
          f"{usd(m(de['test']) * state['rails']['budget'])}, buy & hold "
          f"{usd(m(ch['test'], 'bh_after_tax_return') * state['rails']['budget'])}); bots under a 1% risk rail hold "
          f"small\npositions, so they lag buy & hold in rising markets by design.", "", WARNING]
    return "\n".join(L), scores


def sensitivities(states, train, processes=1):
    """Gene sensitivity of each run's champion (see agree.py), every nudged bot scored in one go."""
    fixed = states[0]["sim"]["evolution"].get("fixed_genes")
    jobs = []                                   # (champion index, gene or None for the champion itself, step, bot)
    for i, s in enumerate(states):
        sp, params = s["champion"]["strategy"], s["champion"]["params"]
        jobs.append((i, None, None, {"strategy": sp, "params": params}))
        jobs += [(i, g, step, {"strategy": sp, "params": p}) for g, step, p in agree.nudges(sp, params, fixed)]
    evolve.score_bots(states[0], [j[3] for j in jobs], train, processes)
    return [agree.sensitivity(next(b for k, g, _, b in jobs if k == i and g is None),
                              [(g, step, b) for k, g, step, b in jobs if k == i and g is not None])
            for i in range(len(states))]


def sensitivity_text(state, sens):
    """One champion's gene sensitivity as a table (training + validation only)."""
    ch = state["champion"]
    L = [f"GENE SENSITIVITY of run {state['run_id']}'s champion ({ch['strategy']}), training + validation only, "
         f"{evolve.fitness_label(state)}",
         f"Fitness: training {rr(sens['fitness'])}, validation {rr(sens['val'])}. Each column moves ONE gene by a share "
         f"of its range;\nthe rows show its new value and how much fitness changed (R). A gene matters if a move "
         f"changes training fitness\nby at least {agree.MATTERS}R. 'edge' = the gene is already at the end of its range.",
         f"\n{'gene':16}{'value':>9}       " + "".join(f"{s:>+10.0%}" for s in agree.STEPS) + f"{'biggest':>10}  matters?"]
    for g, d in sens["genes"].items():
        yes = "yes" if d["biggest"] >= agree.MATTERS else "no"
        if "flip" in d["steps"]:
            new, dt, dv = d["steps"]["flip"]
            L.append(f"{g:16}{d['value']:>9g}   flip to {new:g}: training {dt:+.3f}, validation {dv:+.3f}"
                     f"{'':>4}{d['biggest']:>10.3f}  {yes}")
            continue
        row = lambda k, f: "".join(f"{f(d['steps'][s][k]):>10}" if s in d["steps"] else f"{'edge':>10}"
                                   for s in agree.STEPS)
        L += [f"{g:16}{d['value']:>9.4g}   to  " + row(0, lambda x: format(x, ".4g")),
              f"{'':25}train" + row(1, lambda x: format(x, "+.3f")) + f"{d['biggest']:>10.3f}  {yes}",
              f"{'':25}val  " + row(2, lambda x: format(x, "+.3f"))]
    return "\n".join(L)


def compare_seeds(states, train, processes=1):
    """Do the champions of runs with different seeds agree? If evolution keeps finding the same idea from
    different random starts, that's a good sign (not proof). If each seed finds a different 'best' bot, each
    one is probably fitted to noise. Training + validation only. Returns (report text, {cluster letter: consensus
    bot}) for clusters of 2+ champions."""
    if len({s["version"] for s in states}) > 1:
        raise SystemExit("These runs use different fitness versions, so their scores can't be compared: "
                         + ", ".join(f"{s['run_id']} v{s['version']}" for s in states))
    ch = [s["champion"] for s in states]
    sim, budget = states[0]["sim"], states[0]["rails"]["budget"]
    fixed, tax = sim["evolution"].get("fixed_genes") or {}, sim["account"]["tax_rate"]
    bars = {s: d["bars"] for s, d in train.items()}
    show = lambda p: genes_text({g: v for g, v in p.items() if g not in fixed})

    def money(sp, params):
        """Validation, after tax, average per account: (bot, buy & hold over the same period and stocks, exposure)."""
        rows = evolve.period_rows(states[0], bars, sp, params, ("validation",))["validation"]
        return (*(float(np.mean([r[k] for r in rows])) for k in ("after_tax_return", "bh_after_tax_return")),
                exposure(rows))

    sens = sensitivities(states, train, processes)
    count = Counter(c["strategy"] for c in ch)
    effects = {sp: agree.gene_effects([s for s, c in zip(sens, ch) if c["strategy"] == sp]) for sp in count}
    important = {sp: {g for g, x in e.items() if x >= agree.MATTERS} for sp, e in effects.items()}
    groups = agree.clusters(ch, important)
    vals = [c["val"] for c in ch]
    odd = agree.score_outliers(vals)
    alone = {g[0] for g in groups if len(g) == 1} if len(groups[0]) >= 2 else set()
    letter = {i: chr(65 + k) for k, g in enumerate(groups) for i in g}
    cash = [money(c["strategy"], c["params"]) for c in ch]

    L = [f"SEEDS COMPARISON ({len(states)} runs, {'hourly' if states[0]['interval'] == '1h' else 'daily'} bars, "
         f"training + validation only, {evolve.fitness_label(states[0])})",
         f"Validation money = average per ${budget:,.0f} account after {tax:.0%} tax. Buy & hold over the same "
         f"validation period and stocks: {pct(cash[0][1])} ({usd(cash[0][1] * budget)}).",
         f"{EXPO_NOTE}\nBuy & hold's exposure over that period:{EXPO_HEAD}\n{'':39}{expo(cash[0][2]['bh'])}",
         f"\n{'':38}{'validation after tax':>31}",
         f"{'seed':>6}{'gens':>6}  {'champion':10}{'train':>9}{'val':>9}{'bot %':>9}{'bot $':>11}{'vs B&H $':>11}"
         f"{EXPO_HEAD}  cluster  genes"]
    for i, (s, c) in enumerate(zip(states, ch)):
        bot, bh, e = cash[i]
        L.append(f"{s['seed']:>6}{s['gen']:>6}  {c['strategy']:10}{rr(c['fitness']):>9}{rr(c['val']):>9}"
                 f"{pct(bot):>9}{usd(bot * budget):>11}{usd((bot - bh) * budget):>11}{expo(e['bot'])}  "
                 f"{letter[i] + ('*' if i in odd | alone else ''):7}  {show(c['params'])}")
    if odd | alone:
        L.append("  * = outlier (see below)")

    L.append(f"\nWHICH GENES MATTER: the biggest change in training fitness when one gene of a champion moves by up to "
             f"{max(agree.STEPS):.0%} of its range\n(median over that species' champions; at least {agree.MATTERS}R = "
             f"matters; the others are ignored when grouping). Details: python -m supertrader sensitivity <run>")
    for sp, n in count.most_common():
        e = sorted(effects[sp].items(), key=lambda kv: -kv[1])
        fmt = lambda gs: ", ".join(f"{g} {x:.2f}R" for g, x in gs) or "none"
        L.append(f"  {sp} ({n} champion{'s' * (n > 1)}): matter: {fmt([x for x in e if x[0] in important[sp]])}"
                 f" | ignored: {fmt([x for x in e if x[0] not in important[sp]])}")

    L.append(f"\nCLUSTERS: champions of one species whose genes that matter all lie within {agree.GENE_TOL:.0%} of "
             f"each gene's range of each other.\nConsensus bot = the median of each gene over the cluster.")
    cons = [{"strategy": ch[g[0]]["strategy"], "params": agree.consensus(ch[g[0]]["strategy"], [ch[i]["params"] for i in g])}
            for g in groups if len(g) > 1]
    evolve.score_bots(states[0], cons, train)
    saved = {}
    for k, g in enumerate(groups):
        v = sorted(vals[i] for i in g)
        L.append(f"  {letter[g[0]]}  {len(g)} {ch[g[0]]['strategy']} (seed{'s' * (len(g) > 1)} "
                 f"{', '.join(str(states[i]['seed']) for i in g)}): validation {rr(v[0])}"
                 + (f" to {rr(v[-1])}" if len(g) > 1 else ""))
        if len(g) > 1:
            b = cons.pop(0)
            bot, bh, e = money(b["strategy"], b["params"])
            saved[letter[g[0]]] = b | {"cluster": letter[g[0]], "seeds": [states[i]["seed"] for i in g],
                                       "runs": [states[i]["run_id"] for i in g]}
            L += [f"     consensus bot: {show(b['params'])}",
                  f"     consensus scores: training {rr(b['fitness'])}, validation {rr(b['val'])}; validation after tax "
                  f"{pct(bot)} ({usd(bot * budget)}, vs buy & hold {usd((bot - bh) * budget)})",
                  f"     validation exposure:{EXPO_HEAD}\n{'':25}{expo(e['bot'])}",
                  f"     final-test it (a logged peek): python -m supertrader final-test {states[0]['run_id']} "
                  f"--consensus {letter[g[0]]}"]

    top = count.most_common(1)[0][0]
    core = [c["params"] for i, c in enumerate(ch) if c["strategy"] == top and i not in odd | alone]
    spec = STRATEGIES[top]["genes"]
    gap = {g: (max(p[g] for p in core) - min(p[g] for p in core)) / (spec[g][2] - spec[g][1])
           for g in spec if g in important[top]}
    if len(core) > 1:
        fmt = lambda ok: ", ".join(f"{g} {x:.1%}" for g, x in gap.items() if (x <= agree.GENE_TOL) == ok) or "none"
        L.append(f"Across the {len(core)} {top} champions (outliers left out), spread of each gene that matters "
                 f"(max - min, % of its range):\n  agree (<= {agree.GENE_TOL:.0%}): {fmt(True)}\n  disagree: {fmt(False)}")

    notes = [f"seed {states[i]['seed']}: " + " and ".join(filter(None, [
        "alone in its cluster" if i in alone else "",
        f"validation {rr(vals[i])} is far from the median {rr(float(np.median(vals)))}" if i in odd else ""]))
        for i in sorted(odd | alone)]
    if notes:
        L.append("\nOUTLIERS (flagged, not allowed to flip the verdict; a suspiciously high score deserves an audit "
                 "before any trust):\n  " + "\n  ".join(notes))
    main, why = groups[0], agree.verdict(groups, vals, odd)
    k, n = len(main), len(ch)
    L.append({"agree": f"VERDICT: the champions agree: {k} of {n} fall in cluster {letter[main[0]]} (same species, "
                       f"similar genes that matter, similar validation\nscores). Evolution keeps finding the same idea "
                       f"from different random starts. A good sign, not proof.",
              "partly": f"VERDICT: partly agree: {k} of {n} share the genes that matter (cluster {letter[main[0]]}), but "
                        f"their validation scores differ\n(the middle half spans more than {agree.VAL_TOL}R).",
              "split": f"VERDICT: split: the champions form {sum(len(g) > 1 for g in groups)} different groups, none "
                       f"with {agree.MAIN_SHARE:.0%} of them: evolution found several\ndifferent 'best' ideas, so none "
                       f"of them is clearly the one.",
              "disagree": "VERDICT: the champions disagree: different seeds found different 'best' bots, so each one is "
                          "probably fitted\nto noise in the training data."}[why])
    return "\n".join(L), saved


def champion_text(state):
    ch = state["champion"]
    if not ch:
        return f"Run {state['run_id']}: no generation has finished yet."
    return (f"Run {state['run_id']}: {state['gen']} generations so far. Champion so far: a {ch['strategy']} bot "
            f"from generation {ch['gen']}.\n{describe(ch['strategy'], ch['params'], state['interval'])}\n"
            f"Genes: {genes_text(ch['params'])}\nFitness: training {rr(ch['fitness'])}, validation {rr(ch['val'])} "
            f"(the typical stock's average profit per trade in units of the money risked;\n{evolve.fitness_label(state)}).\n"
            f"Continue it with: python -m supertrader resume {state['run_id']}")


def normal_tickers(sim):
    return [t for t in universe(sim) if t not in set(sim["universe"]["holdout"])]


def run_dir_of(run):
    """A run id or folder; default: the newest run in data/runs."""
    if run:
        return run if os.path.isdir(run) else os.path.join(RUNS, run)
    runs = sorted(d for d in os.listdir(RUNS) if os.path.isdir(os.path.join(RUNS, d))) if os.path.isdir(RUNS) else []
    if not runs:
        raise SystemExit("No evolution runs yet. Start one with: python -m supertrader evolve")
    return os.path.join(RUNS, runs[-1])


def group_dirs(group):
    """The run folders of one `evolve --seeds N` batch, in seed order."""
    names = (d for d in os.listdir(RUNS) if d.startswith(group + "-seed") and os.path.isdir(os.path.join(RUNS, d)))
    return [os.path.join(RUNS, d) for d in sorted(names, key=lambda d: int(d.rsplit("seed", 1)[1]))]


def workers(a, sim):
    """How many worker processes evolve/resume use: --workers, else config/sim.json evolution.workers,
    else all CPU threads but 2. Fewer workers = slower runs but a cooler CPU."""
    n = a.workers if a.workers is not None else sim["evolution"].get("workers")
    n = n if n is not None else max(1, (os.cpu_count() or 1) - 2)
    if not isinstance(n, int) or n < 1:
        raise SystemExit(f"workers must be a whole number of at least 1 (got {n!r})")
    return n


def run_all(dirs, train, processes, overrides):
    """Run (or resume) each run in turn and print its training/validation summary.
    Ctrl+C stops the whole batch. Returns True when every run has finished."""
    for i, d in enumerate(dirs, 1):
        state = evolve.load_state(d) | overrides
        if evolve.stop_reason(state) and state["summary_gen"] == state["gen"]:
            print(f"{state['run_id']} already finished ({evolve.stop_reason(state)}). To evolve it further, pass a "
                  f"bigger --generations or --hours.")
            continue
        if len(dirs) > 1:
            print(f"\n=== run {i} of {len(dirs)}: {state['run_id']} ===")
        state, why = evolve.evolve(state, d, train, processes)
        if state["champion"]:
            text = run_summary(state, train, why)
            evolve.save_summary(d, state, text)
            print(f"\n{text}\n\nSaved in {d} (summary.txt, generations.csv, hall_of_fame.json, checkpoint.json) "
                  f"and {tradelog.DB}.")
        if why == evolve.CTRL_C:
            print(f"Stopped. Continue with: python -m supertrader resume {state['run_id']}")
            return False
    return True


def train_of(state):
    """A run's training data, rebuilt from the cache with its frozen settings. Refuses if the cache changed."""
    s = state["sim"]
    bars, _ = load_data(normal_tickers(s), state["interval"])
    train = evolve.training_data(bars, state["cuts"], s["universe"]["holdout"], state["rails"]["blocked"])
    if evolve.fingerprint(train) != state["fingerprint"]:
        raise SystemExit("The cached data changed since this run started (a new download?), so its scores would no "
                         "longer match.\nStart a new run with: python -m supertrader evolve")
    return train


def print_seeds(group, train, processes=1):
    states = [s for s in map(evolve.load_state, group_dirs(group)) if s["champion"]]
    if len(states) < 2:
        raise SystemExit("A batch needs at least 2 runs with a champion to compare.")
    print(f"\nComparing {len(states)} champions (gene sensitivity: a few hundred bots on training data)...")
    text, bots = compare_seeds(states, train, processes)
    path, cpath = os.path.join(RUNS, f"{group}-seeds.txt"), os.path.join(RUNS, f"{group}-consensus.json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(cpath, "w", encoding="utf-8") as fh:        # what `final-test <run> --consensus <letter>` reads
        json.dump({"batch": group, "version": states[0]["version"], "evals": sum(s["evals"] for s in states),
                   "bots": bots}, fh, indent=1)
    print(f"\n{text}\n\nSaved in {path} (consensus bots: {cpath}).")


def cmd_evolve(a, sim):
    if a.population < 10 or a.seeds < 1:
        raise SystemExit("--population must be at least 10 and --seeds at least 1")
    procs = workers(a, sim)
    interval = BARS[a.bars]
    rails = load_rails(sim["rails_pct_of_budget"])
    bars, ref = load_data(normal_tickers(sim), interval)       # held-out stocks aren't even loaded
    cuts = evolve.cut_times(ref, sim)
    train = evolve.training_data(bars, cuts, sim["universe"]["holdout"], rails["blocked"])
    fp, stamp = evolve.fingerprint(train), f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{interval}"
    group = stamp if a.seeds > 1 else None
    gens = a.generations or (None if a.hours else 50)
    hours = a.hours / a.seeds if a.hours else None              # --hours is the total for all seeds
    dirs = []
    for seed in range(a.seed, a.seed + a.seeds):   # every checkpoint exists up front, so `resume` can finish a batch
        state = evolve.new_state(f"{stamp}-seed{seed}", sim, rails, cuts, fp, interval, seed, a.population, gens,
                                 hours, group)
        dirs.append(run_dir_of(state["run_id"]))
        os.makedirs(dirs[-1], exist_ok=True)
        evolve.save_state(dirs[-1], state)
    limits = " or ".join(filter(None, [gens and f"{gens} generations", hours and f"{hours:g} hours"]))
    print(f"{a.seeds} run(s) of {a.population} bots on {a.bars} bars, {len(train)} training stocks, "
          f"{procs} workers. Each run stops after {limits}, or early if validation stalls for "
          f"{sim['evolution']['patience']} generations.\nTrain {cuts['start'][:10]}..{cuts['val'][:10]}, validation "
          f"..{cuts['test'][:10]}. Test dates and held-out stocks stay hidden (see final-test). Ctrl+C stops.\n"
          f"Scored with {evolve.fitness_label(state)}.")
    if run_all(dirs, train, procs, {}) and group:
        print_seeds(group, train, procs)


def cmd_resume(a, sim):
    procs = workers(a, sim)    # from today's config/sim.json, not the run's frozen copy: it's a machine setting
    state = evolve.load_state(run_dir_of(a.run))
    dirs = group_dirs(state["group"]) if state["group"] else [run_dir_of(a.run)]
    overrides = {k: v for k, v in (("max_generations", a.generations), ("hours", a.hours)) if v}
    train = train_of(state)
    print(f"Resuming with {procs} workers.")
    if run_all(dirs, train, procs, overrides) and state["group"]:
        print_seeds(state["group"], train, procs)


def cmd_show_champion(a, sim):
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    if state["summary_gen"] == state["gen"]:
        with open(os.path.join(run_dir, "summary.txt"), encoding="utf-8") as fh:
            print(fh.read())
    else:
        print(champion_text(state))


def cmd_sensitivity(a, sim):
    state = evolve.load_state(run_dir_of(a.run))
    if not state["champion"]:
        raise SystemExit("This run has no champion yet.")
    print(sensitivity_text(state, sensitivities([state], train_of(state), workers(a, sim))[0]))


def cmd_compare(a, sim):
    state = evolve.load_state(run_dir_of(a.run))
    if not state["group"]:
        raise SystemExit("This run isn't part of an `evolve --seeds N` batch, so there's nothing to compare.")
    print_seeds(state["group"], train_of(state), workers(a, sim))


def cmd_final_test(a, sim):
    """The only evolution command that shows test and held-out scores (of a run's champion, or with --consensus of a
    consensus bot saved by compare). Every call is logged as a peek."""
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    bot, peek_id = state["champion"], state["run_id"]
    if a.consensus:
        if not state["group"]:
            raise SystemExit("This run isn't part of an `evolve --seeds N` batch, so it has no consensus bots.")
        try:
            with open(os.path.join(RUNS, f"{state['group']}-consensus.json"), encoding="utf-8") as fh:
                bots = json.load(fh)["bots"]
        except FileNotFoundError:
            raise SystemExit(f"No consensus bots saved for this batch yet. Run: python -m supertrader compare {peek_id}")
        letter = a.consensus.upper()
        if letter not in bots:
            raise SystemExit(f"This batch has no consensus bot {letter} (it has: {', '.join(bots) or 'none'}).")
        bot = bots[letter] | {"params": check_params(bots[letter]["strategy"], bots[letter]["params"]),
                              "evals": sum(s["evals"] for s in map(evolve.load_state, group_dirs(state["group"])))}
        peek_id, run_dir = f"{state['group']}-consensus-{letter}", RUNS
    if not bot:
        raise SystemExit("This run has no champion yet.")
    total, this = tradelog.count_final_tests(peek_id)
    bars, _ = load_data(universe(state["sim"]), state["interval"])
    text, scores = final_test_report(state, bars, total + 1, this + 1, bot)
    tradelog.log_final_test(peek_id, bot, state["version"], scores, text)
    path = os.path.join(run_dir, f"{peek_id}-final_test_{this + 1}.txt" if a.consensus else f"final_test_{this + 1}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nLogged as peek #{total + 1} in {tradelog.DB} (table evo_final_tests); saved in {path}.")


# ---- portfolio research phase -------------------------------------------------------------------------------
def pf_settings(pfc, name, text):
    """A strategy's textbook settings, with --settings overrides ('k=20'). Refuses k below min_holdings (rule 2)."""
    if name not in pfc["strategies"]:
        raise SystemExit(f"unknown strategy {name!r}; choose from {', '.join(pfc['strategies'])}")
    base = pfc["strategies"][name]["textbook"]
    extra = parse_params(text)
    if set(extra) - set(base):
        raise SystemExit(f"unknown settings {sorted(set(extra) - set(base))}; {name} has {', '.join(base)}")
    out = {k: type(v)(extra.get(k, v)) for k, v in base.items()}
    if out["k"] < pfc["min_holdings"]:
        raise SystemExit(f"k must be at least {pfc['min_holdings']} (your minimum number of holdings)")
    return out


def cmd_pf_download(a, sim):
    """Past S&P 500 members, daily bars for every one Yahoo still has, and SEC earnings dates."""
    print("Downloading the list of past S&P 500 members (github.com/fja05680/sp500, MIT)...")
    pfdata.download_membership()
    tickers = list(pfdata.spans())
    print(f"{len(tickers)} tickers were S&P 500 members at some point since 1996. Daily bars (cached; ~20 min the "
          f"first time)...")
    ok, failed = pfdata.download_bars(tickers, refresh=a.refresh)
    print(f"{len(ok)} with data, {len(failed)} without (list: {os.path.join(pfdata.PF, 'missing.csv')}).")
    pfdata.build_panel()
    if not a.no_earnings:
        print("Earnings dates from SEC EDGAR (8-K item 2.02, from Aug 2004)...")
        df = pfdata.download_earnings(tickers, pfdata.user_agent())
        print(f"{len(df)} earnings releases for {df['ticker'].nunique()} companies.")
    print("\n" + WARNING)


def cmd_pf_research(a, sim):
    """Walk-forward on research years only. Prints and saves the report."""
    pfc, rails = sim["portfolio"], load_rails(sim["rails_pct_of_budget"])
    for name in pfc["strategies"]:
        if any(v["k"] < pfc["min_holdings"] for v in pfresearch.variants(pfc, name)):
            raise SystemExit(f"a {name} setting has k below min_holdings ({pfc['min_holdings']})")
    P, R, held = pfresearch.load(pfc, sim)
    del P                                                  # research never keeps the full panel
    print(f"Research view: {len(R['dates'])} days ({R['dates'][0]}..{R['dates'][-1]}), {len(R['tickers']) - 1} "
          f"tickers ({len(held)} held out), {len(R['events'])} earnings releases. Running...")
    out = pfresearch.research(R, sim, rails, pfc)
    cov = pfdata.load_panel()["coverage"]
    text, _ = pfresearch.research_text(out, R, cov, sim, rails, pfc, tradelog.count_trials(), len(held))
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"portfolio-research-{datetime.datetime.now():%Y%m%d-%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nSaved in {path}.")


def cmd_pf_robustness(a, sim):
    """Cost sensitivity + survivorship stress test, research years only. Prints and saves the report."""
    from . import pfrobust
    pfc, rails = sim["portfolio"], load_rails(sim["rails_pct_of_budget"])
    P, R, held = pfresearch.load(pfc, sim)
    del P                                                  # research never keeps the full panel
    sp = pfdata.spans()
    hidden = set(pfdata.held_out(list(sp), sim["universe"]["holdout"], pfc["holdout_share"]))
    print("Running the cost sensitivity and survivorship checks on research years (~1 minute)...")
    text, _ = pfrobust.robustness(R, sim, rails, pfc, sp, hidden)
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"portfolio-robustness-{datetime.datetime.now():%Y%m%d-%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nSaved in {path}.")


def cmd_pf_final_test(a, sim):
    """The ONLY way to see a portfolio strategy's test-period and held-out results. Logged as a peek."""
    pfc, rails = sim["portfolio"], load_rails(sim["rails_pct_of_budget"])
    settings = pf_settings(pfc, a.strategy, a.settings)
    peek_id = f"portfolio-{a.strategy}-{pfresearch.label(settings).replace(', ', '-')}"
    total, this = tradelog.count_final_tests(peek_id, tradelog.DB)
    P, _, held = pfresearch.load(pfc, sim)
    text, scores = pfresearch.final_test_text(P, held, a.strategy, settings, sim, rails, pfc, total + 1, this + 1)
    tradelog.log_final_test(peek_id, {"strategy": a.strategy, "params": settings}, None, scores, text, tradelog.DB)
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{peek_id}-final_test_{this + 1}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nLogged as peek #{total + 1} in {tradelog.DB} (table evo_final_tests); saved in {path}.")

def cmd_insider_download(a, sim):
    """SEC's quarterly insider-transaction data sets for the research years (cached; ~40 files, ~0.5 GB)."""
    from . import insider
    paths = insider.download(sim["insider"], pfdata.user_agent())
    f = insider.load_filings(sim["insider"])
    print(f"{len(paths)} quarterly files cached; {len(f):,} qualifying officer/director purchase filings "
          f"({f['date'].min()}..{f['date'].max()}).")


def cmd_insider(a, sim):
    """The pre-registered insider-buying experiment on the research years. Prints and saves the report."""
    from . import insider
    pfc, rails = sim["portfolio"], load_rails(sim["rails_pct_of_budget"])
    P, R, held = pfresearch.load(pfc, sim)
    del P, held                                            # research never keeps the full panel
    sp = pfdata.spans()
    hidden = set(pfdata.held_out(list(sp), sim["universe"]["holdout"], pfc["holdout_share"]))
    filings = insider.load_filings(sim["insider"])
    print(f"{len(filings):,} qualifying filings; running 4 trials + benchmarks at 1x and 2x honest costs...")
    out = insider.run(R, filings, sp, hidden, sim, rails)
    text, _ = insider.report(out, R, sp, hidden, sim, tradelog.count_trials(), tradelog.count_trials(kind="robustness"))
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"insider-{datetime.datetime.now():%Y%m%d-%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nSaved in {path}.")


def cmd_trend_final_test(a, sim):
    """The ONLY way to see the trend filter on the test period (10-month rule only). Logged as a peek."""
    from . import trend
    tc, rails = sim["trend"], load_rails(sim["rails_pct_of_budget"])
    peek_id = f"trend-months={tc['textbook_months']}"
    total, this = tradelog.count_final_tests(peek_id, tradelog.DB)
    S = trend.load_spy(tc, full=True)
    try:
        rate = trend.tbill_rates(S["dates"], tc["tbill_series"])
    except FileNotFoundError:
        rate = None
        print("No T-bill rates cached (python -m supertrader trend-download): skipping the T-bill version.")
    out, i0, i1, start_in = trend.final_test(S, sim, rails, rate)
    text, _, scores = trend.final_test_text(out, i0, i1, start_in, S, sim, total + 1, this + 1)
    tradelog.log_final_test(peek_id, {"strategy": "trend", "params": {"months": tc["textbook_months"]}}, None,
                            scores, text, tradelog.DB)
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{peek_id}-final_test_{this + 1}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nLogged as peek #{total + 1} in {tradelog.DB} (table evo_final_tests); saved in {path}.")


def cmd_trend_download(a, sim):
    """The T-bill rates for the trend filter's cash-interest check (FRED, free, no key). SPY comes from `download`."""
    from . import trend
    path, df = trend.download_tbill(sim["trend"]["tbill_series"])
    print(f"Saved {len(df)} daily T-bill rates ({df['date'].iloc[0]}..{df['date'].iloc[-1]}) in {path}.")


def cmd_trend(a, sim):
    """The pre-registered SPY trend filter on the research period. Prints and saves the report."""
    from . import trend
    rails = load_rails(sim["rails_pct_of_budget"])
    S = trend.load_spy(sim["trend"])
    try:
        rate = trend.tbill_rates(S["dates"], sim["trend"]["tbill_series"])
    except FileNotFoundError:
        rate = None
        print("No T-bill rates cached (python -m supertrader trend-download): skipping the cash-interest check.")
    out, i0, i1 = trend.run(S, sim, rails, rate)
    text, _ = trend.report(out, i0, i1, S, sim, tradelog.count_trials(), tradelog.count_trials(kind="robustness"))
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"trend-filter-{datetime.datetime.now():%Y%m%d-%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nSaved in {path}.")



def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m supertrader", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tick = lambda s: [t.strip().upper() for t in s.split(",") if t.strip()]

    d = sub.add_parser("download", help="download 1h + daily bars into data/cache (needs internet)")
    d.add_argument("--tickers", type=tick, help="comma list (default: the basket in config/sim.json)")

    b = sub.add_parser("backtest", help="backtest one strategy on cached data, print results vs buy & hold")
    b.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    b.add_argument("--params", default="", help="e.g. fast=10,slow=50,stop_pct=2 (missing genes use defaults)")
    b.add_argument("--interval", default="1h", choices=["1h", "1d"])
    b.add_argument("--tickers", type=tick, help="comma list (default: the whole basket)")
    b.add_argument("--no-log", action="store_true", help="don't save runs/trades to SQLite")
    b.add_argument("--peek", action="store_true",
                   help="also show the test period and held-out stocks (logged as a peek, like final-test)")

    n = sub.add_parser("bench", help="measure backtests per second, 1 process vs all cores")
    n.add_argument("--interval", default="1h", choices=["1h", "1d"])
    n.add_argument("--genomes", type=int, default=320, help="random strategies to score (default 320)")
    n.add_argument("--processes", type=int, default=0, help="default: all CPU threads")

    w_help = "worker processes (default: evolution.workers in config/sim.json, else all CPU threads but 2)"
    e = sub.add_parser("evolve", help="breed strategies with a genetic algorithm (Part 2)")
    e.add_argument("--population", type=int, default=200, help="bots per generation (default 200)")
    e.add_argument("--generations", type=int, help="stop after this many (default 50, or no limit with --hours)")
    e.add_argument("--hours", type=float, help="stop after this many hours in total (split between --seeds runs)")
    e.add_argument("--seed", type=int, default=42, help="same seed + same data = same run (default 42)")
    e.add_argument("--seeds", type=int, default=1, help="run this many seeds (seed, seed+1, ...) and compare champions")
    e.add_argument("--bars", default="hourly", choices=sorted(BARS), help="hourly (~2.9 years) or daily (decades)")
    e.add_argument("--workers", "--processes", dest="workers", type=int, help=w_help)

    r = sub.add_parser("resume", help="continue an evolution run or a whole --seeds batch (after a crash or Ctrl+C)")
    r.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")
    r.add_argument("--generations", type=int, help="new TOTAL generation limit for each run")
    r.add_argument("--hours", type=float, help="new TOTAL time limit for each run")
    r.add_argument("--workers", "--processes", dest="workers", type=int, help=w_help)

    s = sub.add_parser("show-champion", help="a run's champion and its training/validation scores")
    s.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")

    g = sub.add_parser("sensitivity", help="nudge each gene of a run's champion and show how fitness changes (train/val)")
    g.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")
    g.add_argument("--workers", "--processes", dest="workers", type=int, help=w_help)

    c = sub.add_parser("compare", help="redo the seeds comparison of a --seeds batch (clusters, outliers, consensus)")
    c.add_argument("run", nargs="?", help="any run id or folder of the batch (default: the newest in data/runs)")
    c.add_argument("--workers", "--processes", dest="workers", type=int, help=w_help)

    f = sub.add_parser("final-test", help="score a run's champion on the test period and held-out stocks (logged)")
    f.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")
    f.add_argument("--consensus", metavar="LETTER",
                   help="test the batch's consensus bot of this cluster instead (saved by compare / a --seeds batch)")

    pd_ = sub.add_parser("pf-download", help="portfolio phase: past S&P 500 members, their daily bars, SEC earnings dates")
    pd_.add_argument("--refresh", action="store_true", help="re-download tickers already cached")
    pd_.add_argument("--no-earnings", action="store_true", help="skip SEC EDGAR (the drift strategy then has no events)")
    sub.add_parser("pf-research", help="portfolio phase: walk-forward report on research years (no test data)")
    sub.add_parser("pf-robustness", help="portfolio phase: cost sensitivity + survivorship stress test (research years)")
    pf_ = sub.add_parser("pf-final-test", help="portfolio phase: test period + held-out stocks for one strategy (logged)")
    pf_.add_argument("strategy", choices=["momentum", "reversal", "drift"])
    pf_.add_argument("--settings", default="", help="override textbook settings, e.g. k=20 (default: textbook)")
    sub.add_parser("trend-download", help="trend filter: T-bill rates from FRED for the cash-interest check")
    sub.add_parser("trend", help="trend filter: the pre-registered SPY 10-month rule on the research period")
    sub.add_parser("trend-final-test", help="trend filter: the 10-month rule on the test period (logged as a peek)")
    sub.add_parser("insider-download", help="insider buying: SEC quarterly Form 4 data sets for the research years")
    sub.add_parser("insider", help="insider buying: the pre-registered experiment on 2006-2015 (research only)")

    a = p.parse_args(argv)
    {"download": cmd_download, "backtest": cmd_backtest, "bench": cmd_bench, "evolve": cmd_evolve,
     "resume": cmd_resume, "show-champion": cmd_show_champion, "sensitivity": cmd_sensitivity, "compare": cmd_compare,
     "final-test": cmd_final_test, "pf-download": cmd_pf_download, "pf-research": cmd_pf_research, "pf-robustness": cmd_pf_robustness,
     "pf-final-test": cmd_pf_final_test, "trend-download": cmd_trend_download, "trend": cmd_trend,
     "trend-final-test": cmd_trend_final_test,
     "insider-download": cmd_insider_download, "insider": cmd_insider}[a.cmd](a, load_sim())
