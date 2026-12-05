"""Command line:  python -m supertrader download | backtest | bench | evolve | resume | show-champion
(add -h to any for help)."""
import argparse
import datetime
import json
import multiprocessing as mp
import os
import time

import numpy as np

from . import data, evolve, ga, tradelog
from .backtest import evaluate, run_backtest, split_points, summarize
from .rails import load_rails, make_rails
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


def print_report(rows, strategy, params, interval, sim, rails):
    acct, budget = sim["account"], rails["budget"]
    on = lambda k: "ON" if acct[k] else "OFF"
    print(f"\n{strategy} on {interval} bars: " + " ".join(f"{k}={v:g}" for k, v in params.items()))
    print(f"Costs: slippage >= {sim['slippage']['base_pct']}%/side (wider for thin stocks and the first/last hour); "
          f"SEC/TAF/CAT fees (checked {sim['fees']['_checked_on']}).\n"
          f"Fractional shares: {on('fractional_shares')}. Cash account T+1 settlement: {on('cash_settlement')}. "
          f"flat_by: {on('flat_by_enabled')}. Tax on profits: {acct['tax_rate']:.0%}.\n"
          f"Each stock trades in its own ${budget:,.0f} paper account. $ = average result per account. "
          f"Buy & hold (B&H) gets the same costs, share rules and taxes.")
    for g, s in summarize(rows).items():
        print(f"\n{g.upper():8} {s['start'][:10]}..{s['end'][:10]}  {s['tickers']} stocks, {s['trades']} trades, "
              f"win rate {s['win_rate']:.0%}, avg max drawdown {s['max_drawdown']:.1%}")
        print(f"{'':16}{'before tax':>19}{'after ' + format(acct['tax_rate'], '.0%') + ' tax':>21}")
        for label, before, after in (("bot", s["total_return"], s["after_tax_return"]),
                                     ("buy & hold", s["bh_return"], s["bh_after_tax_return"]),
                                     ("bot - B&H", s["vs_bh"], s["vs_bh_after_tax"])):
            print(f"  {label:14}{pct(before):>8}{usd(before * budget):>11}{pct(after):>10}{usd(after * budget):>11}")
        print(f"  costs paid ${s['costs_paid'] / s['tickers']:,.2f} per account; "
              f"beat B&H after tax on {s['beat_bh']}/{s['tickers']} stocks")
        if s["blocked"]:
            print("  entries blocked by rails: " + ", ".join(f"{k} {v}" for k, v in sorted(s["blocked"].items())))
        if s["gap_overshoots"] or s["slippage_overshoots"]:
            print(f"  lost more than the ${rails['max_loss_per_trade_usd']:g} max loss: {s['gap_overshoots']} trades when "
                  f"the price gapped past the stop, {s['slippage_overshoots']} by cents\n  (exit slippage wider than "
                  f"estimated at entry: the stock's volume fell). Worst single trade: {usd(s['worst_trade'])}")
    print(f"\nPer stock, newest period (test + holdout), on ${budget:,.0f}:\n{'':8}{'bot':>8}{'$':>10}{'after tax':>11}"
          f"{'| B&H':>9}{'after tax':>11}{'| maxDD':>8}{'trades':>7}{'win%':>6}")
    for r in sorted((r for r in rows if r["group"] != "train"), key=lambda r: -r["vs_bh_after_tax"]):
        tag = " (holdout)" if r["group"] == "holdout" else ""
        print(f"{r['ticker']:8}{pct(r['total_return']):>8}{usd(r['total_return'] * budget):>10}"
              f"{usd(r['after_tax_return'] * budget):>11}{pct(r['bh_return']):>9}"
              f"{usd(r['bh_after_tax_return'] * budget):>11}{r['max_drawdown']:>8.1%}{r['trades']:>7}"
              f"{r['win_rate']:>6.0%}{tag}")
    print(scale_note(rails))
    print("\n" + WARNING)


def cmd_download(a, sim):
    data.download(a.tickers or universe(sim))
    print("\n" + WARNING)


def cmd_backtest(a, sim):
    rails = load_rails(sim["rails_pct_of_budget"])
    params = check_params(a.strategy, parse_params(a.params))
    bars, ref = load_data(a.tickers or universe(sim), a.interval)
    rows = evaluate(bars, ref, a.strategy, params, sim, rails, set(sim["universe"]["holdout"]), sim["train_frac"])
    print_report(rows, a.strategy, params, a.interval, sim, rails)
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
def genes_text(params):
    return ", ".join(f"{k}={v:g}" for k, v in params.items())


def evolution_report(state, bars):
    """The final report of a run: the champion vs its untuned default genes vs buy & hold, on train,
    validation, test and holdout. It scores test and holdout, so it runs once per run end."""
    sim, rails, champ = state["sim"], make_rails(state["rails"]), state["champion"]
    sp, budget, tax, fit = champ["strategy"], rails["budget"], sim["account"]["tax_rate"], sim["evolution"]["fitness"]
    default = check_params(sp, {})
    ch = evolve.period_rows(state, bars, sp, champ["params"])
    de = evolve.period_rows(state, bars, sp, default)
    avg = lambda rows, k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
    c, end = state["cuts"], max(str(b["time"][-1]) for b in bars.values())
    months = (datetime.date.fromisoformat(end[:10]) - datetime.date.fromisoformat(c["test"][:10])).days / 30.4
    took = state["elapsed"] / 60
    L = [f"EVOLUTION RUN {state['run_id']}: {state['gen']} generations in "
         f"{f'{took:.0f} min' if took < 90 else f'{took / 60:.1f} h'}, "
         f"{state['evals']:,} bots scored on training data, {state['val_evals']:,} validation exams",
         f"\nCHAMPION: a {sp} bot from generation {champ['gen']} (the best validation score of the run, "
         f"not simply the last generation)",
         describe(sp, champ["params"], state["interval"]),
         f"Genes: {genes_text(champ['params'])}",
         f"Untuned default {sp} genes, for comparison: {genes_text(default)}",
         f"\nAverage result per ${budget:,.0f} account (each stock trades in its own account), after all costs.",
         f"Periods: train {c['start'][:10]}..{c['val'][:10]}, validation ..{c['test'][:10]}, test ..{end[:10]} "
         f"(~{months:.0f} months); holdout = {len(ch['holdout'])} held-out stocks over the test dates."]
    for label, k, bk in (("BEFORE TAX", "total_return", "bh_return"),
                         (f"AFTER {tax:.0%} TAX", "after_tax_return", "bh_after_tax_return")):
        L.append(f"\n{label:14}{'stocks':>5}{'champion':>21}{'default genes':>21}{'buy & hold':>21}")
        for p in evolve.PERIODS:
            vals = (avg(ch[p], k), avg(de[p], k), avg(ch[p], bk))
            L.append(f"  {p:10}{len(ch[p]):>7}" + "".join(f"{pct(x):>9}{usd(x * budget):>12}" for x in vals))
    L.append(f"\nRISK        {'fitness: champion':>19}{'default':>9}{'trades/stock':>14}{'max drawdown':>14}"
             f"{'win rate':>10}{'avg position':>14}")
    for p in evolve.PERIODS:
        if ch[p]:
            n = sum(r["trades"] for r in ch[p])
            wins = sum(r["win_rate"] * r["trades"] for r in ch[p])
            L.append(f"  {p:10}{pct(ga.fitness(ch[p], fit)):>19}{pct(ga.fitness(de[p], fit)):>9}"
                     f"{n / len(ch[p]):>14.1f}{avg(ch[p], 'max_drawdown'):>14.1%}{(wins / n if n else 0):>10.0%}"
                     f"{'$' + format(avg(ch[p], 'avg_position'), ',.0f'):>14}")
    L.append(f"  fitness = the typical (median) stock's after-tax return, minus {fit['drawdown_weight']:g} x its max "
             f"drawdown, minus a penalty for\n  under {fit['min_trades']} trades. A big drop from train to test is the "
             f"classic sign of memorizing.")
    return "\n".join(L + ["", verdict(state, ch, de, budget, months), "", WARNING])


def verdict(state, ch, de, budget, months):
    """The luck warning, and what the two honest scores (test, holdout) suggest."""
    m = lambda rows, k="after_tax_return": float(np.mean([r[k] for r in rows])) if rows else 0.0
    t, h, dt, dh = m(ch["test"]), m(ch["holdout"]), m(de["test"]), m(de["holdout"])
    out = [f"WARNING (luck): this run scored {state['evals']:,} bots. Try that many and some look great on old data "
           f"by pure chance,\nlike flipping thousands of coins: a few land heads ten times in a row. Train and "
           f"validation helped PICK this bot,\nso its scores there are inflated. Only test and holdout are honest, "
           f"because they were looked at once, at the end."]
    if state["reported_gen"] is not None:
        out.append("NOTE: this run was resumed after an earlier final report, so test and holdout were already seen "
                   "once:\nthey are less honest than in a fresh run.")
    if t > 0 and h > 0:
        what = (f"test and holdout both made money after costs and tax. Encouraging, but it's one\n~{months:.0f}-month "
                f"stretch, a small sample: paper-trade it before trusting it.")
    elif t > 0 or h > 0:
        what = ("mixed: one of test and holdout made money, the other didn't. Luck produces that as often\nas skill: "
                "not proven.")
    else:
        what = ("test and holdout both lost money: what it learned in training didn't carry over to new\ndata. "
                "That's what luck or memorizing looks like: don't trust this bot.")
    vs = "beat" if t > dt and h > dh else "trailed" if t < dt and h < dh else "split with"
    out.append(f"WHAT THE HONEST SCORES SAY: {what}\nAfter tax it {vs} its untuned default genes (test "
               f"{usd(t * budget)} vs {usd(dt * budget)}, holdout {usd(h * budget)} vs {usd(dh * budget)}).\n"
               f"Versus buy & hold on test: {usd((t - m(ch['test'], 'bh_after_tax_return')) * budget)} (bots under "
               f"a 1% risk rail hold small positions, so they\nlag buy & hold in rising markets by design).")
    pos, dpos = m(ch["test"], "avg_position"), m(de["test"], "avg_position")
    if pos < dpos / 2:
        out.append(f"Careful: its average position on test is ${pos:,.0f} vs ${dpos:,.0f} for the default genes. "
                   f"Smaller bets shrink losses AND\ngains, so losing less than the defaults doesn't mean it found a "
                   f"better signal.")
    return "\n".join(out)


def champion_text(state):
    ch = state["champion"]
    if not ch:
        return f"Run {state['run_id']}: no generation has finished yet."
    return (f"Run {state['run_id']}: {state['gen']} generations so far. Champion so far: a {ch['strategy']} bot "
            f"from generation {ch['gen']}.\n{describe(ch['strategy'], ch['params'], state['interval'])}\n"
            f"Genes: {genes_text(ch['params'])}\nFitness: training {pct(ch['fitness'])}, validation {pct(ch['val'])} "
            f"(the typical stock's after-tax return, minus a drawdown\npenalty and a too-few-trades penalty). Test and "
            f"holdout are scored once, when the run ends. Continue it with:\n"
            f"  python -m supertrader resume {state['run_id']}")


def normal_tickers(sim):
    return [t for t in universe(sim) if t not in set(sim["universe"]["holdout"])]


def run_dir_of(run):
    """A run id or folder; default: the newest run in data/runs."""
    if run:
        return run if os.path.isdir(run) else os.path.join(RUNS, run)
    runs = sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []
    if not runs:
        raise SystemExit("No evolution runs yet. Start one with: python -m supertrader evolve")
    return os.path.join(RUNS, runs[-1])


def cmd_evolve(a, sim):
    if a.population < 10:
        raise SystemExit("--population must be at least 10")
    rails = load_rails(sim["rails_pct_of_budget"])
    bars, ref = load_data(normal_tickers(sim), a.interval)      # held-out stocks aren't even loaded until the end
    cuts = evolve.cut_times(ref, sim)
    train = evolve.training_data(bars, cuts, sim["universe"]["holdout"], rails["blocked"])
    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{a.interval}-seed{a.seed}"
    gens = a.generations or (None if a.hours else 50)
    state = evolve.new_state(run_id, sim, rails, cuts, evolve.fingerprint(train), a.interval, a.seed,
                             a.population, gens, a.hours)
    print(f"Run {run_id}: {a.population} bots, {len(train)} training stocks, {a.processes} processes, stops after "
          + " or ".join(filter(None, [gens and f"{gens} generations", a.hours and f"{a.hours:g} hours"])) + ".\n"
          f"Train {cuts['start'][:10]}..{cuts['val'][:10]}, validation ..{cuts['test'][:10]}. Test dates and "
          f"held-out stocks stay unseen until the end. Ctrl+C stops (and reports).")
    finish(run_dir_of(run_id), state, train, a.processes)


def cmd_resume(a, sim):
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    if a.generations:
        state["max_generations"] = a.generations
    if a.hours:
        state["hours"] = a.hours
    if evolve.done(state) and state["reported_gen"] == state["gen"]:
        with open(os.path.join(run_dir, "report.txt"), encoding="utf-8") as fh:
            print(fh.read())
        print("This run already finished. To evolve it further, pass a bigger --generations or --hours "
              "(totals for the run).")
        return
    s = state["sim"]
    bars, _ = load_data(normal_tickers(s), state["interval"])
    train = evolve.training_data(bars, state["cuts"], s["universe"]["holdout"], state["rails"]["blocked"])
    if evolve.fingerprint(train) != state["fingerprint"]:
        raise SystemExit("The cached data changed since this run started (a new download?), so its scores would no "
                         "longer match.\nStart a new run with: python -m supertrader evolve")
    print(f"Resuming {state['run_id']} after generation {state['gen']}.")
    finish(run_dir, state, train, a.processes)


def finish(run_dir, state, train, processes):
    """Evolve until the run stops, then score the champion on test and holdout (once) and report."""
    state, why = evolve.evolve(state, run_dir, train, processes)
    if not state["champion"]:
        print("Stopped before the first generation finished: nothing to report yet.")
        return
    print(f"\nStopped because {why}. Scoring the champion on the test period and held-out stocks (once)...\n")
    bars, _ = load_data(universe(state["sim"]), state["interval"])
    text = evolution_report(state, bars)
    evolve.save_report(run_dir, state, text)
    print(text + f"\n\nSaved in {run_dir} (report.txt, generations.csv, hall_of_fame.json, checkpoint.json) "
          f"and {tradelog.DB}.")


def cmd_show_champion(a, sim):
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    if state["reported_gen"] == state["gen"]:
        with open(os.path.join(run_dir, "report.txt"), encoding="utf-8") as fh:
            print(fh.read())
    else:
        print(champion_text(state))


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

    n = sub.add_parser("bench", help="measure backtests per second, 1 process vs all cores")
    n.add_argument("--interval", default="1h", choices=["1h", "1d"])
    n.add_argument("--genomes", type=int, default=320, help="random strategies to score (default 320)")
    n.add_argument("--processes", type=int, default=0, help="default: all CPU threads")

    procs = max(1, (os.cpu_count() or 1) - 2)
    e = sub.add_parser("evolve", help="breed strategies with a genetic algorithm (Part 2)")
    e.add_argument("--population", type=int, default=200, help="bots per generation (default 200)")
    e.add_argument("--generations", type=int, help="stop after this many (default 50, or no limit with --hours)")
    e.add_argument("--hours", type=float, help="stop after this many hours, e.g. 8 for overnight")
    e.add_argument("--seed", type=int, default=42, help="same seed + same data = same run (default 42)")
    e.add_argument("--interval", default="1h", choices=["1h", "1d"])
    e.add_argument("--processes", type=int, default=procs, help=f"default: all CPU threads but 2 ({procs})")

    r = sub.add_parser("resume", help="continue an evolution run (after a crash or Ctrl+C, or to evolve longer)")
    r.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")
    r.add_argument("--generations", type=int, help="new TOTAL generation limit for the run")
    r.add_argument("--hours", type=float, help="new TOTAL time limit for the run")
    r.add_argument("--processes", type=int, default=procs)

    s = sub.add_parser("show-champion", help="an evolution run's champion in plain English (or its final report)")
    s.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")

    a = p.parse_args(argv)
    {"download": cmd_download, "backtest": cmd_backtest, "bench": cmd_bench, "evolve": cmd_evolve,
     "resume": cmd_resume, "show-champion": cmd_show_champion}[a.cmd](a, load_sim())
