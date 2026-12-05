"""Command line:  python -m supertrader download | backtest | bench | evolve | resume | show-champion | final-test
(add -h to any for help)."""
import argparse
import datetime
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from . import data, evolve, ga, tradelog
from .backtest import evaluate, run_backtest, split_points, summarize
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
BARS = {"hourly": "1h", "daily": "1d"}


def genes_text(params):
    return ", ".join(f"{k}={v:g}" for k, v in params.items())


def rr(x):
    """An expectancy in R, e.g. +0.052R."""
    return f"{x:+.3f}R"


def _header(state, why=None):
    """Who the champion is, in plain English, plus the run's basics."""
    champ, budget, c = state["champion"], state["rails"]["budget"], state["cuts"]
    sp, took = champ["strategy"], state["elapsed"] / 60
    bars = "hourly" if state["interval"] == "1h" else "daily"
    return [f"EVOLUTION RUN {state['run_id']} ({bars} bars, seed {state['seed']}): {state['gen']} generations in "
            f"{f'{took:.0f} min' if took < 90 else f'{took / 60:.1f} h'}" + (f", stopped because {why}" if why else ""),
            f"{state['evals']:,} bots scored on training data, {state['val_evals']:,} validation exams.",
            f"\nCHAMPION: a {sp} bot from generation {champ['gen']} (the best validation score of the run, "
            f"not simply the last generation)",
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
            L.append(f"  {p:12}{len(ch[p]):>8}{rr(ga.fitness(ch[p], fit)):>19}{rr(ga.fitness(de[p], fit)):>9}"
                     f"{n / len(ch[p]):>14.1f}{(wins / n if n else 0):>10.0%}"
                     f"{'$' + format(avg(ch[p], 'avg_position'), ',.0f'):>14}")
    L.append(f"  fitness = the typical (median) stock's average profit per trade, in units of the money that trade "
             f"risked (R),\n  after costs and {tax:.0%} tax, minus a penalty under {fit['min_trades']} trades. "
             f"+0.10R = the average trade earned 10% of what it risked.")
    for label, k, bk in (("MONEY, BEFORE TAX", "total_return", "bh_return"),
                         (f"MONEY, AFTER {tax:.0%} TAX", "after_tax_return", "bh_after_tax_return")):
        L.append(f"\n{label:20}{'champion':>21}{'default genes':>21}{'buy & hold':>21}")
        for p in periods:
            vals = (avg(ch[p], k), avg(de[p], k), avg(ch[p], bk))
            L.append(f"  {p:18}" + "".join(f"{pct(x):>9}{usd(x * budget):>12}" for x in vals))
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


def final_test_report(state, bars, peek, peek_run):
    """The champion on all four periods, test and holdout included. Returns (text, scores for the peek log)."""
    sp, params, fit = state["champion"]["strategy"], state["champion"]["params"], state["sim"]["evolution"]["fitness"]
    ch = evolve.period_rows(state, bars, sp, params)
    de = evolve.period_rows(state, bars, sp, check_params(sp, {}))
    end = max(str(b["time"][-1]) for b in bars.values())
    months = (datetime.date.fromisoformat(end[:10]) - datetime.date.fromisoformat(state["cuts"]["test"][:10])).days / 30.4
    m = lambda rows, k="after_tax_return": float(np.mean([x[k] for x in rows])) if rows else 0.0
    f = lambda rows: ga.fitness(rows, fit) if rows else 0.0
    scores = {"test_fitness": f(ch["test"]), "holdout_fitness": f(ch["holdout"]),
              "test_after_tax": m(ch["test"]), "holdout_after_tax": m(ch["holdout"])}
    L = _header(state) + [f"Test ..{end[:10]} (~{months:.0f} months); holdout = {len(ch['holdout'])} held-out stocks "
                          f"over the test dates.",
                          f"\nFINAL TEST: peek #{peek} overall, #{peek_run} at this run (log: table evo_final_tests)."]
    if not evolve.stop_reason(state):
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
    L += ["", f"WARNING (luck): this run scored {state['evals']:,} bots. Try that many and some look great on old data "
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


def compare_seeds(states):
    """Do the champions of runs with different seeds agree? If evolution keeps finding the same idea from
    different random starts, that's a good sign (not proof). If each seed finds a different 'best' bot, each
    one is probably fitted to noise."""
    ch = [s["champion"] for s in states]
    fixed = states[0]["sim"]["evolution"].get("fixed_genes") or {}
    L = [f"SEEDS COMPARISON ({len(states)} runs, {'hourly' if states[0]['interval'] == '1h' else 'daily'} bars, "
         f"training + validation only)",
         f"{'seed':>6}{'gens':>6}  {'champion':10}{'train':>9}{'val':>9}  genes"]
    for s, c in zip(states, ch):
        L.append(f"{s['seed']:>6}{s['gen']:>6}  {c['strategy']:10}{rr(c['fitness']):>9}{rr(c['val']):>9}  "
                 + genes_text({g: v for g, v in c["params"].items() if g not in fixed}))
    top, n = Counter(c["strategy"] for c in ch).most_common(1)[0]
    same = [c["params"] for c in ch if c["strategy"] == top]
    genes = {g: spec for g, spec in STRATEGIES[top]["genes"].items() if g not in fixed}
    spread = {g: (max(p[g] for p in same) - min(p[g] for p in same)) / (hi - lo) for g, (_, lo, hi, _) in genes.items()}
    vals = [c["val"] for c in ch]
    sign = "all positive" if min(vals) > 0 else "all negative" if max(vals) < 0 else "mixed"
    L += [f"\nSpecies: {n} of {len(ch)} champions are {top}.",
          f"Gene spread among the {top} champions (max - min, as % of each gene's range; under 15% = they agree):\n  "
          + ", ".join(f"{g} {x:.0%}" for g, x in spread.items()),
          f"Validation scores: {rr(min(vals))} to {rr(max(vals))} ({sign}; similar = within 0.10R)."]
    genes_agree = n > 1 and float(np.median(list(spread.values()))) <= 0.15
    if n == len(ch) and genes_agree and max(vals) - min(vals) <= 0.10:
        L.append("VERDICT: the champions agree (same species, similar genes, similar validation scores): evolution "
                 "keeps finding\nthe same idea from different random starts. A good sign, not proof.")
    elif n == len(ch) and genes_agree:
        L.append("VERDICT: same species and similar genes, but their validation scores differ: partly agree.")
    else:
        L.append("VERDICT: the champions disagree: different seeds found different 'best' bots, so each one is "
                 "probably fitted\nto noise in the training data.")
    return "\n".join(L)


def champion_text(state):
    ch = state["champion"]
    if not ch:
        return f"Run {state['run_id']}: no generation has finished yet."
    return (f"Run {state['run_id']}: {state['gen']} generations so far. Champion so far: a {ch['strategy']} bot "
            f"from generation {ch['gen']}.\n{describe(ch['strategy'], ch['params'], state['interval'])}\n"
            f"Genes: {genes_text(ch['params'])}\nFitness: training {rr(ch['fitness'])}, validation {rr(ch['val'])} "
            f"(the typical stock's average profit per trade in units of the money risked).\n"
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


def print_seeds(group):
    text = compare_seeds([evolve.load_state(d) for d in group_dirs(group)])
    path = os.path.join(RUNS, f"{group}-seeds.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\n{text}\n\nSaved in {path}.")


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
          f"..{cuts['test'][:10]}. Test dates and held-out stocks stay hidden (see final-test). Ctrl+C stops.")
    if run_all(dirs, train, procs, {}) and group:
        print_seeds(group)


def cmd_resume(a, sim):
    procs = workers(a, sim)    # from today's config/sim.json, not the run's frozen copy: it's a machine setting
    state = evolve.load_state(run_dir_of(a.run))
    dirs = group_dirs(state["group"]) if state["group"] else [run_dir_of(a.run)]
    overrides = {k: v for k, v in (("max_generations", a.generations), ("hours", a.hours)) if v}
    s = state["sim"]
    bars, _ = load_data(normal_tickers(s), state["interval"])
    train = evolve.training_data(bars, state["cuts"], s["universe"]["holdout"], state["rails"]["blocked"])
    if evolve.fingerprint(train) != state["fingerprint"]:
        raise SystemExit("The cached data changed since this run started (a new download?), so its scores would no "
                         "longer match.\nStart a new run with: python -m supertrader evolve")
    print(f"Resuming with {procs} workers.")
    if run_all(dirs, train, procs, overrides) and state["group"]:
        print_seeds(state["group"])


def cmd_show_champion(a, sim):
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    if state["summary_gen"] == state["gen"]:
        with open(os.path.join(run_dir, "summary.txt"), encoding="utf-8") as fh:
            print(fh.read())
    else:
        print(champion_text(state))


def cmd_final_test(a, sim):
    """The only command that shows test and held-out scores. Every call is logged as a peek."""
    run_dir = run_dir_of(a.run)
    state = evolve.load_state(run_dir)
    if not state["champion"]:
        raise SystemExit("This run has no champion yet.")
    total, this = tradelog.count_final_tests(state["run_id"])
    bars, _ = load_data(universe(state["sim"]), state["interval"])
    text, scores = final_test_report(state, bars, total + 1, this + 1)
    tradelog.log_final_test(state, scores, text)
    path = os.path.join(run_dir, f"final_test_{this + 1}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"{text}\n\nLogged as peek #{total + 1} in {tradelog.DB} (table evo_final_tests); saved in {path}.")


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

    f = sub.add_parser("final-test", help="score a run's champion on the test period and held-out stocks (logged)")
    f.add_argument("run", nargs="?", help="run id or folder (default: the newest in data/runs)")

    a = p.parse_args(argv)
    {"download": cmd_download, "backtest": cmd_backtest, "bench": cmd_bench, "evolve": cmd_evolve,
     "resume": cmd_resume, "show-champion": cmd_show_champion, "final-test": cmd_final_test}[a.cmd](a, load_sim())
