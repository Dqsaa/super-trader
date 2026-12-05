"""Command line:  python -m supertrader download | backtest | bench   (add -h to any for help)."""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from . import data, tradelog
from .backtest import evaluate, run_backtest, split_points, summarize
from .rails import load_rails
from .strategies import STRATEGIES, check_params, random_params

SIM = os.path.join("config", "sim.json")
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


def print_report(rows, strategy, params, interval, sim):
    acct = sim["account"]
    print(f"\n{strategy} on {interval} bars: " + " ".join(f"{k}={v:g}" for k, v in params.items()))
    print(f"Costs: slippage >= {sim['slippage']['base_pct']}%/side (wider for thin stocks and the first/last hour); "
          f"SEC/TAF/CAT fees (checked {sim['fees']['_checked_on']}).\n"
          f"Cash account T+1 settlement: {'ON' if acct['cash_settlement'] else 'OFF'}. "
          f"flat_by: {'ON' if acct['flat_by_enabled'] else 'OFF'}. Tax on profits: {acct['tax_rate']:.0%}. "
          f"Buy & hold (B&H) pays the same costs and taxes.\n")
    head = (f"{'':8}{'period':23}{'stocks':>6}{'return':>8}{'B&H':>10}{'vs B&H':>10}{'  | after tax':>13}{'B&H':>10}"
            f"{'vs B&H':>10}{'maxDD':>7}{'trades':>7}{'win%':>6}{'costs':>11}{'beat B&H':>9}")
    print(head)
    summary = summarize(rows)
    for g, s in summary.items():
        print(f"{g:8}{s['start'][:10] + '..' + s['end'][:10]:23}{s['tickers']:>6}{pct(s['total_return']):>8}"
              f"{pct(s['bh_return']):>10}{pct(s['vs_bh']):>10}{'  | ' + pct(s['after_tax_return']):>13}"
              f"{pct(s['bh_after_tax_return']):>10}{pct(s['vs_bh_after_tax']):>10}{s['max_drawdown']:>7.1%}"
              f"{s['trades']:>7}{s['win_rate']:>6.0%}{'$' + format(s['costs_paid'], ',.2f'):>11}"
              f"{str(s['beat_bh']) + '/' + str(s['tickers']):>9}")
    print("(returns and drawdown are averages per stock; 'beat B&H' counts stocks beating B&H after tax)")
    for g, s in summary.items():
        extra = []
        if s["blocked"]:
            extra.append("entries blocked by rails: " + ", ".join(f"{k} {v}" for k, v in sorted(s["blocked"].items())))
        if s["gap_overshoots"]:
            extra.append(f"{s['gap_overshoots']} trades lost more than the max loss (price gapped past the stop)")
        if extra:
            print(f"{g}: " + "; ".join(extra))
    print(f"\nPer stock, newest period (test + holdout):\n{'':8}{'return':>8}{'B&H':>8}{'after tax':>10}"
          f"{'B&H tax':>9}{'maxDD':>7}{'trades':>7}{'win%':>6}")
    for r in sorted((r for r in rows if r["group"] != "train"), key=lambda r: -r["vs_bh_after_tax"]):
        tag = " (holdout)" if r["group"] == "holdout" else ""
        print(f"{r['ticker']:8}{pct(r['total_return']):>8}{pct(r['bh_return']):>8}{pct(r['after_tax_return']):>10}"
              f"{pct(r['bh_after_tax_return']):>9}{r['max_drawdown']:>7.1%}{r['trades']:>7}{r['win_rate']:>6.0%}{tag}")
    print("\n" + WARNING)


def cmd_download(a, sim):
    data.download(a.tickers or universe(sim))
    print("\n" + WARNING)


def cmd_backtest(a, sim):
    rails = load_rails()
    params = check_params(a.strategy, parse_params(a.params))
    bars, ref = load_data(a.tickers or universe(sim), a.interval)
    rows = evaluate(bars, ref, a.strategy, params, sim, rails, set(sim["universe"]["holdout"]), sim["train_frac"])
    print_report(rows, a.strategy, params, a.interval, sim)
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
    rails = load_rails()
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

    a = p.parse_args(argv)
    {"download": cmd_download, "backtest": cmd_backtest, "bench": cmd_bench}[a.cmd](a, load_sim())
