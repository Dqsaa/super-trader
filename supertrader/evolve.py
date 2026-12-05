"""Part 2: run the genetic algorithm (ga.py) with multiprocessing, checkpoints and logs.

What keeps evolution honest (tests/test_evolve.py checks each point):
  * training_data() gives evolution a COPY of each normal stock, cut off before the test period.
    Held-out stocks are left out completely. Nothing else ever reaches the evolution loop.
  * Fitness uses only the train slice. The validation slice (the newest part of the training period)
    is only used to pick the champion: every generation the best bot of each species takes the
    validation "exam", and the champion is the best exam result of the whole run (not the last
    generation, which may have started memorizing the training data). If the best exam score hasn't
    improved for `patience` generations, the run stops early.
  * period_rows() is the only code that can touch test and holdout data, and only the separate
    `final-test` command asks it for them (every call is logged as a "peek").

Every stock is split on the same dates (taken from SPY):
  |------------- train -------------|--- validation ---|-------- test --------|
  start                            val                test                    end
  Held-out stocks: only their test part is used, by final-test.
"""
import csv
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import signal
import time

import numpy as np

from . import ga, tradelog
from .backtest import run_backtest
from .rails import make_rails
from .strategies import check_params

PERIODS = ("train", "validation", "test", "holdout")
TRAIN_VAL = ("train", "validation")
VERSION = 3              # bump when the meaning of a checkpoint changes (= the fitness version):
#   1: old money fitness (can't be loaded); 2: expectancy in R; 3: R capped per trade + a bigger few-trades penalty.
LOADABLE = (2, 3)        # v2 and v3 differ only in frozen settings (no r_cap, penalty 1R), so v2 runs still score as before
CTRL_C = "you pressed Ctrl+C"


def cut_times(ref, sim):
    """The dates that split every stock (see the timeline above), from the reference times (SPY)."""
    n, train = len(ref), sim["train_frac"]
    return {"start": str(ref[0]), "val": str(ref[int(n * train * (1 - sim["evolution"]["val_frac"]))]),
            "test": str(ref[int(n * train)])}


def with_window(sim, cuts):
    """A copy of sim whose fitness settings know how long the training window is (calendar days): min_trades is
    for a window that long, shorter windows (validation, test) need proportionally fewer trades."""
    d = lambda k: datetime.date.fromisoformat(cuts[k][:10])
    fit = sim["evolution"]["fitness"] | {"min_trades_days": (d("val") - d("start")).days}
    return sim | {"evolution": sim["evolution"] | {"fitness": fit}}


def windows(times, cuts):
    """(start, val, test, end) bar indexes for one stock."""
    s, v, t = (int(np.searchsorted(times, cuts[k])) for k in ("start", "val", "test"))
    return s, v, t, len(times)


def training_data(bars, cuts, holdout, blocked=()):
    """Everything evolution may see: the normal stocks, each COPIED only up to the test cut (later bars
    don't exist in its memory at all), with its train and validation windows. Held-out stocks are skipped,
    and so are stocks with no training bars (listed after the validation cut)."""
    out = {}
    for sym, b in bars.items():
        s, v, t, _ = windows(b["time"], cuts)
        if sym in holdout or sym in blocked or v - s < 2:
            continue
        out[sym] = {"bars": {k: x[:t].copy() if isinstance(x, np.ndarray) else x for k, x in b.items()},
                    "train": (s, v), "val": (v, t)}
    if not out:
        raise SystemExit("No stock has training data: check the data cache and train_frac.")
    return out


def fingerprint(train):
    """A short hash of the training data, so `resume` can refuse if the data cache changed in between."""
    h = hashlib.sha256()
    for sym in sorted(train):
        b = train[sym]["bars"]
        h.update(f"{sym}{b['time'][0]}{b['time'][-1]}".encode())
        for k in ("open", "high", "low", "close", "adv"):
            h.update(b[k].tobytes())
    return h.hexdigest()[:16]


# ---- scoring: each worker process gets the training data once, then scores many bots --------------------
_W = {}


def _init(train, sim, rails):
    _W.update(train=train, sim=sim, rails=rails)


def _worker_init(train, sim, rails):
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C is the main process's job: it stops cleanly
    _init(train, sim, rails)


def _job(job):
    """One exam: a bot's fitness on one window ('train' or 'val') of every training stock."""
    strategy, params, window = job
    rows = [run_backtest(d["bars"], strategy, params, _W["sim"], _W["rails"], *d[window])[0]
            for d in _W["train"].values() if d[window][1] - d[window][0] >= 2]
    return ga.fitness(rows, _W["sim"]["evolution"]["fitness"], _W["sim"]["account"]["tax_rate"])


def _score(bots, window, field, pool, procs):
    """Set bot[field] = its fitness on `window`, in parallel when there's a pool (results keep their order)."""
    jobs = [(b["strategy"], b["params"], window) for b in bots]
    if pool:
        res = pool.map_async(_job, jobs, chunksize=max(1, len(jobs) // (procs * 4)))
        while not res.ready():
            res.wait(0.5)         # short waits, so Ctrl+C is noticed on Windows too (a long wait can ignore it)
        res = res.get()
    else:
        res = list(map(_job, jobs))
    for b, f in zip(bots, res):
        b[field] = f


def score_bots(state, bots, train, processes=1):
    """Set each bot's training fitness ("fitness") and validation score ("val") with the run's frozen settings,
    in parallel when processes > 1. For reports after a run (gene sensitivity, consensus bots): training data only."""
    sim, rails = state["sim"], make_rails(state["rails"])
    pool = mp.get_context("spawn").Pool(processes, _worker_init, (train, sim, rails)) if processes > 1 else None
    if pool is None:
        _init(train, sim, rails)
    try:
        _score(bots, "train", "fitness", pool, processes)
        _score(bots, "val", "val", pool, processes)
    finally:
        if pool:
            pool.terminate()
    return bots


# ---- run state: everything needed to resume, saved as JSON after every generation -----------------------
def new_state(run_id, sim, rails, cuts, fp, interval, seed, population, generations, hours, group=None):
    """A fresh run. group: shared by the runs of one `evolve --seeds N` batch (None for a single run)."""
    rng = np.random.default_rng(seed)
    sim = with_window(sim, cuts)
    return {"version": VERSION, "run_id": run_id, "group": group,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "interval": interval, "seed": seed, "population_size": population,
            "max_generations": generations, "hours": hours, "cuts": cuts, "fingerprint": fp,
            # Frozen copies: a resumed run keeps the settings it started with, even if the config files change.
            "sim": sim, "rails": {**rails, "blocked": sorted(rails["blocked"])},
            "gen": 0, "evals": 0, "val_evals": 0, "elapsed": 0.0, "summary_gen": None,
            "population": ga.initial_population(population, sim["evolution"]["species"], rng,
                                                sim["evolution"].get("fixed_genes")),
            "rng": rng.bit_generator.state, "champion": None, "hall_of_fame": []}


def save_state(run_dir, state):
    """Write the checkpoint atomically: a crash in the middle of writing leaves the previous one intact."""
    tmp = os.path.join(run_dir, "checkpoint.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, os.path.join(run_dir, "checkpoint.json"))


def load_state(run_dir):
    with open(os.path.join(run_dir, "checkpoint.json"), encoding="utf-8") as fh:
        state = json.load(fh)
    if state.get("version") not in LOADABLE:
        raise SystemExit(f"{run_dir} was made by an older version of the code (a different fitness), so it "
                         f"can't be resumed or tested. Start a new run.")
    for b in state["population"] + state["hall_of_fame"] + [state["champion"] or {"strategy": None}]:
        if b["strategy"]:      # a gene added since the run started gets its default (take_profit_on: on, as before)
            b["params"] = check_params(b["strategy"], b["params"])
    return state


def fitness_label(state):
    """Which fitness a run uses, from its frozen settings, e.g. 'fitness v3 (R capped at +5R per trade, ...)'.
    Fitness numbers of runs with different versions can't be compared."""
    fit = state["sim"]["evolution"]["fitness"]
    cap, days = fit.get("r_cap"), fit.get("min_trades_days")
    return (f"fitness v{state['version']} (R {'not capped' if cap is None else f'capped at +{cap:g}R per trade'}, "
            f"few-trades penalty up to {fit['few_trades_penalty']:g}R under {fit['min_trades']} trades"
            + (f" per {days} days, scaled to each window's length)" if days else ")"))


def stop_reason(state):
    """Why the run should stop now, or None to keep going."""
    patience, champ = state["sim"]["evolution"].get("patience"), state["champion"]
    if state["max_generations"] is not None and state["gen"] >= state["max_generations"]:
        return f"it reached {state['max_generations']} generations"
    if state["hours"] is not None and state["elapsed"] >= state["hours"] * 3600:
        return f"it used its {state['hours']:g} hours"
    if patience and champ and state["gen"] - champ["gen"] >= patience:
        return f"the best validation score hadn't improved for {patience} generations (early stop)"
    return None


def evolve(state, run_dir, train, processes=1, db=tradelog.DB):
    """Run generations until the run's limit, an early stop, or Ctrl+C. After each generation: a log row
    (CSV + SQLite), then the checkpoint. Returns (state, why it stopped). Resuming = calling this again with
    a loaded state."""
    os.makedirs(run_dir, exist_ok=True)
    sim, evo = state["sim"], state["sim"]["evolution"]
    species, rails = evo["species"], make_rails(state["rails"])
    save_state(run_dir, state)
    _trim_csv(run_dir, state["gen"])
    tradelog.trim_generations(state["run_id"], state["gen"], db)
    tradelog.save_evo_run(state, db=db)
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    pool = mp.get_context("spawn").Pool(processes, _worker_init, (train, sim, rails)) if processes > 1 else None
    if pool is None:
        _init(train, sim, rails)
    try:
        while not stop_reason(state):
            t0 = time.perf_counter()
            pop = state["population"]
            todo = [b for b in pop if "fitness" not in b]           # elites keep the score they already have
            _score(todo, "train", "fitness", pool, processes)
            ranked = sorted(pop, key=lambda b: -b["fitness"])
            bests = {}
            for b in ranked:                                        # the best bot of each species...
                bests.setdefault(b["strategy"], b)
            exam = [b for b in bests.values() if "val" not in b]
            _score(exam, "val", "val", pool, processes)             # ...takes the validation exam
            gen, champ = state["gen"] + 1, state["champion"]
            for b in bests.values():
                if champ is None or b["val"] > champ["val"]:
                    champ = {k: b[k] for k in ("strategy", "params", "fitness", "val")} | {"gen": gen}
            row = {"gen": gen, "elapsed_s": 0.0, "evals": state["evals"] + len(todo),
                   "best_fitness": ranked[0]["fitness"], "median_fitness": float(np.median([b["fitness"] for b in pop])),
                   "best_val": ranked[0]["val"], "champion_val": champ["val"], "champion_gen": champ["gen"],
                   "diversity": round(ga.diversity(pop, species), 4),
                   "best_strategy": ranked[0]["strategy"], "best_params": json.dumps(ranked[0]["params"])}
            for s in species:
                b = bests.get(s)
                row |= {f"{s}_count": sum(x["strategy"] == s for x in pop),
                        f"{s}_best": b and b["fitness"], f"{s}_val": b and b["val"]}
            state.update(gen=gen, evals=row["evals"], val_evals=state["val_evals"] + len(exam),
                         champion=champ, hall_of_fame=ga.update_hall_of_fame(state["hall_of_fame"], pop,
                                                                             evo["hall_of_fame"], gen),
                         population=ga.next_generation(pop, state["population_size"], evo, rng),
                         rng=rng.bit_generator.state, elapsed=state["elapsed"] + time.perf_counter() - t0)
            row["elapsed_s"] = round(state["elapsed"], 1)
            _log(run_dir, db, state, row, species)      # log first: a crash before the checkpoint gets trimmed on resume
            save_state(run_dir, state)
            print(_progress(row, champ, time.perf_counter() - t0, species, evo.get("patience")), flush=True)
        return state, stop_reason(state)
    except KeyboardInterrupt:
        return load_state(run_dir), CTRL_C      # the checkpoint on disk is always a whole generation
    finally:
        if pool:
            pool.terminate()


def _log(run_dir, db, state, row, species):
    path = os.path.join(run_dir, "generations.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    with open(os.path.join(run_dir, "hall_of_fame.json"), "w", encoding="utf-8") as fh:
        json.dump(state["hall_of_fame"], fh, indent=1)
    tradelog.save_generation(state["run_id"], row, species, state["hall_of_fame"], db)


def _trim_csv(run_dir, gen):
    """Drop CSV rows after `gen` (logged just before a crash, but missing from the checkpoint)."""
    path = os.path.join(run_dir, "generations.csv")
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and int(rows[-1]["gen"]) > gen:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(r for r in rows if int(r["gen"]) <= gen)


def _progress(row, champ, secs, species, patience):
    counts = " ".join(f"{s} {row[s + '_count']}" for s in species)
    stall = row["gen"] - champ["gen"]
    warn = (f"  <- val flat {stall}{f'/{patience}' if patience else ''} gens while train rose: memorizing?"
            if stall >= 10 and row["best_fitness"] > champ["fitness"] else "")
    return (f"gen {row['gen']:4d} | train best {row['best_fitness']:+.3f}R median {row['median_fitness']:+.3f}R | "
            f"val {row['best_val']:+.3f}R (champion {champ['val']:+.3f}R from gen {champ['gen']}) | {counts} | "
            f"diversity {row['diversity']:.2f} | {secs:.1f}s{warn}")


# ---- the end of a run ------------------------------------------------------------------------------------
def period_rows(state, bars, strategy, params, periods=PERIODS):
    """Backtest one bot on the given periods: {period: [metrics per stock, with avg_position added]}.
    Only the final-test command asks for test and holdout; run summaries pass training data and TRAIN_VAL."""
    sim, rails = state["sim"], make_rails(state["rails"])
    holdout = set(sim["universe"]["holdout"])
    out = {p: [] for p in periods}
    for sym, b in bars.items():
        s, v, t, e = windows(b["time"], state["cuts"])
        if sym in rails["blocked"] or (sym not in holdout and v - s < 2):
            continue
        parts = [("holdout", t, e)] if sym in holdout else [("train", s, v), ("validation", v, t), ("test", t, e)]
        for p, a, z in parts:
            if p in periods and z - a >= 2:
                m, trades = run_backtest(b, strategy, params, sim, rails, a, z)
                m["avg_position"] = float(np.mean([t["qty"] * t["entry_price"] for t in trades])) if trades else 0.0
                out[p].append(m)
    return out


def save_summary(run_dir, state, text, db=tradelog.DB):
    """The end-of-run summary (training + validation only) -> summary.txt and SQLite."""
    state["summary_gen"] = state["gen"]
    save_state(run_dir, state)
    with open(os.path.join(run_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    tradelog.save_evo_run(state, text, db)
