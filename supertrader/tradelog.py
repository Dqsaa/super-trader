"""Save backtest runs and every simulated trade to SQLite, for the future dashboard."""
import datetime
import json
import os
import sqlite3

DB = os.path.join("data", "trades.sqlite")
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, created TEXT, strategy TEXT, params TEXT, interval TEXT,
    ticker TEXT, period TEXT, start_time TEXT, end_time TEXT, metrics TEXT);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id), ticker TEXT,
    entry_time TEXT, exit_time TEXT, qty REAL, entry_price REAL, exit_price REAL,
    pnl REAL, fees REAL, slippage REAL, exit_reason TEXT);
"""


def save(rows, strategy, params, interval, db=DB):
    """One `runs` row per (ticker, period) from backtest.evaluate, plus its trades. Returns trades written."""
    os.makedirs(os.path.dirname(db) or ".", exist_ok=True)
    created = datetime.datetime.now().isoformat(timespec="seconds")
    con = sqlite3.connect(db)
    try:
        with con:      # one transaction: all rows are saved, or none
            con.executescript(SCHEMA)
            n = 0
            for r in rows:
                metrics = {k: v for k, v in r.items() if k not in ("trade_list", "rs", "ticker", "group", "start", "end")}
                run_id = con.execute(
                    "INSERT INTO runs (created, strategy, params, interval, ticker, period, start_time, end_time, metrics)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (created, strategy, json.dumps(params), interval, r["ticker"], r["group"],
                     r["start"], r["end"], json.dumps(metrics))).lastrowid
                con.executemany(
                    "INSERT INTO trades (run_id, ticker, entry_time, exit_time, qty, entry_price, exit_price,"
                    " pnl, fees, slippage, exit_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, r["ticker"], str(t["entry_time"]), str(t["exit_time"]), t["qty"], t["entry_price"],
                      t["exit_price"], t["pnl"], t["fees"], t["slippage"], t["reason"]) for t in r["trade_list"]])
                n += len(r["trade_list"])
        return n
    finally:
        con.close()


# ---- evolution runs (Part 2) --------------------------------------------------------------------------
EVO_SCHEMA = """
CREATE TABLE IF NOT EXISTS evo_runs (
    run_id TEXT PRIMARY KEY, created TEXT, interval TEXT, seed INTEGER, population INTEGER,
    settings TEXT, champion TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS evo_generations (
    run_id TEXT, gen INTEGER, elapsed_s REAL, evals INTEGER, best_fitness REAL, median_fitness REAL,
    best_val REAL, champion_val REAL, champion_gen INTEGER, diversity REAL, best_strategy TEXT, best_params TEXT,
    PRIMARY KEY (run_id, gen));
CREATE TABLE IF NOT EXISTS evo_species (
    run_id TEXT, gen INTEGER, species TEXT, count INTEGER, best_fitness REAL, best_val REAL,
    PRIMARY KEY (run_id, gen, species));
CREATE TABLE IF NOT EXISTS evo_hall_of_fame (
    run_id TEXT, rank INTEGER, strategy TEXT, params TEXT, fitness REAL, val REAL, generation INTEGER,
    PRIMARY KEY (run_id, rank));
CREATE TABLE IF NOT EXISTS evo_final_tests (
    id INTEGER PRIMARY KEY, time TEXT, run_id TEXT, strategy TEXT, params TEXT,
    test_fitness REAL, holdout_fitness REAL, test_after_tax REAL, holdout_after_tax REAL, report TEXT);
"""
GEN_COLS = ["gen", "elapsed_s", "evals", "best_fitness", "median_fitness", "best_val", "champion_val",
            "champion_gen", "diversity", "best_strategy", "best_params"]


def _evo(db, fn):
    """Run fn(connection) in one transaction on the evolution tables; returns what fn returns."""
    os.makedirs(os.path.dirname(db) or ".", exist_ok=True)
    con = sqlite3.connect(db)
    try:
        with con:
            con.executescript(EVO_SCHEMA)
            for table in ("evo_runs", "evo_final_tests"):    # added later: older databases get the column (NULL = v1/v2)
                if "fitness_version" not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN fitness_version INTEGER")
            return fn(con)
    finally:
        con.close()


def save_evo_run(state, report=None, db=DB):
    _evo(db, lambda con: con.execute(
        "INSERT OR REPLACE INTO evo_runs (run_id, created, interval, seed, population, settings, champion, report,"
        " fitness_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (state["run_id"], state["created"], state["interval"], state["seed"], state["population_size"],
         json.dumps(state["sim"]["evolution"]), json.dumps(state["champion"]), report, state["version"])))


def save_generation(run_id, row, species, hof, db=DB):
    """One generation's stats, its per-species stats, and the current hall of fame."""
    def fn(con):
        con.execute(f"INSERT OR REPLACE INTO evo_generations (run_id, {', '.join(GEN_COLS)}) "
                    f"VALUES ({', '.join('?' * (len(GEN_COLS) + 1))})", [run_id] + [row[c] for c in GEN_COLS])
        con.executemany("INSERT OR REPLACE INTO evo_species VALUES (?, ?, ?, ?, ?, ?)",
                        [(run_id, row["gen"], s, row[f"{s}_count"], row[f"{s}_best"], row[f"{s}_val"]) for s in species])
        con.execute("DELETE FROM evo_hall_of_fame WHERE run_id = ?", (run_id,))
        con.executemany("INSERT INTO evo_hall_of_fame VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [(run_id, i + 1, b["strategy"], json.dumps(b["params"]), b["fitness"], b.get("val"), b["gen"])
                         for i, b in enumerate(hof)])
    _evo(db, fn)


def trim_generations(run_id, gen, db=DB):
    """Forget generations after `gen` (logged just before a crash, but missing from the checkpoint)."""
    def fn(con):
        for table in ("evo_generations", "evo_species"):
            con.execute(f"DELETE FROM {table} WHERE run_id = ? AND gen > ?", (run_id, gen))
    _evo(db, fn)


def count_final_tests(run_id, db=DB):
    """(peeks at test/holdout so far in total, peeks at this run id). Every peek counts: final-test on a champion
    or a consensus bot, and `backtest --peek` (run_id 'backtest')."""
    return _evo(db, lambda con: con.execute(
        "SELECT COUNT(*), COALESCE(SUM(run_id = ?), 0) FROM evo_final_tests", (run_id,)).fetchone())


def log_final_test(run_id, bot, version, scores, report, db=DB):
    """Record one peek: when, what (a run id, '<batch>-consensus-<letter>' or 'backtest'), which bot, the fitness
    version its scores use, and its test/holdout scores."""
    _evo(db, lambda con: con.execute(
        "INSERT INTO evo_final_tests (time, run_id, strategy, params, test_fitness, holdout_fitness, test_after_tax,"
        " holdout_after_tax, report, fitness_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (datetime.datetime.now().isoformat(timespec="seconds"), run_id, bot["strategy"],
         json.dumps(bot["params"]), scores["test_fitness"], scores["holdout_fitness"], scores["test_after_tax"],
         scores["holdout_after_tax"], report, version)))


# ---- portfolio research: the multiple-testing count ----------------------------------------------------------
def _pf(db, fn):
    os.makedirs(os.path.dirname(db) or ".", exist_ok=True)
    con = sqlite3.connect(db)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS pf_trials (strategy TEXT, settings TEXT, first_run TEXT, runs INTEGER,"
                        " PRIMARY KEY (strategy, settings))")
            if "kind" not in {r[1] for r in con.execute("PRAGMA table_info(pf_trials)")}:   # added 2026-12-06
                con.execute("ALTER TABLE pf_trials ADD COLUMN kind TEXT DEFAULT 'strategy'")
            return fn(con)
    finally:
        con.close()


def record_trial(strategy, settings, db=None, kind="strategy"):
    """Count one run on research data (every combination ever tried stays counted). kind 'strategy' = a strategy/
    setting combination one could pick; 'robustness' = the same strategy re-scored under other assumptions (costs,
    survivorship). Both are recorded; reports show both counts."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    _pf(db or DB, lambda con: con.execute(
        "INSERT INTO pf_trials (strategy, settings, first_run, runs, kind) VALUES (?, ?, ?, 1, ?) "
        "ON CONFLICT (strategy, settings) DO UPDATE SET runs = runs + 1", (strategy, settings, now, kind)))


def count_trials(db=None, kind="strategy"):
    """How many different combinations of this kind have been tried on research data."""
    return _pf(db or DB, lambda con: con.execute("SELECT COUNT(*) FROM pf_trials WHERE COALESCE(kind, 'strategy') = ?",
                                                 (kind,)).fetchone()[0])
