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
    entry_time TEXT, exit_time TEXT, qty INTEGER, entry_price REAL, exit_price REAL,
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
                metrics = {k: v for k, v in r.items() if k not in ("trade_list", "ticker", "group", "start", "end")}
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
