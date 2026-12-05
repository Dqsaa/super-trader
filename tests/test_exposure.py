"""Exposure stats (time in the market, share invested), buy & hold's drawdown, the fairer ratios, and the Part 1
backtest command hiding test/holdout unless --peek (which is logged)."""
from argparse import Namespace

import numpy as np
import pytest

from helpers import P, bars, costs, day, flat, rails, walk
from supertrader import cli
from supertrader.backtest import exposure, run_backtest

T = day("2025-03-03")


def test_time_in_market_and_share_invested_count_bar_closes_holding_a_position():
    # Signal at bar 1 -> buy at bar 2's open; exit signal at bar 4 -> sell at bar 5's open. Holding at 3 of 7 closes.
    m, trades = run_backtest(bars(flat(T), enter=[1], exit=[4]), "scripted", P, costs(), rails())
    t = trades[0]
    assert m["time_in_market"] == pytest.approx(3 / 7)
    assert m["avg_invested"] == pytest.approx(3 / 7 * t["qty"] * 100 / 1000, rel=2e-3)   # equity ~ $1,000 (costs)
    assert m["bh_time_in_market"] == 1.0


def test_buy_and_hold_drawdown_and_share_invested():
    closes = [100, 90, 80, 90, 100, 100, 100]
    rows = [(t, o, max(o, c), min(o, c), c) for t, o, c in zip(T, [100] + closes[:-1], closes)]
    m, _ = run_backtest(bars(rows), "scripted", P, costs(fractional_shares=True), rails())
    assert 0.85 < m["bh_avg_invested"] < 0.91        # ~90% in (10% cash buffer), a bit less while the price is down
    assert m["bh_max_drawdown"] == pytest.approx(0.18, abs=0.005)     # 90% invested x a 20% fall
    assert m["trades"] == 0 and m["time_in_market"] == 0 and m["avg_invested"] == 0


def test_fair_ratios_are_ratios_of_averages():
    row = lambda ret, inv, dd: {"after_tax_return": ret, "avg_invested": inv, "max_drawdown": dd, "time_in_market": 0.5,
                                "bh_after_tax_return": 0.10, "bh_avg_invested": 0.9, "bh_max_drawdown": 0.2,
                                "bh_time_in_market": 1.0}
    e = exposure([row(0.02, 0.1, 0.01), row(0.04, 0.3, 0.03)])
    assert e["bot"]["per_dollar"] == pytest.approx(0.03 / 0.2) and e["bot"]["ret_dd"] == pytest.approx(0.03 / 0.02)
    assert e["bh"]["per_dollar"] == pytest.approx(0.10 / 0.9) and e["bh"]["in_market"] == 1.0
    assert np.isnan(exposure([row(0.0, 0.0, 0.0)])["bot"]["per_dollar"])     # never invested: n/a, not a crash


def test_backtest_command_hides_test_and_holdout_unless_peek_and_logs_every_peek(monkeypatch, capsys):
    data = {s: walk(150, i) for i, s in enumerate(["AAA", "BBB", "HOLD"])}
    sim = {**costs(), "train_frac": 0.7, "universe": {"holdout": ["HOLD"]}, "rails_pct_of_budget": {},
           "evolution": {"val_frac": 0.25, "fitness": {"r_cap": 5.0, "min_trades": 3, "few_trades_penalty": 3.0}}}
    sim["fees"]["_checked_on"] = "today"
    peeks = []
    monkeypatch.setattr(cli, "load_data", lambda tickers, interval: (data, data["AAA"]["time"]))
    monkeypatch.setattr(cli, "load_rails", lambda pct: rails())
    monkeypatch.setattr(cli.tradelog, "count_final_tests", lambda run_id, db=None: (len(peeks), len(peeks)))
    monkeypatch.setattr(cli.tradelog, "log_final_test", lambda *a: peeks.append(a))
    args = lambda peek: Namespace(strategy="ma_cross", params="", interval="1h", tickers=["X"], no_log=True, peek=peek)

    cli.cmd_backtest(args(False), sim)
    out = capsys.readouterr().out
    assert "\nTRAIN" in out and "\nTEST" not in out and "HOLD" not in out and "--peek" in out
    assert peeks == []

    cli.cmd_backtest(args(True), sim)
    out = capsys.readouterr().out
    assert "\nTEST" in out and "HOLDOUT" in out and "PEEK #1" in out
    assert len(peeks) == 1 and peeks[0][0] == "backtest" and peeks[0][3]["test_fitness"] is not None
