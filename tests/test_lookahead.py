"""Lookahead bias = using information from the future. In a backtest it makes a strategy look like a genius.

Two checks:
1. The engine fills a decision made at bar t's close at bar t+1's open (never at bar t's own prices).
2. Scramble every bar after some point. Everything decided before that point must stay identical:
   if it changed, some code was peeking at the future. The cheater test proves this check can fail.
"""
import numpy as np
import pytest

from helpers import P, SLIP, bars, costs, day, flat, rails, walk
from supertrader.backtest import run_backtest
from supertrader.strategies import STRATEGIES, random_params

REAL = sorted(STRATEGIES)   # collected before the scripted test strategy is added


def scramble_after(b, cut, seed):
    """Copy of the bars with every price from bar `cut` on replaced by a different random walk."""
    other = walk(len(b["close"]) // 7, seed)
    s = dict(b)
    for k in ("open", "high", "low", "close"):
        s[k] = np.concatenate([b[k][:cut], other[k][cut:]])
    return s


def test_signal_at_close_fills_at_next_open():
    rows = [(t, 100 + i, 101 + i, 99 + i, 100.5 + i) for i, t in enumerate(day("2025-03-03"))]
    b = bars(rows, enter=[2], exit=[4])
    _, trades = run_backtest(b, "scripted", P, costs(), rails())
    assert trades[0]["entry_time"] == b["time"][3]
    assert trades[0]["entry_price"] == pytest.approx(b["open"][3] * (1 + SLIP))
    assert trades[0]["exit_time"] == b["time"][5]
    assert trades[0]["exit_price"] == pytest.approx(b["open"][5] * (1 - SLIP))


def signals_change(name, signal_fn, seeds=range(25), cut=500):
    """True if scrambling bars after `cut` changes any signal at or before `cut`."""
    rng = np.random.default_rng(0)
    for seed in seeds:
        b = walk(100, seed)
        params = random_params(name, rng) if name in REAL else {}
        e1, x1 = signal_fn(b, params)
        e2, x2 = signal_fn(scramble_after(b, cut + 1, seed + 1000), params)
        if not (np.array_equal(e1[:cut + 1], e2[:cut + 1]) and np.array_equal(x1[:cut + 1], x2[:cut + 1])):
            return True
    return False


@pytest.mark.parametrize("name", REAL)
def test_strategy_signals_never_use_future_bars(name):
    assert not signals_change(name, STRATEGIES[name]["signals"])


def test_the_check_catches_a_cheating_strategy():
    def cheater(b, p):                       # peeks at the NEXT bar's close
        nxt = np.append(b["close"][1:], b["close"][-1])
        return nxt > b["close"], nxt < b["close"]
    assert signals_change("cheater", cheater)


@pytest.mark.parametrize("name", REAL)
def test_backtest_past_is_unchanged_when_the_future_changes(name):
    rng = np.random.default_rng(1)
    cut, total = 450, 0
    for seed in range(15):
        b = walk(100, seed)
        params = random_params(name, rng)
        params["take_profit_pct"] = max(params["take_profit_pct"], params["stop_pct"])   # let the rails allow trades
        cut_time = b["time"][cut]
        before = lambda trades: [t for t in trades if t["exit_time"] < cut_time]
        _, t1 = run_backtest(b, name, params, costs(), rails())
        _, t2 = run_backtest(scramble_after(b, cut, seed + 1000), name, params, costs(), rails())
        assert before(t1) == before(t2)
        total += len(before(t1))
    assert total > 0, "no trades happened, so the test checked nothing"


def test_end_of_period_cuts_off_the_strategys_view():
    # A run that ends at bar 4 must not depend on bars 4+ at all.
    b = bars(flat(day("2025-03-03")), enter=[1])
    s = dict(b, close=b["close"].copy())
    s["close"][4:] = 1.0
    assert run_backtest(b, "scripted", P, costs(), rails(), 0, 4) == run_backtest(s, "scripted", P, costs(), rails(), 0, 4)
