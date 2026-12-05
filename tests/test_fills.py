"""How stops and targets fill. Entry: signal at bar 0 -> buy at bar 1's open (100 x 1.001 = 100.1).
Stop 2% below the fill = 98.098, target 4% above = 104.104."""
import pytest

from helpers import P, SLIP, bars, costs, day, rails
from supertrader.backtest import run_backtest

T = day("2025-03-03")
FILL = 100 * (1 + SLIP)
STOP, TARGET = FILL * 0.98, FILL * 1.04


def trade(bar2, params=P):
    rows = [(T[0], 100, 100, 100, 100), (T[1], 100, 100, 100, 100), (T[2], *bar2), (T[3], 100, 100, 100, 100)]
    m, trades = run_backtest(bars(rows, enter=[0]), "scripted", params, costs(), rails())
    return m, trades[0]


def test_gap_down_through_the_stop_fills_at_the_open_not_the_stop():
    m, t = trade((90, 91, 89, 90))
    assert t["reason"] == "stop_gap"
    assert t["exit_price"] == pytest.approx(90 * (1 - SLIP))
    assert m["gap_overshoots"] == 1          # lost more than the $10 max loss: reported, not hidden


def test_gap_up_through_the_target_fills_at_the_open():
    _, t = trade((110, 111, 109, 110))
    assert t["reason"] == "target_gap"
    assert t["exit_price"] == pytest.approx(110 * (1 - SLIP))


def test_bar_touching_both_stop_and_target_counts_as_the_stop():
    _, t = trade((100, 106, 97, 100))
    assert t["reason"] == "stop"
    assert t["exit_price"] == pytest.approx(STOP * (1 - SLIP))


def test_target_only():
    _, t = trade((100, 106, 99, 105))
    assert t["reason"] == "target"
    assert t["exit_price"] == pytest.approx(TARGET * (1 - SLIP))


def test_stop_only():
    _, t = trade((100, 100.5, 97, 98))
    assert t["reason"] == "stop"
    assert t["exit_price"] == pytest.approx(STOP * (1 - SLIP))


def test_take_profit_switched_off_never_sells_at_a_target():
    off = dict(P, take_profit_on=False)
    for bar2 in ((100, 106, 99, 105), (110, 111, 109, 110)):      # touches the target / gaps right past it
        _, t = trade(bar2, off)
        assert t["reason"] == "end"                              # held to the end of the data instead
