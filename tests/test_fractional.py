"""Fractional shares (Alpaca: DAY orders, no brackets). Sizes become exact, every rail still holds."""
import pytest

from helpers import COSTS, P, SLIP, bars, costs, day, flat, rails, stop_risk
from supertrader.backtest import run_backtest
from supertrader.costs import buy_fees, sell_fees

T = day("2025-03-03")
FRAC = costs(fractional_shares=True)


def test_expensive_stock_trades_only_with_fractions():
    # $700 stock, 2% stop: one share risks ~$15, more than the $10 max loss.
    b = bars(flat(T, 700.0), enter=[1])
    whole, none = run_backtest(b, "scripted", P, costs(), rails())
    frac, trades = run_backtest(b, "scripted", P, FRAC, rails())
    assert none == [] and whole["blocked"] == {"size": 1}
    q = trades[0]["qty"]
    risk, fees = stop_risk(700.0)
    assert 0 < q < 1
    assert q == pytest.approx((10 - fees) / risk, abs=1e-8)
    assert q * risk + fees <= 10                               # max loss still holds


def test_fractional_size_uses_the_whole_max_loss():
    b = bars(flat(T), enter=[1])
    _, trades = run_backtest(b, "scripted", P, FRAC, rails())
    q = trades[0]["qty"]
    risk, fees = stop_risk(100.0)
    assert q == pytest.approx((10 - fees) / risk, abs=1e-8)    # ~4.63 shares vs 4 whole ones
    assert 9.99 < q * risk + fees <= 10


@pytest.mark.parametrize("fractional", [False, True])
def test_a_stop_out_without_a_gap_never_loses_more_than_the_max_loss(fractional):
    # Real first/last-hour slippage this time: buy at 10:30, the stop is hit inside the 15:30 bar,
    # where slippage is 1.5x. Total loss, fees included, must stay within $10.
    rows = flat(T)
    rows[6] = (T[6], 100.0, 100.0, 97.0, 97.5)
    _, trades = run_backtest(bars(rows, enter=[0], edge=True), "scripted", P,
                             costs(fractional_shares=fractional), rails())
    t = trades[0]
    assert t["reason"] == "stop" and t["exit_time"] == T[6]
    assert -10 <= t["pnl"]
    if fractional:
        assert t["pnl"] < -9.9                                 # and the whole $10 is put to use


def test_fractional_still_respects_the_cash_buffer_and_settlement():
    # Max loss out of the way: the 75% position cap ($750) and settled cash decide.
    r = rails(max_loss_per_trade_usd=10_000, max_daily_loss_usd=100_000)
    b = bars(flat(day("2025-03-03") + day("2025-03-04")), enter=[0, 2, 8], exit=[1, 3])
    _, trades = run_backtest(b, "scripted", P, FRAC, r)
    first, second, third = (t["qty"] * t["entry_price"] for t in trades)
    assert first == pytest.approx(750, abs=0.01)
    assert second <= 1000 - 750 - 100 + 0.01                   # only settled cash above the $100 buffer
    assert third == pytest.approx(750, abs=0.01)               # next day the sale has settled


def test_buy_and_hold_buys_fractions_too():
    b = bars(flat(T, 700.0))
    m, _ = run_backtest(b, "scripted", P, FRAC, rails())
    fill = 700 * (1 + SLIP)
    n = int((900 - 0.01) / fill * 1e9) / 1e9                   # all cash above the buffer, minus the buy fee
    value = n * 700 * (1 - SLIP)
    pnl = value - sell_fees(n, value, COSTS["fees"]) - n * fill - buy_fees(n, COSTS["fees"])
    assert m["bh_return"] == pytest.approx(pnl / 1000)
