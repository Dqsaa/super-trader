import numpy as np
import pytest

from helpers import COSTS, P, SLIP, bars, costs, day, flat, rails
from supertrader.backtest import after_tax, run_backtest
from supertrader.costs import buy_fees, sell_fees, slippage_pct

FEES, SL = COSTS["fees"], COSTS["slippage"]


def test_sell_fees_are_sec_taf_cat_each_rounded_up():
    # 100 shares at $50 = $5,000. SEC 5000 x 0.0000206 = $0.103 -> $0.11; TAF 100 x 0.000195 = $0.0195 -> $0.02;
    # CAT 100 x 0.000003 = $0.0003 -> $0.01.
    assert sell_fees(100, 5000.0, FEES) == pytest.approx(0.14)


def test_taf_is_capped_per_trade():
    # 1,000,000 shares at $1: SEC $20.60, TAF $195 capped to $9.79, CAT $3.00
    assert sell_fees(1_000_000, 1_000_000.0, FEES) == pytest.approx(20.60 + 9.79 + 3.00)


def test_buys_pay_only_the_cat_fee():
    assert buy_fees(100, FEES) == pytest.approx(0.01)
    assert buy_fees(10_000, FEES) == pytest.approx(0.03)
    assert buy_fees(0, FEES) == 0.0


def test_slippage_widens_for_thin_stocks_and_edge_hours_never_below_base():
    adv = np.array([5e10, 1e8, 1e8, 0.0, np.nan, 1e6])
    edge = np.array([False, False, True, False, False, False])
    s = slippage_pct(adv, edge, SL)
    assert s[0] == pytest.approx(0.001)                    # very liquid: the base 0.1%
    assert s[1] == pytest.approx(0.001 * np.sqrt(10))      # 10x thinner than "liquid": sqrt(10) x base
    assert s[2] == pytest.approx(0.001 * np.sqrt(10) * 1.5)
    assert s[3] == s[4] == s[5] == pytest.approx(0.005)    # unknown or tiny volume: worst case (5x cap)
    assert (s >= 0.001).all()


def test_round_trip_on_a_flat_price_loses_exactly_the_costs():
    # Price never moves from 100. Buy at 100 x 1.001, sell at 100 x 0.999.
    b = bars(flat(day("2025-03-03")), enter=[1], exit=[3])
    m, trades = run_backtest(b, "scripted", P, costs(), rails())
    t = trades[0]
    q = t["qty"]
    assert t["entry_price"] == pytest.approx(100 * (1 + SLIP))
    assert t["exit_price"] == pytest.approx(100 * (1 - SLIP))
    expected = q * 100 * (1 - SLIP) - sell_fees(q, q * 100 * (1 - SLIP), FEES) - q * 100 * (1 + SLIP) - buy_fees(q, FEES)
    assert t["pnl"] == pytest.approx(expected)
    assert m["total_return"] == pytest.approx(expected / 1000)
    assert m["costs_paid"] == pytest.approx(-expected)


def test_buy_and_hold_pays_the_same_costs():
    # Flat price: buy & hold should lose exactly its costs. 900 / 100.1 -> 8 shares.
    b = bars(flat(day("2025-03-03")))
    m, _ = run_backtest(b, "scripted", P, costs(), rails())
    value = 8 * 100 * (1 - SLIP)
    pnl = value - sell_fees(8, value, FEES) - 8 * 100 * (1 + SLIP) - buy_fees(8, FEES)
    assert m["bh_return"] == pytest.approx(pnl / 1000)


def test_after_tax_only_taxes_profits():
    assert after_tax(0.10, 0.25) == pytest.approx(0.075)
    assert after_tax(-0.10, 0.25) == -0.10
