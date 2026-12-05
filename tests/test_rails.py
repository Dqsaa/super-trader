"""The risk rails from trader/config.json must hold for every bot, whatever its genes say."""
import pytest

from helpers import P, bars, costs, day, flat, rails, stop_risk
from supertrader.backtest import run_backtest
from supertrader.rails import make_rails

QUARTERS = [f"{h:02d}:{m:02d}" for h in range(10, 13) for m in (0, 15, 30, 45)]   # 12 bars, 10:00-12:45


def test_max_loss_per_trade_sets_the_size():
    # Fill 100.1, stop 2% below = 98.098. Sized as if the stop sells in the worst hour (98.098 x 0.9985),
    # with the trade's fees (~$0.04) kept out of the $10: ~2.15 a share -> 4 whole shares.
    b = bars(flat(day("2025-03-03")), enter=[1])
    _, trades = run_backtest(b, "scripted", P, costs(), rails())
    risk, fees = stop_risk(100.0)
    assert trades[0]["qty"] == int((10 - fees) / risk) == 4
    assert trades[0]["qty"] * risk + fees <= 10


def test_size_gene_can_only_shrink_the_size():
    b = bars(flat(day("2025-03-03")), enter=[1])
    _, trades = run_backtest(b, "scripted", dict(P, size_frac=0.5), costs(), rails())
    assert trades[0]["qty"] == 2


def test_never_spends_the_cash_buffer():
    b = bars(flat(day("2025-03-03")), enter=[1])
    r = rails(max_loss_per_trade_usd=10_000, max_position_pct=100)
    _, trades = run_backtest(b, "scripted", P, costs(), r)
    assert trades[0]["qty"] * trades[0]["entry_price"] <= 900       # $1,000 budget minus the 10% buffer


def test_max_trades_per_day():
    # Five buys offered in one day; only 3 are allowed.
    b = bars(flat(day("2025-03-03", QUARTERS)), enter=[0, 2, 4, 6, 8], exit=[1, 3, 5, 7, 9])
    # Settlement off: otherwise unsettled sale money, not this rail, would stop the 3rd buy.
    m, trades = run_backtest(b, "scripted", P, costs(cash_settlement=False), rails(max_daily_loss_usd=1000))
    assert len(trades) == 3
    assert m["blocked"]["trades_per_day"] == 2


def test_daily_loss_limit_counts_each_entry_at_its_full_max_loss():
    # Each entry risks ~$8.40 at its stop, win or lose. A $15 day allows one; the next day resets.
    times = day("2025-03-03") + day("2025-03-04")
    b = bars(flat(times), enter=[1, 3, 8], exit=[2, 9])
    m, trades = run_backtest(b, "scripted", P, costs(), rails(max_daily_loss_usd=15))
    assert [t["entry_time"][:10] for t in trades] == ["2025-03-03", "2025-03-04"]
    assert m["blocked"]["daily_loss"] == 1


def test_reward_risk_minimum_blocks_bad_dna():
    b = bars(flat(day("2025-03-03")), enter=[1])
    m, trades = run_backtest(b, "scripted", dict(P, take_profit_pct=1.0), costs(), rails())
    assert trades == [] and m["blocked"] == {"reward_risk": 1}


def test_entry_window_defers_to_the_first_allowed_bar():
    # Signal at 15:30's close -> next open is 9:30, before the 9:45 window opens -> it fills at 10:30 instead.
    times = day("2025-03-03") + day("2025-03-04")
    b = bars(flat(times), enter=[6])
    _, trades = run_backtest(b, "scripted", P, costs(), rails())
    assert trades[0]["entry_time"] == "2025-03-04 10:30"


def test_pdt_guard_stops_a_fourth_day_trade_in_five_days():
    times = day("2025-03-03") + day("2025-03-04")
    b = bars(flat(times), enter=[0, 2, 4, 8], exit=[1, 3, 5, 10])
    c = costs(cash_settlement=False)
    on, _ = run_backtest(b, "scripted", P, c, rails(pdt_guard=True, max_daily_loss_usd=1000))
    off, _ = run_backtest(b, "scripted", P, c, rails(pdt_guard=False, max_daily_loss_usd=1000))
    assert on["trades"] == 3 and on["blocked"] == {"pdt": 1}
    assert off["trades"] == 4


def test_flat_by_setting_closes_positions_by_the_end_of_the_day():
    times = day("2025-03-03") + day("2025-03-04")
    b = bars(flat(times), enter=[1])
    _, held = run_backtest(b, "scripted", P, costs(flat_by_enabled=False), rails())
    _, flat_ = run_backtest(b, "scripted", P, costs(flat_by_enabled=True), rails())
    assert held[0]["reason"] == "end" and held[0]["exit_time"] == "2025-03-04 15:30"
    assert flat_[0]["reason"] == "flat_by" and flat_[0]["exit_time"] == "2025-03-03 15:30"


def test_config_must_have_the_core_rails():
    with pytest.raises(ValueError):
        make_rails({"budget": 1000, "max_loss_per_trade_usd": 10, "max_daily_loss_usd": 30})


def test_loss_rails_can_be_a_percent_of_the_budget():
    # config/sim.json's 1% / 3% replace the dollar rails, so they grow with the account.
    pct = {"max_loss_per_trade_pct": 1.0, "max_daily_loss_pct": 3.0}
    small, big = rails(), rails(budget=10_000)
    assert make_rails(small, pct)["max_loss_per_trade_usd"] == 10 and make_rails(small, pct)["max_daily_loss_usd"] == 30
    assert make_rails(big, pct)["max_loss_per_trade_usd"] == 100 and make_rails(big, pct)["max_daily_loss_usd"] == 300
