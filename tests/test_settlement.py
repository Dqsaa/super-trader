"""Cash account: money from a sale settles the next trading day (T+1) and can't be spent before then."""
from helpers import P, bars, costs, day, flat, rails
from supertrader.backtest import run_backtest
from supertrader import tradelog

# Max loss set high so the 75% position cap ($750 -> 7 shares at 100.1) decides the size.
R = dict(max_loss_per_trade_usd=10_000, max_daily_loss_usd=100_000)
TIMES = day("2025-03-03") + day("2025-03-04")


def run(settle):
    # Buy at bar 1, sell at bar 2, try to buy again at bar 3 (same day) and at bar 9 (next day).
    b = bars(flat(TIMES), enter=[0, 2, 8], exit=[1, 3])
    _, trades = run_backtest(b, "scripted", P, costs(cash_settlement=settle), rails(**R))
    return [t["qty"] for t in trades]


def test_unsettled_sale_money_cannot_be_reused_the_same_day():
    # About $299 settled cash left after the first buy, minus the $100 buffer -> only 1 share on day 1.
    assert run(settle=True) == [7, 1, 7]


def test_without_settlement_the_money_is_available_at_once():
    assert run(settle=False) == [7, 7, 7]


def test_trade_log_saves_every_trade(tmp_path):
    b = bars(flat(TIMES), enter=[0, 2, 8], exit=[1, 3])
    m, trades = run_backtest(b, "scripted", P, costs(), rails(**R))
    row = {"ticker": "TEST", "group": "test", "start": TIMES[0], "end": TIMES[-1], **m, "trade_list": trades}
    db = tmp_path / "t.sqlite"
    assert tradelog.save([row, row], "scripted", P, "1h", db=str(db)) == 6
    import sqlite3
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 6
    assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
    con.close()
