"""SPY trend filter: the month-end rule never looks ahead, fills at the next open, tax timing (buy & hold pays at the
end, the filter at each gain, losses carried forward), cash interest (yesterday's rate, taxed), order cap, whipsaws."""
import copy

import numpy as np
import pandas as pd
import pytest

from helpers import COSTS, rails
from supertrader import trend

CFG = {**COSTS, "account": dict(COSTS["account"], fractional_shares=True)}
NOCOST = copy.deepcopy(CFG)
NOCOST["fees"] = {k: 0.0 for k in CFG["fees"]}


def days(n, start="1993-01-01"):
    return np.array(pd.bdate_range(start, periods=n).strftime("%Y-%m-%d"))


def sim_(d, o, c, hold, tax=0.0, rate=None, slip=0.0, cfg=NOCOST, a=1, **rail):
    return trend.simulate(d, o, c, np.full(len(d), slip), a, len(d), hold, cfg, rails(**rail), tax, rate)


def test_signal_uses_month_end_closes_and_never_looks_ahead():
    d = days(400)
    c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, len(d))))
    s = trend.signals(d, c, 3)
    ends = [t for t in range(len(d) - 1) if d[t][:7] != d[t + 1][:7]]
    t = ends[5]
    assert s[t] == (c[t] > np.mean(c[ends[3:6]]))                 # mean of this and the 2 previous month-end closes
    assert ends[1] not in s and ends[2] in s                       # needs 3 month-ends first
    for cut in ends[4:12]:                                         # garbage after a close can't change its decision
        c2 = c.copy()
        c2[cut + 1:] = np.random.default_rng(cut).uniform(1, 1000, len(d) - cut - 1)
        s2 = trend.signals(d, c2, 3)
        assert all(s2[k] == s[k] for k in s if k <= cut)


def test_orders_fill_at_the_next_open_after_the_decision():
    d = days(30)
    o, c = np.linspace(100, 130, 30), np.linspace(100.5, 130.5, 30)
    r = sim_(d, o, c, {0: True, 9: False, 19: True})
    assert [(f[0], round(f[2], 6)) for f in r["fills"]] == [(1, round(o[1], 6)), (10, round(o[10], 6)),
                                                         (20, round(o[20], 6)), (29, round(c[29], 6))]
    assert r["switches"] == 3


def test_buy_and_hold_pays_tax_only_at_the_end():
    d = days(50)
    p = np.linspace(100, 200, 50)
    before, after = sim_(d, p, p, {0: True}), sim_(d, p, p, {0: True}, tax=0.25)
    assert np.allclose(before["curve"][:-1], after["curve"][:-1])  # no tax until the final sale
    gain = before["final"] - 1000
    assert after["final"] == pytest.approx(1000 + 0.75 * gain)
    assert after["taxes"] == pytest.approx(0.25 * gain)


def test_filter_pays_tax_at_each_gain_after_losses_carried_forward():
    d = days(40)
    p = np.full(40, 100.0)
    p[11:] = 80.0                                                  # exit at 80: a loss
    p[21:] = 120.0                                                 # re-enter at 80 on day 21? no: day 16 below
    p[16:21] = 80.0
    hold = {0: True, 10: False, 15: True, 25: False}
    no, yes = sim_(d, p, p, hold), sim_(d, p, p, hold, tax=0.25)
    loss = 900 * 0.2                                               # bought $900 at 100, sold at 80
    q2 = (900 - loss + 100) * 0.9 / 80                             # re-entry: 90% of the account at 80
    gain = q2 * 40
    assert no["taxes"] == 0
    assert yes["taxes"] == pytest.approx(0.25 * (gain - loss))     # the loss offsets part of the later gain
    k = 1 + 26 - 1                                                 # curve index of day 26's close (after the sale)
    assert no["curve"][k] - yes["curve"][k] == pytest.approx(0.25 * (gain - loss))   # tax left at the sale itself


def test_cash_interest_uses_yesterdays_rate_and_is_taxed():
    d = days(11)
    p = np.full(11, 100.0)
    rate = np.zeros(11)
    rate[4] = 365.0                                                # 365% a year = 1% a calendar day
    r = sim_(d, p, p, {0: False}, rate=rate)
    jump = np.flatnonzero(np.diff(r["curve"]) > 0)
    assert list(jump) == [4]                    # curve[5] - curve[4]: earned on the night from day 4 to day 5 only
    nights = trend.ndays(d[4], d[5])
    assert r["final"] == pytest.approx(1000 * (1 + 0.01 * nights))
    t = sim_(d, p, p, {0: False}, rate=rate, tax=0.25)
    assert t["final"] == pytest.approx(1000 * (1 + 0.0075 * nights))
    assert t["taxes"] == pytest.approx(1000 * 0.0025 * nights)


def test_buys_are_capped_per_day_and_wait_for_settled_cash():
    d = days(10)
    p = np.full(10, 100.0)
    r = sim_(d, p, p, {0: True}, max_order_usd=300)
    assert [f[0] for f in r["fills"][:3]] == [1, 2, 3]             # $900 in three $300 days
    assert sum(f[1] for f in r["fills"][:3]) == pytest.approx(9.0)
    r = sim_(d, p, p, {0: True, 2: False, 3: True})                # sold at day 3's open, cash settles day 4
    assert [(f[0], f[1] > 0) for f in r["fills"]] == [(1, True), (3, False), (4, True), (9, False)]


def test_whipsaw_counts_reentry_above_the_exit_price():
    d = days(30)
    up = np.r_[np.full(15, 100.0), np.full(15, 110.0)]
    down = np.r_[np.full(15, 100.0), np.full(15, 90.0)]
    hold = {0: True, 5: False, 15: True}
    assert sim_(d, up, up, hold)["whipsaws"] == 1
    assert sim_(d, down, down, hold)["whipsaws"] == 0


def test_criteria_and_spans():
    d = np.array(["1999-12-30", "1999-12-31", "2000-06-01", "2000-12-29", "2001-06-01"])
    curve = np.array([1000, 1000, 800, 900, 1100, 1100.0])         # start, then each close (a = 1), final
    s = trend.span(curve, d, 1, 2000, 2000)
    assert s["ret"] == pytest.approx(-0.1) and s["max_dd"] == pytest.approx(0.2)
    tc = {"criteria": {"dd_cut": 0.3, "sharpe_slack": 0.05, "crashes": ["A", "B"]}}
    f = {"max_dd": 0.3, "cagr_after": 0.06, "sharpe": 0.50}
    bh = {"max_dd": 0.5, "cagr_after": 0.08, "sharpe": 0.54}
    good, bad = {"ret": 0.0, "max_dd": 0.1}, {"ret": -0.2, "max_dd": 0.4}
    rows = trend.criteria(f, bh, {"A": good, "B": good}, {"A": bad, "B": bad}, tc)
    assert [ok for *_, ok in rows] == [True, True, True, True]
    rows = trend.criteria(f, bh, {"A": good, "B": bad}, {"A": bad, "B": good}, tc)
    assert rows[3][2] is False                                      # helping in one crash only fails


def test_run_records_three_strategy_trials_and_rejects_data_past_the_research_years():
    d = days(2300, "1992-01-01")
    keep = d < "2001-01-01"
    d = d[keep]
    c = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0003, 0.01, len(d))))
    S = {"dates": d, "open": c, "close": c, "adv": np.full(len(d), 2e9)}
    sim = {**CFG, "trend": {"first_year": 1994, "last_year": 2000, "textbook_months": 10, "sensitivity_months": [8, 12],
                            "honest_costs_early": [{"from": 1990, "to": 2001, "pct": 0.05}],
                            "criteria": {"dd_cut": 0.3, "sharpe_slack": 0.05, "crashes": []}, "periods": {}},
           "portfolio": {"robustness": {"honest_costs": []}}}
    calls = []
    out, a, b = trend.run(S, sim, rails(), np.full(len(d), 4.0), record=lambda *x, **k: calls.append((x, k)))
    strat = sorted(x[1] for x, k in calls if k["kind"] == "strategy")
    assert strat == ["months=10", "months=12", "months=8"]
    assert len(calls) == 3 * 4                                     # + robustness: harsh / T-bill combinations
    assert d[a][:4] == "1994" and out[("bh", "honest", "0%", True)]["switches"] == 1
    S2 = {k: np.r_[v, v[-1:]] for k, v in S.items()}
    S2["dates"][-1] = "2001-01-02"                                 # a day past last_year must not be there
    with pytest.raises(ValueError):
        trend.run(S2, sim, rails(), None, record=lambda *x, **k: None)


def final_sim(test_start="2019-06-03"):
    return {**CFG, "portfolio": {"test_start": test_start},
            "rails_pct_of_budget": {},
            "trend": {"textbook_months": 10, "tbill_series": "DTB3",
                      "criteria": {"dd_cut": 0.3, "sharpe_slack": 0.05},
                      "final_test": {"cost_pct": 0.03, "bear": ["2021-12-31", "2022-12-30"],
                                     "covid": ["2020-02-19", "2020-03-23"], "covid_rebound_end": "2020-12-31"}}}


def spy_series(seed=5):
    d = days(1700, "2017-01-02")
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0003, 0.012, len(d))))
    return {"dates": d, "open": c * 0.999, "close": c, "adv": np.full(len(d), 2e10)}


def test_final_test_starts_at_the_test_start_in_the_last_month_end_position():
    S, sim = spy_series(), final_sim()
    out, a, b, start_in = trend.final_test(S, sim, rails(), np.full(len(S["dates"]), 2.0))
    d = S["dates"]
    assert d[a] == "2019-06-03" and d[a - 1] < "2019-06-03"
    sig = trend.signals(d, S["close"], 10)
    assert start_in == sig[max(t for t in sig if t < a)]           # the 2019-05-31 month-end signal
    for k, m in out.items():
        assert all(f[0] >= a for f in m["fills"])                  # nothing trades before the test start
    f = out[("filter", "0%", False)]
    assert (f["fills"][0][0] == a) == start_in                      # in at the first test open only if the signal said so
    bh = out[("bh", "0%", True)]
    assert bh["switches"] == 1 and bh["fills"][0][0] == a
    assert set(out) == {(n, c, t) for n in ("filter", "bh") for c in ("0%", "T-bill") for t in (False, True)}


def test_trend_final_test_is_logged_as_one_peek(monkeypatch, capsys, tmp_path):
    from argparse import Namespace
    from supertrader import cli
    S, peeks = spy_series(), []
    monkeypatch.setattr(cli, "RUNS", str(tmp_path))
    monkeypatch.setattr(cli, "load_rails", lambda pct: rails())
    monkeypatch.setattr(trend, "load_spy", lambda tc, full=False: S if full else None)
    monkeypatch.setattr(trend, "tbill_rates", lambda dates, series: np.full(len(dates), 2.0))
    monkeypatch.setattr(cli.tradelog, "count_final_tests", lambda run_id, db=None: (len(peeks) + 1, 0))
    monkeypatch.setattr(cli.tradelog, "log_final_test", lambda *a: peeks.append(a))
    cli.cmd_trend_final_test(Namespace(), final_sim())
    out = capsys.readouterr().out
    assert len(peeks) == 1 and peeks[0][0] == "trend-months=10"
    for words in ("peek #2 in total", "VERDICT", "2022 bear market", "MARCH 2020", "no taxes", "T-bill", "whipsaws"):
        assert words in out
    assert out.count("PASS") + out.count("FAIL") >= 4 * 3          # 4 criteria x (main, T-bill, no tax)
