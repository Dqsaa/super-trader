"""Portfolio phase: no lookahead, rebalancing math, costs, T+1 settlement, benchmark fairness, research never sees
test-period or held-out data, walk-forward picks use the past only, peeks are logged, EDGAR parsing."""
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from helpers import COSTS, rails
from supertrader import cli, pfdata, pfresearch
from supertrader.backtest import after_tax
from supertrader.portfolio import BuyHold, Drift, Momentum, Reversal, backtest, finish, view, week_ends

CFG = {**COSTS, "account": dict(COSTS["account"], fractional_shares=True)}
PFC = {"max_stock_pct": 20, "min_holdings": 5, "benchmark_scale": 100, "decide_years": 2, "last_research_year": 2004,
       "holdout_share": 0.2, "test_start": "2005-01-03",
       "strategies": {"momentum": {"first_test_year": 2003, "textbook": {"lookback_months": 6, "skip_months": 1, "k": 5},
                                   "nearby": [{"k": 6}]},
                      "reversal": {"first_test_year": 2003, "textbook": {"lookback_weeks": 1, "k": 5}, "nearby": []}}}


def panel(start="2000-01-03", days=1500, m=12, seed=0, flat=False):
    """m random-walk stocks + SPY (last column), all members, very liquid (base slippage)."""
    rng = np.random.default_rng(seed)
    dates = np.array(pd.bdate_range(start, periods=days).strftime("%Y-%m-%d"))
    c = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (days, m + 1)), axis=0)) if not flat else np.full((days, m + 1), 50.0)
    o = np.vstack([c[:1], c[:-1]]) * (1 if flat else np.exp(rng.normal(0, 0.003, (days, m + 1))))
    member = np.ones((days, m + 1), dtype=bool)
    member[:, m] = False                                    # SPY is the benchmark, never a pick
    P = {"dates": dates, "tickers": np.array([f"S{j}" for j in range(m)] + ["SPY"]), "open": o, "close": c,
         "adv": np.full((days, m + 1), 1e10), "member": member, "spy": m, "events": []}
    return finish(P)


def scramble_after(P, t, seed=9):
    Q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in P.items()}
    other = panel(days=len(P["dates"]), m=len(P["tickers"]) - 1, seed=seed)
    for k in ("open", "close"):
        Q[k][t + 1:] = other[k][t + 1:]
    Q["_reactions"] = None
    return finish(Q)


class Script:
    """A test strategy: decide on the given days, with the given targets (and an optional keep set)."""

    def __init__(self, plan):
        self.plan = plan                        # {decision day: targets}

    def decisions(self, P, a, b):
        return sorted(self.plan)

    def targets(self, P, t, held):
        return self.plan[t], set()


def fills_on(m, day):
    return [f for f in m["fills"] if f[0] == day]


def test_decisions_use_prices_up_to_the_decision_close_only():
    P = panel()
    t = 900
    P["events"] = [(j, r) for j in range(12) for r in range(30 + j, 1490, 21)]     # every stock reports every ~month
    Q = scramble_after(P, t)
    for make in (lambda: Momentum(6, 1, 5), lambda: Reversal(1, 5), lambda: Drift(60, 5, 0.3)):
        a, b = make(), make()
        got = a.targets(P, t, set())
        assert got[0] and got == b.targets(Q, t, set())                     # it does pick, and the same picks


def test_orders_fill_at_the_next_open_with_slippage():
    P = panel()
    m = backtest(P, Script({99: {0: 0.5}}), 100, 120, CFG, rails(), max_pct=None)
    (day, col, q, price), = fills_on(m, 100)
    assert (day, col) == (100, 0) and price == pytest.approx(P["open"][100, 0] * 1.0015)   # base 0.1% x opening 1.5


def test_rebalance_trades_only_the_difference_and_caps_one_stock():
    P = panel(flat=True)
    m = backtest(P, Script({99: {0: 0.5, 1: 0.5}, 104: {0: 0.5, 2: 0.5}}), 100, 120, CFG, rails(), max_pct=None)
    day105 = {f[1]: f[2] for f in fills_on(m, 105)}
    assert day105.keys() == {1, 2} and day105[1] < 0 and day105[2] > 0      # stock 0 unchanged: no trade at all
    capped = backtest(P, Script({99: {0: 1.0}}), 100, 110, CFG, rails(), max_pct=20)
    (_, _, q, price), = fills_on(capped, 100)
    assert q * price == pytest.approx(200, abs=1)                            # 20% of $1,000, not 90%
    tiny = backtest(P, Script({99: {0: 0.5}, 104: {0: 0.504}}), 100, 120, CFG, rails(), max_pct=None)
    assert fills_on(tiny, 105) == []                                         # a $3.60 top-up is below the $5 minimum


def test_t_plus_1_settlement_delays_buys_that_need_sale_money():
    P = panel(flat=True)
    plan = {99: {0: 1.0}, 104: {1: 1.0}}
    m = backtest(P, Script(plan), 100, 120, CFG, rails(), max_pct=None)
    first = sum(f[2] * f[3] for f in fills_on(m, 105) if f[1] == 1)
    second = sum(f[2] * f[3] for f in fills_on(m, 106) if f[1] == 1)
    assert first < 110 and second > 700                  # only the ~$100 buffer was settled on the day of the sale
    cfg = {**CFG, "account": dict(CFG["account"], cash_settlement=False)}
    m2 = backtest(P, Script(plan), 100, 120, cfg, rails(), max_pct=None)
    assert fills_on(m2, 106) == [] and sum(f[2] * f[3] for f in fills_on(m2, 105) if f[1] == 1) > 800


def test_on_flat_prices_the_account_loses_exactly_its_costs():
    P = panel(flat=True)
    m = backtest(P, Reversal(1, 5), 100, 300, CFG, rails(), max_pct=20)
    assert m["trades"] > 0 and -m["ret"] * 1000 == pytest.approx(m["costs"], abs=0.01)
    assert m["after_tax"] == m["ret"]                                         # losses get no tax refund


def test_benchmarks_are_treated_like_any_strategy():
    P = panel(flat=True)
    ew = backtest(P, BuyHold(False), 100, 300, CFG, rails())
    same = backtest(P, Momentum(6, 1, 12), 200, 400, CFG, rails())            # holds all 12, equal weight
    ew2 = backtest(P, BuyHold(False), 200, 400, CFG, rails())
    assert same["ret"] == pytest.approx(ew2["ret"]) and same["costs"] == pytest.approx(ew2["costs"])
    spy = backtest(P, BuyHold(True), 100, 300, CFG, rails())
    assert -spy["ret"] * 1000 == pytest.approx(spy["costs"], abs=0.01) and spy["invested"] > 0.85
    Q = panel(m=12, seed=3)
    r = backtest(Q, BuyHold(True), 100, 352, CFG, rails())
    assert r["after_tax"] == pytest.approx(after_tax(r["ret"], CFG["account"]["tax_rate"]))
    assert ew["invested"] > 0.85


def test_a_delisted_stock_is_sold_at_its_last_close():
    P = panel(flat=True)
    P["open"][110:, 0] = P["close"][110:, 0] = np.nan                       # stock 0 stops trading after day 109
    finish(P)
    m = backtest(P, Script({99: {0: 0.5}}), 100, 120, CFG, rails(), max_pct=None)
    (day, col, q, price), = fills_on(m, 110)
    assert col == 0 and q < 0 and price == pytest.approx(50 * 0.9985)


def test_research_never_sees_test_period_or_held_out_prices():
    P = panel(days=1400, m=15)
    cut = int(np.searchsorted(P["dates"], PFC["test_start"]))
    held = [3, 7]
    research_cols = [j for j in range(15) if j not in held]
    Q = scramble_after(P, cut - 1)
    for j in held:                                                           # held-out stocks: entirely different
        Q["close"][:, j] *= 3
    R1, R2 = view(P, cut, research_cols), view(Q, cut, research_cols)
    assert len(R1["dates"]) == cut and "S3" not in R1["tickers"] and "S7" not in R1["tickers"]
    run = lambda R: pfresearch.research_text(pfresearch.research(R, CFG, rails(), PFC, record=lambda *a: None),
                                             R, {2004: (90, 100)}, CFG, rails(), PFC, 3, 2)[0]
    text = run(R1)
    assert text == run(R2) and "MOMENTUM" in text and "2003" in text and "LUCK BAR" in text


def test_walk_forward_pick_uses_only_the_years_before():
    mk = lambda r, dd: {"after_tax": r, "max_dd": dd}
    a = {2001: mk(0.1, 0.1), 2002: mk(0.1, 0.1), 2003: mk(-0.5, 0.5)}
    b = {2001: mk(0.05, 0.1), 2002: mk(0.05, 0.1), 2003: mk(0.9, 0.1)}
    assert pfresearch.pick([a, b], 2003, 2) == 0                             # 2003 itself isn't looked at
    assert pfresearch.pick([a, b], 2001, 2) is None                          # not enough past years
    assert pfresearch.luck_bar(15, 14) == pytest.approx(0.62, abs=0.01)


def test_final_test_is_logged_as_a_peek(monkeypatch, capsys, tmp_path):
    P = panel(start="2001-01-02", days=1600, m=14)
    pfc = dict(PFC, test_start="2005-01-03", last_research_year=2004)
    peeks = []
    monkeypatch.setattr(cli, "RUNS", str(tmp_path))
    monkeypatch.setattr(cli, "load_rails", lambda pct: rails())
    monkeypatch.setattr(cli.pfresearch, "load", lambda pfc_, sim: (P, None, [3, 7]))
    monkeypatch.setattr(cli.tradelog, "count_final_tests", lambda run_id, db=None: (len(peeks), 0))
    monkeypatch.setattr(cli.tradelog, "log_final_test", lambda *a: peeks.append(a))
    cli.cmd_pf_final_test(Namespace(strategy="momentum", settings=""), {**CFG, "portfolio": pfc, "rails_pct_of_budget": {}})
    out = capsys.readouterr().out
    assert len(peeks) == 1 and peeks[0][0] == "portfolio-momentum-lookback_months=6-skip_months=1-k=5"
    assert "TEST PERIOD" in out and "HELD-OUT STOCKS" in out and "Peek #1" in out
    with pytest.raises(SystemExit):
        cli.pf_settings(pfc, "momentum", "k=3")                              # fewer than 5 holdings: refused


def test_edgar_earnings_8ks_and_their_reaction_day():
    sub = {"form": ["10-Q", "8-K", "8-K", "8-K/A"], "items": ["", "2.02,9.01", "5.02", "2.02"],
           "acceptanceDateTime": ["2010-01-05T08:00:00.000Z", "2010-01-05T16:05:00.000Z",
                                  "2010-01-06T09:00:00.000Z", "2010-01-07T09:00:00.000Z"]}
    assert pfdata.earnings_rows(sub) == [("2010-01-05 16:05", "8-K")]       # only original 8-Ks with item 2.02
    dates = np.array(["2010-01-04", "2010-01-05", "2010-01-06", "2010-01-08"])
    r = pfdata.reaction_days(["2010-01-05 16:05", "2010-01-05 09:00", "2010-01-07 10:00"], dates)
    assert r.tolist() == [2, 1, 3]       # after the close -> next day; before -> same day; a holiday -> next trading day


def test_membership_drops_spans_whose_prices_belong_to_another_company():
    dates = np.array(pd.bdate_range("1996-01-02", periods=600).strftime("%Y-%m-%d"))
    close = np.full((600, 2), 10.0)
    close[:400, 1] = np.nan                                                  # "OLD": data starts much later
    sp = {"NEW": [("1996-01-02", None)], "OLD": [("1996-01-02", "1996-06-01"), ("1997-08-01", None)]}
    member, cov = pfdata.membership_matrix(dates, np.array(["NEW", "OLD"]), close, sp)
    assert member[:, 0].all()
    assert not member[:200, 1].any()                                         # the 1996 span: wrong company, dropped
    assert member[-1, 1]                                                     # the later span has its own prices
    assert cov[1996] == (1, 2)


def test_held_out_rule_is_fixed_and_includes_part2_holdouts():
    tickers = [f"T{i}" for i in range(1000)]
    h = pfdata.held_out(tickers, ["MSFT"])
    assert 150 < len(h) < 250 and "MSFT" in h and h == pfdata.held_out(tickers, ["MSFT"])


def test_week_ends_start_with_the_close_before_the_window():
    P = panel(days=40)
    d = week_ends(P, 10, 30)
    assert d[0] == 9 and all(pd.Timestamp(P["dates"][t]).day_of_week == 4 for t in d[1:])   # Fridays (no holidays)


def test_spans_with_impossible_prices_or_tiny_volume_are_dropped():
    assert pfdata.sane(np.full(10, 50.0), np.full(10, 5e7))
    assert not pfdata.sane(np.full(10, 8e7), np.full(10, 5e7))             # an $80-million share price (Yahoo garbage)
    assert not pfdata.sane(np.full(10, 6.0), np.full(10, 2e4))             # $20k a day: not an S&P 500 company
    dates = np.array(pd.bdate_range("1996-01-02", periods=50).strftime("%Y-%m-%d"))
    close, adv = np.full((50, 1), 6.0), np.full((50, 1), 2e4)
    member, _ = pfdata.membership_matrix(dates, np.array(["EP"]), close, {"EP": [("1996-01-02", None)]}, adv)
    assert not member.any()


def test_equal_weight_benchmark_invests_in_hundreds_of_stocks():
    P = panel(days=300, m=400, flat=True)
    ew = backtest(P, BuyHold(False), 100, 200, CFG, rails(), scale=100)
    assert 0.88 < ew["invested"] < 0.91 and ew["trades"] == 2 * 400       # every stock bought once, sold at the end


# ---- robustness checks ---------------------------------------------------------------------------------------
from supertrader import pfrobust, tradelog


def test_cost_levels_none_and_flat():
    P = panel(flat=True)
    free = backtest(P, Reversal(1, 5), 100, 200, pfrobust.with_cost(CFG, "none"), rails(), max_pct=20)
    assert free["trades"] > 0 and free["ret"] == pytest.approx(0.0) and free["costs"] == 0.0     # no costs at all
    m = backtest(P, Script({99: {0: 0.5}}), 100, 110, pfrobust.with_cost(CFG, 0.1), rails(), max_pct=None)
    assert fills_on(m, 100)[0][3] == pytest.approx(50 * 1.001)                                    # flat 0.1% per side
    eras = [{"from": 2002, "to": 2003, "pct": 0.1}, {"from": 2004, "to": 2007, "pct": 0.05}]
    assert pfrobust.level_of("honest", 2005, eras) == 0.05 and pfrobust.level_of("honest x2", 2002, eras) == 0.2
    assert CFG["slippage"].get("flat_pct") is None                                                # cfg not changed


def test_break_even_is_where_the_after_tax_gap_closes():
    class Fake:                     # the strategy beats equal weight by (0.2 - cost) per year, before tax
        def strategy(self, name, s, years, c):
            return {Y: {"ret": 0.3 - c} for Y in years}

        def ew(self, years, c):
            return {Y: {"ret": 0.1} for Y in years}
    assert pfrobust.break_even(Fake(), "x", {}, [2002, 2003], 1000, 0.25) == pytest.approx(0.2, abs=1e-3)

    class Worse(Fake):
        def strategy(self, name, s, years, c):
            return {Y: {"ret": 0.05 - c} for Y in years}
    assert pfrobust.break_even(Worse(), "x", {}, [2002], 1000, 0.25) is None


def test_survivorship_stress_counts_missing_exits_and_charges_both_sides():
    R = panel(start="2002-01-01", days=600, m=3)
    R["member"][:, 1] = False                                                # S1: no usable prices (missing)
    sp = {"S0": [("2002-01-01", "2003-06-02")], "S1": [("2001-01-02", "2003-03-03")],
          "BADQ": [("2001-01-02", "2002-09-16")], "HID": [("2001-01-02", "2002-05-01")], "S2": [("2002-01-01", None)]}
    exits, members = pfrobust.missing_exits(R, sp, {"HID"}, [2002, 2003])
    assert [x[0] for x in exits[2002]] == ["BADQ"] and exits[2002][0][2]     # a known bankruptcy; HID is held out
    assert [x[0] for x in exits[2003]] == ["S1"] and not exits[2003][0][2]   # S0 has prices, so it isn't missing
    assert members[2002] == 4 and members[2003] == 3                         # S0, S1, BADQ, S2 (not HID); then S0, S1, S2
    rev, ew = pfrobust.stress_extra(exits, members, -0.3, 10, True, 1000)
    assert rev[2002] == pytest.approx(-27.0) and rev[2003] == 0              # one slot of $90 loses 30%
    assert ew[2002] == pytest.approx(0.9 * 1000 / 4 * -0.3)                  # equal weight held BADQ at 1/4
    rev_all, _ = pfrobust.stress_extra(exits, members, -1.0, 10, False, 1000)
    assert rev_all[2003] == pytest.approx(-90.0)


def test_robustness_runs_are_recorded_but_not_counted_as_strategies(tmp_path):
    db = str(tmp_path / "t.sqlite")
    tradelog.record_trial("momentum", "k=10", db)
    tradelog.record_trial("momentum", "k=10 | cost 0.05%", db, kind="robustness")
    assert tradelog.count_trials(db) == 1 and tradelog.count_trials(db, kind="robustness") == 1
