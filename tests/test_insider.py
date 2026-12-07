"""Insider buying: transaction-code / owner / size filtering, no lookahead on the filing time, ticker mapping (point in
time, CIK check, missing vs hidden), cluster buying, fixed slots, per-sale tax in the portfolio engine, trial logging."""
import numpy as np
import pandas as pd
import pytest

from helpers import COSTS, rails
from supertrader import insider
from supertrader.portfolio import BuyHold, backtest, finish

IC = {"min_usd": 10000, "exclude_titles": "pref|note|debenture|warrant|right|unit|option|bond", "cluster_days": 30,
      "first_year": 2006, "last_year": 2007, "textbook": {"hold_days": 20, "k": 2, "cluster": 1},
      "nearby": [{"hold_days": 10}, {"hold_days": 40}, {"cluster": 2}],
      "criteria": {"min_years": 1, "max_year_share": 0.5, "cost_mult": 2}, "delisting_returns": [-0.3, -1.0]}
CFG = {**COSTS, "account": dict(COSTS["account"], fractional_shares=True)}


def tables(rows):
    """rows: (accession, form, relationship, code, acq, shares, price, title, symbol, cik, date)."""
    sub = pd.DataFrame([{"ACCESSION_NUMBER": r[0], "DOCUMENT_TYPE": r[1], "FILING_DATE": r[10], "ISSUERCIK": r[9],
                         "ISSUERTRADINGSYMBOL": r[8]} for r in rows]).drop_duplicates("ACCESSION_NUMBER")
    own = pd.DataFrame([{"ACCESSION_NUMBER": r[0], "RPTOWNERCIK": "9" + r[0][-1], "RPTOWNER_RELATIONSHIP": r[2]}
                        for r in rows]).drop_duplicates("ACCESSION_NUMBER")
    tr = pd.DataFrame([{"ACCESSION_NUMBER": r[0], "TRANS_CODE": r[3], "TRANS_ACQUIRED_DISP_CD": r[4],
                        "TRANS_SHARES": str(r[5]), "TRANS_PRICEPERSHARE": str(r[6]), "SECURITY_TITLE": r[7]} for r in rows])
    return sub, own, tr


def test_only_open_market_purchases_by_officers_and_directors_over_the_minimum():
    d = "15-MAR-2010"
    rows = [("a1", "4", "Officer", "P", "A", 1000, 20.0, "Common Stock", "ABC", "0001", d),          # $20k: yes
            ("a2", "4", "Director,TenPercentOwner", "P", "A", 600, 10.0, "Common", "ABC", "0001", d),  # $6k + below
            ("a2", "4", "Director,TenPercentOwner", "P", "A", 500, 10.0, "Common", "ABC", "0001", d),  # = $11k: yes
            ("a3", "4", "TenPercentOwner", "P", "A", 5000, 20.0, "Common", "ABC", "0001", d),         # 10% only: no
            ("a4", "4", "Officer", "S", "D", 5000, 20.0, "Common", "ABC", "0001", d),                 # sale: no
            ("a5", "4", "Officer", "A", "A", 5000, 20.0, "Common", "ABC", "0001", d),                 # grant: no
            ("a6", "4", "Officer", "M", "A", 5000, 20.0, "Common", "ABC", "0001", d),                 # exercise: no
            ("a7", "4", "Officer", "G", "A", 5000, 20.0, "Common", "ABC", "0001", d),                 # gift: no
            ("a8", "4/A", "Officer", "P", "A", 5000, 20.0, "Common", "ABC", "0001", d),               # amendment: no
            ("a9", "5", "Officer", "P", "A", 5000, 20.0, "Common", "ABC", "0001", d),                 # Form 5: no
            ("b1", "4", "Officer", "P", "A", 5000, 20.0, "Series A Preferred", "ABC", "0001", d),     # preferred: no
            ("b2", "4", "Director", "P", "A", 400, 20.0, "Common", "ABC", "0001", d),                 # $8k: no
            ("b3", "4", "Other", "P", "A", 5000, 20.0, "Common", "ABC", "0001", d)]                   # other: no
    f = insider.qualify(*tables(rows), IC)
    assert sorted(f["accession"]) == ["a1", "a2"]
    assert f.set_index("accession").loc["a2", "usd"] == pytest.approx(11000)
    assert set(f["date"]) == {"2010-03-15"} and set(f["cik"]) == {"1"}


def test_filings_are_used_two_trading_days_later_never_on_their_own_date():
    dates = np.array(["2010-03-12", "2010-03-15", "2010-03-16", "2010-03-17", "2010-03-22"])   # Fri, Mon, Tue, Wed, Mon
    dd = insider.decision_days(["2010-03-15", "2010-03-12", "2010-03-13", "2010-03-17"], dates)
    assert list(dd) == [2, 1, 1, 4]        # Mon -> decide Tue close; Fri -> Mon; Sat -> Mon; Wed -> next Mon
    # end to end: a filing on day 5's date fills at day 7's open (decided at day 6's close)
    R = panel()
    sig = pd.DataFrame({"day": insider.decision_days([R["dates"][5]], R["dates"]), "col": [0], "usd": [5e4]})
    r = backtest(R, insider.Insider(sig, 20, 2), 1, 60, CFG, rails(), slip_days=np.zeros(len(R["dates"])))
    assert r["fills"][0][0] == 7 and r["fills"][0][1] == 0 and r["fills"][0][2] > 0


def panel(days=300, m=4, start="2005-12-01"):
    rng = np.random.default_rng(1)
    dates = np.array(pd.bdate_range(start, periods=days).strftime("%Y-%m-%d"))
    c = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (days, m + 1)), axis=0))
    member = np.ones((days, m + 1), dtype=bool)
    member[:, m] = False
    P = {"dates": dates, "tickers": np.array([f"S{j}" for j in range(m)] + ["SPY"]), "open": c.copy(), "close": c,
         "adv": np.full((days, m + 1), 5e9), "member": member, "spy": m}
    return finish(P)


def test_ticker_mapping_point_in_time_cik_check_missing_and_hidden():
    R = panel()
    R["tickers"] = np.array(["ABC", "BRK.B", "OLD", "HID", "SPY"])
    sp = {"ABC": [("2005-01-01", "2006-06-30")], "BRK.B": [("2000-01-01", None)], "DEAD": [("2000-01-01", None)],
          "HID": [("2000-01-01", None)]}
    f = pd.DataFrame([("x1", "2006-01-10", "1", "abc", 2e4, "91"),
                      ("x2", "2006-01-11", "1", "ABC", 2e4, "92"),
                      ("x3", "2006-01-12", "7", "ABC", 2e4, "93"),    # another company under the same ticker: CIK drop
                      ("x4", "2006-08-01", "1", "ABC", 2e4, "94"),    # no longer a member: ignored
                      ("x5", "2006-01-12", "2", "brk-b", 3e4, "95"),  # class shares, other punctuation
                      ("x6", "2006-01-12", "3", "DEAD", 2e4, "96"),   # member, no prices: missing
                      ("x7", "2006-01-12", "4", "HID", 2e4, "97")],   # held out: hidden, never a signal
                     columns=["accession", "date", "cik", "symbol", "usd", "owners"])
    sig, stats, missing = insider.map_filings(f, sp, R, {"HID"})
    assert sorted(sig["ticker"]) == ["ABC", "ABC", "BRK.B"]
    assert stats[2006] == {"tradeable": 3, "dropped: CIK": 1, "missing": 1, "hidden": 1}
    assert list(missing["ticker"]) == ["DEAD"]
    assert insider.norm_symbol("NYSE: xom") == "XOM" and insider.norm_symbol("none") == ""


def test_cluster_needs_two_different_insiders_within_30_days():
    f = pd.DataFrame([("a", "2010-01-01", "1", "ABC", 2e4, "91"), ("b", "2010-01-20", "1", "ABC", 2e4, "91"),
                      ("c", "2010-01-25", "1", "ABC", 2e4, "92"), ("d", "2010-03-30", "1", "ABC", 2e4, "93"),
                      ("e", "2010-01-05", "2", "XYZ", 2e4, "95;96")],
                     columns=["accession", "date", "cik", "symbol", "usd", "owners"])
    kept = insider.cluster_filter(f, 2, 30)
    assert list(kept["accession"]) == ["c", "e"]     # b: same insider again; d: 64 days later; e: a joint filing of 2
    assert len(insider.cluster_filter(f, 1, 30)) == 5


def test_fixed_slots_biggest_first_no_rebuy_exact_hold():
    R = panel()
    sig = pd.DataFrame({"day": [3, 3, 3, 5, 10], "col": [0, 1, 2, 0, 2], "usd": [1e4, 5e4, 3e4, 9e4, 2e4]})
    st = insider.Insider(sig, 20, 2)
    r = backtest(R, st, 1, 60, CFG, rails(), max_pct=20, slip_days=np.zeros(len(R["dates"])))
    buys = [(f[0], f[1]) for f in r["fills"] if f[2] > 0]
    assert buys[:2] == [(4, 1), (4, 2)]              # the two biggest of day 3; column 0 waits, no slot
    sells = [(f[0], f[1]) for f in r["fills"] if f[2] < 0]
    assert sells[0][0] == 3 + 20 + 1                 # decided day 3, held 20 trading days, sold at the next open
    assert st.eligible[2005] == 4 and st.taken[2005] == 2   # day 5's column 0: eligible, no slot; day 10's: already held


def test_engine_tax_on_sale_buy_and_hold_pays_only_at_the_end():
    R = panel()
    R["close"][:, 4] = R["open"][:, 4] = np.linspace(100, 200, len(R["dates"]))
    R["member"][:, 4] = True
    R["member"][:, :4] = False
    z = np.zeros(len(R["dates"]))
    no = backtest(R, BuyHold(False), 1, 200, {**CFG, "account": dict(CFG["account"], tax_rate=0.0)}, rails(),
                  slip_days=z, tax_on_sale=True)
    yes = backtest(R, BuyHold(False), 1, 200, CFG, rails(), slip_days=z, tax_on_sale=True)
    assert np.allclose(no["curve"][:-1], yes["curve"][:-1])        # nothing paid while holding
    gain = no["curve"][-1] - 1000
    assert yes["taxes"] == pytest.approx(0.25 * gain, rel=1e-6)
    assert yes["after_tax"] == yes["ret"] and yes["curve"][-1] == pytest.approx(1000 + 0.75 * gain, rel=1e-6)


def test_run_records_four_strategy_trials():
    R = panel(days=560, start="2005-11-01")
    sim = {**CFG, "insider": IC, "portfolio": {"benchmark_scale": 10, "max_stock_pct": 20,
                                               "robustness": {"honest_costs": [{"from": 2005, "to": 2007, "pct": 0.05}]}}}
    f = pd.DataFrame([("a", "2006-02-01", "1", "S0", 3e4, "91"), ("b", "2006-02-10", "1", "S0", 3e4, "92"),
                      ("c", "2007-03-01", "2", "S1", 3e4, "93")], columns=["accession", "date", "cik", "symbol", "usd", "owners"])
    sp = {"S0": [("2000-01-01", None)], "S1": [("2000-01-01", None)]}
    calls = []
    out = insider.run(R, f, sp, set(), sim, rails(), record=lambda *x, **k: calls.append((x[1], k["kind"])))
    assert sorted(x for x, k in calls if k == "strategy") == sorted(insider.label(v) for v in out["variants"])
    assert len([1 for _, k in calls if k == "robustness"]) == 4 + 2
    assert any(f_[2] > 0 for f_ in out["runs"][(insider.label(out["variants"][0]), 1, True)]["fills"])


def test_missing_signals_are_counted_like_real_ones_for_the_stress_test():
    dates = np.array(pd.bdate_range("2008-01-01", periods=300).strftime("%Y-%m-%d"))
    miss = pd.DataFrame({"ticker": ["DEAD", "DEAD", "DEAD", "GONE", "DEAD"],
                         "date": [dates[10], dates[10], dates[50], dates[50], dates[200]],
                         "year": 2008, "usd": 2e4})
    kept = insider.dedupe_missing(miss, dates, 126)
    assert list(kept.index) == [0, 3, 4]     # same day once; day 50 still "held"; another company; day 200 after the hold
