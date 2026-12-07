"""Insider buying: buy stocks whose officers or directors just bought shares on the open market, hold them 6 months.

PRE-REGISTERED: docs/insider-preregistration.md and config/sim.json "insider" (committed before this file existed).

DATA: SEC's quarterly "Insider Transactions Data Sets" (Forms 3/4/5 since 2006), cached in data/cache/insider/.
A QUALIFYING FILING (qualify): an original Form 4 with open-market purchases (code P, acquired) of common stock by at
least one officer or director, totalling >= min_usd.
TIMING (decision_days): the data has filing DATES only (a Form 4 can be accepted until 10 pm), so a filing counts as
known on the next trading day: decide at that close, buy at the following open = the 2nd trading day after filing.
MAPPING (map_filings): the symbol as filed that day -> the S&P 500 membership list on that date; within each
membership span the issuer CIK must be the span's usual one (catches reused or mistyped tickers).

LIVE LATER: qualify() and decision_days() are pure functions of the filings and the trading calendar, so a daily job
can feed them the day's new Form 4s and get tomorrow's buys. The live part isn't built.
"""
import io
import os
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import tradelog
from .portfolio import BuyHold, backtest
from .pfresearch import luck_bar, sharpe

CACHE = os.path.join("data", "cache", "insider")
SEC_PAUSE = 1.0                      # seconds between quarterly downloads (SEC allows 10 requests a second)


# ---- data ---------------------------------------------------------------------------------------------------
def download(ic, ua, cache=CACHE):
    """Every quarter of first_year..last_year into the cache (skips files already there). Returns the paths."""
    os.makedirs(cache, exist_ok=True)
    paths = []
    for y in range(ic["first_year"], ic["last_year"] + 1):
        for q in range(1, 5):
            path = os.path.join(cache, f"{y}q{q}_form345.zip")
            if not os.path.exists(path):
                req = urllib.request.Request(ic["data_url"].format(year=y, quarter=q),
                                             headers={"User-Agent": ua, "Accept": "*/*"})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(req, timeout=120) as r:
                            raw = r.read()
                        zipfile.ZipFile(io.BytesIO(raw)).testzip()          # a broken download is never cached
                        break
                    except (OSError, zipfile.BadZipFile):
                        if attempt == 2:
                            raise
                        time.sleep(10)
                with open(path, "wb") as fh:
                    fh.write(raw)
                print(f"  {y} Q{q}: {len(raw) / 1e6:.1f} MB")
                time.sleep(SEC_PAUSE)
            paths.append(path)
    return paths


def qualify(sub, owners, trans, ic):
    """Qualifying filings from one quarter's SUBMISSION, REPORTINGOWNER and NONDERIV_TRANS tables (strings).
    Returns DataFrame: accession, date ('YYYY-MM-DD' filing date), cik, symbol (as filed), usd, owners
    ('cik;cik' of the officers/directors on the filing)."""
    sub = sub[sub["DOCUMENT_TYPE"] == "4"]                                   # originals only: no 4/A, no Form 5
    od = owners[owners["RPTOWNER_RELATIONSHIP"].str.contains("officer|director", case=False, na=False)]
    t = trans[(trans["TRANS_CODE"] == "P") & (trans["TRANS_ACQUIRED_DISP_CD"] == "A")
              & ~trans["SECURITY_TITLE"].fillna("").str.contains(ic["exclude_titles"], case=False)].copy()
    t["usd"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce") * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
    t = t[t["usd"] > 0]
    f = t.groupby("ACCESSION_NUMBER", as_index=False)["usd"].sum()
    f = f[f["usd"] >= ic["min_usd"]]
    who = od.groupby("ACCESSION_NUMBER")["RPTOWNERCIK"].agg(lambda x: ";".join(sorted(set(x)))).rename("owners")
    f = f.merge(sub[["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"]], on="ACCESSION_NUMBER")
    f = f.merge(who, left_on="ACCESSION_NUMBER", right_index=True)          # inner: needs an officer/director
    out = pd.DataFrame({"accession": f["ACCESSION_NUMBER"],
                        "date": pd.to_datetime(f["FILING_DATE"], format="%d-%b-%Y").dt.strftime("%Y-%m-%d"),
                        "cik": f["ISSUERCIK"].str.lstrip("0"), "symbol": f["ISSUERTRADINGSYMBOL"].fillna(""),
                        "usd": f["usd"], "owners": f["owners"]})
    return out.sort_values(["date", "accession"]).reset_index(drop=True)


def load_filings(ic, cache=CACHE):
    """All qualifying filings of the research years (parsed once, cached as purchases.csv)."""
    path = os.path.join(cache, "purchases.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"cik": str, "symbol": str, "owners": str}, keep_default_na=False)
    parts = []
    for y in range(ic["first_year"], ic["last_year"] + 1):
        for q in range(1, 5):
            z = zipfile.ZipFile(os.path.join(cache, f"{y}q{q}_form345.zip"))
            rd = lambda n: pd.read_csv(z.open(n), sep="\t", dtype=str, quoting=3, on_bad_lines="warn")
            parts.append(qualify(rd("SUBMISSION.tsv"), rd("REPORTINGOWNER.tsv"), rd("NONDERIV_TRANS.tsv"), ic))
    f = pd.concat(parts, ignore_index=True).drop_duplicates("accession")
    f.to_csv(path, index=False)
    return f


def norm_symbol(s):
    """'brk-b ' -> 'BRK.B'; 'NYSE: XOM' -> 'XOM'; empty or 'NONE' -> ''."""
    s = str(s).upper().replace("NYSE:", "").replace("NASDAQ:", "").strip().strip("$")
    s = s.replace(",", " ").replace(";", " ").split(" ")[0] if s else ""
    s = s.replace("-", ".").replace("/", ".")
    return "" if s in ("", "NONE", "N/A", "NA") else s


def decision_days(filing_dates, trading_dates):
    """Index of the close where each filing is first usable: the first trading day AFTER its filing date (a filing
    may be accepted until 10 pm, so it is never assumed known on its own date). The buy fills at the next open."""
    return np.searchsorted(np.asarray(trading_dates), np.asarray(filing_dates), side="right")


def cluster_filter(f, n_insiders, days):
    """Keep filings where >= n_insiders different officers/directors filed qualifying buys on the same company within
    the last `days` calendar days (this filing included). n_insiders = 1 keeps everything."""
    if n_insiders <= 1:
        return f
    keep = []
    d = pd.to_datetime(f["date"])
    for _, g in f.groupby("cik"):
        dates, owners = d[g.index], g["owners"].str.split(";")
        for i in g.index:
            win = (dates <= d[i]) & (dates > d[i] - pd.Timedelta(days=days))
            if len(set().union(*owners[win[win].index])) >= n_insiders:
                keep.append(i)
    return f.loc[sorted(keep)]


def map_filings(f, sp, R, hidden):
    """Split qualifying filings into tradeable signals and the rest. Returns (signals DataFrame with day, col, usd,
    ticker, year; stats {year: Counter-like dict}; missing DataFrame of members without prices: ticker, date, year)."""
    f = f.copy()
    f["ticker"] = f["symbol"].map(norm_symbol)
    span_of = []
    for t, d in zip(f["ticker"], f["date"]):
        k = None
        for i, (s, e) in enumerate(sp.get(t, [])):
            if s <= d and (e is None or d <= e):
                k = i
        span_of.append(k)
    f["span"] = span_of
    f["year"] = f["date"].str[:4].astype(int)
    f = f[f["span"].notna()].copy()                                         # S&P 500 members on the filing date
    usual = f.groupby(["ticker", "span"])["cik"].agg(lambda x: x.value_counts().index[0])
    f["cik_ok"] = [usual[(t, s)] == c for t, s, c in zip(f["ticker"], f["span"], f["cik"])]
    col = {t: j for j, t in enumerate(R["tickers"])}
    status, day, cols = [], [], []
    days = decision_days(f["date"], R["dates"])
    for t, ok, dd in zip(f["ticker"], f["cik_ok"], days):
        j = col.get(t)
        if not ok:
            st = "dropped: CIK"
        elif t in hidden:
            st = "hidden"
        elif j is None:
            st = "missing"
        elif dd >= len(R["dates"]) or not (R["member"][dd, j] and np.isfinite(R["close"][dd, j])):
            st = "dropped: data rules"
        else:
            st = "tradeable"
        status.append(st)
        day.append(int(dd))
        cols.append(-1 if j is None else j)
    f["status"], f["day"], f["col"] = status, day, cols
    stats = {int(y): g["status"].value_counts().to_dict() for y, g in f.groupby("year")}
    sig = (f[f["status"] == "tradeable"].groupby(["day", "col"], as_index=False)
           .agg(usd=("usd", "sum"), ticker=("ticker", "first"), year=("year", "first")))
    return sig, stats, f[f["status"] == "missing"][["ticker", "date", "year", "usd"]]


# ---- strategy and benchmark ---------------------------------------------------------------------------------
class Insider:
    """Fixed slots: each signal (decision day, column, $ bought) takes a free 1/k slot (biggest purchase first on a
    crowded day), held hold_days trading days, never topped up. Daily decisions."""

    def __init__(self, signals, hold_days=126, k=20):
        self.hold, self.k = int(hold_days), int(k)
        self.by_day = {}
        for d, j, usd in zip(signals["day"], signals["col"], signals["usd"]):
            self.by_day.setdefault(int(d), []).append((-float(usd), int(j)))
        self.book, self.eligible, self.taken, self.full_days, self.days = {}, {}, {}, 0, 0

    def decisions(self, P, a, b):
        return [a - 1] + list(range(a, b - 1))

    def targets(self, P, t, held):
        self.book = {j: e for j, e in self.book.items() if j in held and t - e < self.hold}
        y = int(P["dates"][t][:4])
        buys = {}
        for _, j in sorted(self.by_day.get(t, [])):
            if j in self.book or j in buys:
                continue
            self.eligible[y] = self.eligible.get(y, 0) + 1
            if len(self.book) + len(buys) < self.k:
                buys[j] = 1 / self.k
                self.taken[y] = self.taken.get(y, 0) + 1
        keep = set(self.book)
        self.book.update({j: t for j in buys})
        self.days += 1
        self.full_days += len(self.book) >= self.k
        return buys, keep


class YearlyEW(BuyHold):
    """Equal weight of every member with a price, rebalanced at each year's last close (and at the start)."""

    def __init__(self):
        super().__init__(spy=False)

    def decisions(self, P, a, b):
        d = P["dates"]
        return [a - 1] + [t for t in range(a, b - 1) if d[t][:4] != d[t + 1][:4]]


# ---- the experiment -----------------------------------------------------------------------------------------
def honest_days(dates, sim, mult=1.0):
    """Honest slippage per side for each day (portfolio.robustness.honest_costs by year) x mult; NaN outside."""
    years = np.array([int(x[:4]) for x in dates])
    out = np.full(len(dates), np.nan)
    for e in sim["portfolio"]["robustness"]["honest_costs"]:
        out[(years >= e["from"]) & (years <= e["to"])] = e["pct"] / 100 * mult
    return out


def label(s):
    return ", ".join(f"{k}={v}" for k, v in s.items())


def run(R, filings, sp, hidden, sim, rails, record=tradelog.record_trial):
    """Every trial + benchmarks on the research years, honest and 2x honest costs, with and without tax.
    Returns a dict with everything the report needs."""
    ic, pfc = sim["insider"], sim["portfolio"]
    d = R["dates"]
    years = np.array([int(x[:4]) for x in d])
    a, b = int(np.searchsorted(years, ic["first_year"])), int(np.searchsorted(years, ic["last_year"] + 1))
    if a < 1 or years[b - 1] != ic["last_year"]:
        raise ValueError("research view must cover the research years")
    variants = [dict(ic["textbook"])] + [ic["textbook"] | nb for nb in ic["nearby"]]
    cfg0 = {**sim, "account": dict(sim["account"], tax_rate=0.0)}           # before-tax runs
    slips = {1: honest_days(d, sim), ic["criteria"]["cost_mult"]: honest_days(d, sim, ic["criteria"]["cost_mult"])}
    if np.isnan(slips[1][a:b]).any():
        raise ValueError("an honest cost level is missing for a research year")
    out = {"a": a, "b": b, "variants": variants, "runs": {}, "signals": {}, "missing": {}, "stats": {}, "strat": {}}
    bench = {"ew": (YearlyEW, pfc["benchmark_scale"]), "spy": (lambda: BuyHold(True), 1)}
    for m, sl in slips.items():
        for name, (mk, scale) in bench.items():
            for taxed in (False, True):
                out["runs"][(name, m, taxed)] = backtest(R, mk(), a, b, sim if taxed else cfg0, rails, scale=scale,
                                                         slip_days=sl, tax_on_sale=True)
    for v in variants:
        key = label(v)
        f = cluster_filter(filings, v["cluster"], ic["cluster_days"])
        sig, stats, missing = map_filings(f, sp, R, hidden)
        sig = sig[(sig["day"] >= a - 1) & (sig["day"] < b - 1)]
        out["signals"][key], out["stats"][key], out["missing"][key] = sig, stats, missing
        for m, sl in slips.items():
            for taxed in (False, True):
                st = Insider(sig, v["hold_days"], v["k"])
                out["runs"][(key, m, taxed)] = backtest(R, st, a, b, sim if taxed else cfg0, rails,
                                                        max_pct=pfc["max_stock_pct"], slip_days=sl, tax_on_sale=True)
                if m == 1 and taxed:
                    out["strat"][key] = st
        record("insider", key, kind="strategy")
        record("insider", key + f", costs=honest x{ic['criteria']['cost_mult']}", kind="robustness")
    for dr in ic["delisting_returns"]:
        record("insider", label(variants[0]) + f", delist={dr:+.0%}", kind="robustness")
    return out


# ---- numbers ------------------------------------------------------------------------------------------------
def year_returns(curve, dates, a, b):
    """{year: return} from an account curve (start, each close a..b-1, after the final sale)."""
    vals = np.append(curve[1:-1], curve[-1])                               # last close replaced by the final value
    days = dates[a:b]
    out, prev = {}, curve[0]
    for y in sorted({int(x[:4]) for x in days}):
        last = max(i for i, x in enumerate(days) if int(x[:4]) == y)
        out[y] = vals[last] / prev - 1
        prev = vals[last]
    return out


def positions(fills, dates):
    """[(entry year, return)] of each position: weighted buy price to weighted sell price, per column episode."""
    open_, out = {}, []
    for i, j, q, px in fills:
        e = open_.setdefault(j, {"q": 0.0, "cost": 0.0, "sold": 0.0, "proc": 0.0, "day": i})
        if q > 0:
            e["q"] += q
            e["cost"] += q * px
        else:
            e["sold"] += -q
            e["proc"] += -q * px
            if e["sold"] >= e["q"] - 1e-9:
                out.append((int(dates[e["day"]][:4]), e["proc"] / e["cost"] - 1 if e["cost"] > 0 else 0.0))
                del open_[j]
    return out


def criteria(s, e, s_b, e_b, s2, e2, dates, a, b, bar, ic):
    """The five pre-registered tests. s/e = strategy/EW after tax at honest cost, s_b/e_b before tax (Sharpe),
    s2/e2 after tax at 2x honest cost. Returns [(name, detail, ok)] and the yearly edges."""
    cr = ic["criteria"]
    ys, ye = year_returns(s["curve"], dates, a, b), year_returns(e["curve"], dates, a, b)
    edge = {y: ys[y] - ye[y] for y in ys}
    tot = sum(edge.values())
    sh_s, sh_e, ex = sharpe([s_b["daily"]]), sharpe([e_b["daily"]]), sharpe([s_b["daily"] - e_b["daily"]])
    wins = sum(v > 0 for v in edge.values())
    top = max(edge.values())
    rows = [("Higher after-tax return than equal weight",
             f"${1000 * (1 + s['ret']):,.0f} vs ${1000 * (1 + e['ret']):,.0f}", s["ret"] > e["ret"]),
            (f"Higher Sharpe AND its edge clears the luck bar ({bar:.2f})",
             f"Sharpe {sh_s:.2f} vs {sh_e:.2f}; Sharpe of the daily difference {ex:+.2f}", sh_s > sh_e and ex >= bar),
            (f"Beats equal weight in at least {cr['min_years']} of {len(edge)} years", f"{wins} of {len(edge)}",
             wins >= cr["min_years"]),
            (f"Still beats equal weight at {cr['cost_mult']}x honest costs",
             f"${1000 * (1 + s2['ret']):,.0f} vs ${1000 * (1 + e2['ret']):,.0f}", s2["ret"] > e2["ret"]),
            (f"Edge not concentrated (no year > {cr['max_year_share']:.0%} of the total)",
             f"total {tot * 100:+.1f} points, biggest year {top * 100:+.1f}"
             + (f" ({top / tot:.0%} of it)" if tot > 0 else ""), tot > 0 and top <= cr["max_year_share"] * tot)]
    return rows, edge


def dedupe_missing(miss, dates, hold):
    """Count missing filings the way real signals are counted: one per company per decision day, and none while that
    company's (phantom) slot would still be held. Added AFTER the first run: the literal formula counted every filing,
    so a dead company whose insiders filed ten times took ten slots at once (a held stock is never bought again).
    The corrected stress also compounds the phantom losses (the literal formula adds them up as shares of the FINAL
    value, which can push the account below zero)."""
    keep, last = [], {}
    days = decision_days(miss["date"], dates)
    for i, t, dd in sorted(zip(miss.index, miss["ticker"], days), key=lambda x: x[2]):
        if t not in last or dd - last[t] >= hold:
            keep.append(i)
            last[t] = dd
    return miss.loc[sorted(keep)]


def stress(out, key, R, sp, hidden, ic, sim, dedupe=False):
    """Survivorship stress (pre-registered formulas; dedupe=True counts missing signals like real ones, see
    dedupe_missing). Returns [(d, strategy final, EW final)] after tax, honest cost."""
    a, b, d = out["a"], out["b"], R["dates"]
    s, e = out["runs"][(key, 1, True)], out["runs"][("ew", 1, True)]
    st = out["strat"][key]
    pos = positions(s["fills"], d)
    ye = year_returns(e["curve"], d, a, b)
    miss = out["missing"][key]
    miss = miss[(miss["year"] >= ic["first_year"]) & (miss["year"] <= ic["last_year"])]
    v = next(v for v in out["variants"] if label(v) == key)
    k = v["k"]
    if dedupe:
        miss = dedupe_missing(miss, d, v["hold_days"])
    rows = []
    for dr in ic["delisting_returns"]:
        sf, ef = s["curve"][-1], e["curve"][-1]
        ds = de = 0.0
        gs = ge = 1.0                                          # corrected: each phantom loss compounds
        for y, g in miss.groupby("year"):
            q = st.taken.get(y, 0) / st.eligible[y] if st.eligible.get(y) else 0.0
            r = [x for yy, x in pos if yy == y]
            hit_s = q * 0.9 / k * (dr - (np.mean(r) if r else 0.0))
            first = d[int(np.searchsorted(np.array([int(x[:4]) for x in d]), y))]
            n_all = sum(1 for t, ss in sp.items() if t not in hidden and any(a_ <= first and (e_ is None or first <= e_)
                                                                               for a_, e_ in ss))
            members = {t for t in g["ticker"] if any(a_ <= first and (e_ is None or first <= e_) for a_, e_ in sp.get(t, []))}
            hit_e = 0.9 / max(n_all, 1) * (dr - ye.get(y, 0.0))
            ds += len(g) * hit_s * sf
            de += len(members) * hit_e * ef
            gs *= (1 + hit_s) ** len(g)
            ge *= (1 + hit_e) ** len(members)
        rows.append((dr, sf * gs, ef * ge) if dedupe else (dr, sf + ds, ef + de))
    return rows


def report(out, R, sp, hidden, sim, n_trials, n_robust):
    ic = sim["insider"]
    a, b, d = out["a"], out["b"], R["dates"]
    tb = label(out["variants"][0])
    years = list(range(ic["first_year"], ic["last_year"] + 1))
    bar = luck_bar(n_trials, len(years))
    run = out["runs"]
    L = [f"INSIDER BUYING (research period {d[a]}..{d[b - 1]}, one $1,000 account compounding; S&P 500 members as of "
         "each date, held-out stocks and the test period hidden)",
         "Pre-registered: docs/insider-preregistration.md (committed before any code or result).",
         "Rule: officer/director open-market purchases >= $10,000 (original Form 4s); buy at the open of the 2nd trading "
         "day after the filing date; 20 fixed slots of 1/20; hold; biggest purchase first when slots are scarce.",
         "Costs: honest by era (0.05% 2006-07, 0.10% 2008-09, 0.03% 2010-15 per side) + fees; 25% tax at each sale "
         "with a gain (losses carried forward).", ""]

    def line(name, key, m=1):
        at, bt = run[(key, m, True)], run[(key, m, False)]
        cagr = (1 + at["ret"]) ** (1 / len(years)) - 1
        return (f"  {name:<34} ${1000 * (1 + at['ret']):>6,.0f} ({at['ret']:+5.0%})  ${1000 * (1 + bt['ret']):>6,.0f} "
                f"({bt['ret']:+5.0%})  {bt['max_dd']:6.1%}  {cagr:+6.1%}  {cagr / bt['max_dd']:7.2f}  "
                f"{sharpe([bt['daily']]):6.2f}  {bt['invested']:5.0%}  {bt['trades']:6.0f}  ${at['costs']:5,.0f}  "
                f"${at['taxes']:5,.0f}")

    hdr = (f"  {'':<34} {'after tax':>15}  {'before tax':>15}  {'max DD':>6}  {'CAGR':>6}  {'CAGR/DD':>7}  "
           f"{'Sharpe':>6}  {'inv.':>5}  {'trades':>6}  {'costs':>6}  {'taxes':>6}")
    L += ["1) WHOLE PERIOD 2006-2015 (honest costs)", hdr]
    names = {label(v): ("TEXTBOOK: " if i == 0 else "") + (f"hold {v['hold_days']}d" + (", cluster 2+" if v["cluster"] > 1 else ""))
             for i, v in enumerate(out["variants"])}
    for v in out["variants"]:
        L.append(line(names[label(v)], label(v)))
    L += [line("Equal-weight buy & hold (yearly)", "ew"), line("SPY buy & hold", "spy")]
    L += ["  CAGR/DD = annualized after-tax return / max drawdown; max DD, Sharpe, invested from the before-tax run.", ""]

    ys = {k: year_returns(run[(k, 1, True)]["curve"], d, a, b) for k in (tb, "ew", "spy")}
    yb = {k: year_returns(run[(k, 1, False)]["curve"], d, a, b) for k in (tb, "ew", "spy")}
    s_run = run[(tb, 1, True)]
    vals = np.append(s_run["curve"][1:-1], s_run["curve"][-1])
    L += ["2) BY YEAR (textbook rule; after tax unless noted; $ = change of the compounding account that year)",
          f"  {'year':<5} {'strategy':>9} {'$':>7} {'before tax':>10} {'equal wt':>9} {'SPY':>7} {'edge':>7}  "
          f"{'max DD':>6} {'Sharpe':>6} {'inv.':>5} {'trades':>6} {'costs':>6}"]
    dyear = np.array([int(x[:4]) for x in d[a:b]])
    prev = s_run["curve"][0]
    bt = run[(tb, 1, False)]
    for y in years:
        m = dyear == y
        idx = np.flatnonzero(m)
        seg = bt["curve"][1:-1][idx]
        pk = np.maximum.accumulate(seg)
        tr = sum(1 for f in bt["fills"] if int(d[f[0]][:4]) == y)
        dv = vals[idx[-1]] - prev
        prev = vals[idx[-1]]
        L.append(f"  {y:<5} {ys[tb][y]:>+9.1%} {'-' if dv < 0 else '+'}${abs(dv):>5,.0f} {yb[tb][y]:>+10.1%} "
                 f"{ys['ew'][y]:>+9.1%} {ys['spy'][y]:>+7.1%} {(ys[tb][y] - ys['ew'][y]) * 100:>+6.1f}p  "
                 f"{np.max((pk - seg) / pk):>6.1%} {sharpe([bt['daily'][idx]]):>6.2f} "
                 f"{np.mean(bt['invested_day'][idx]):>5.0%} {tr:>6} ${s_run['costs_day'][idx].sum():>5,.0f}"
                 + ("   <- 2008" if y == 2008 else ""))
    L += [f"  2008 alone: strategy {ys[tb][2008]:+.1%}, equal weight {ys['ew'][2008]:+.1%}, SPY {ys['spy'][2008]:+.1%} "
          "(after tax).", ""]

    st, stats, sig = out["strat"][tb], out["stats"][tb], out["signals"][tb]
    L += ["3) SIGNALS (textbook; S&P 500 members on the filing date)",
          f"  {'year':<5} {'qualifying':>10} {'tradeable':>9} {'got a slot':>10} {'missing prices':>14} {'hidden':>6} "
          f"{'dropped (CIK/data)':>18}"]
    for y in years:
        s_ = stats.get(y, {})
        tot = sum(s_.values())
        L.append(f"  {y:<5} {tot:>10} {s_.get('tradeable', 0):>9} {st.taken.get(y, 0):>10} "
                 f"{s_.get('missing', 0):>8} ({s_.get('missing', 0) / max(tot, 1):>4.0%}) {s_.get('hidden', 0):>6} "
                 f"{s_.get('dropped: CIK', 0):>8}/{s_.get('dropped: data rules', 0):<8}")
    adv_pick = [R["adv"][f[0], f[1]] for f in s_run["fills"] if f[2] > 0 and np.isfinite(R["adv"][f[0], f[1]])]
    adv_med = [np.nanmedian(np.where(R["member"][f[0]], R["adv"][f[0]], np.nan)) for f in s_run["fills"] if f[2] > 0]
    L += [f"  Days with an empty slot (fewer than 20 holdings at the close): {1 - st.full_days / max(st.days, 1):.0%}.",
          f"  Company size (20-day average $ volume at entry): picks median ${np.median(adv_pick) / 1e6:,.0f}M/day vs "
          f"the median member's ${np.median(adv_med) / 1e6:,.0f}M/day.", ""]

    L += [f"4) PRE-REGISTERED CRITERIA (textbook vs equal weight; luck bar for {n_trials} trials over {len(years)} years: "
          f"{bar:.2f})"]
    m2 = ic["criteria"]["cost_mult"]
    rows, edge = criteria(run[(tb, 1, True)], run[("ew", 1, True)], run[(tb, 1, False)], run[("ew", 1, False)],
                          run[(tb, m2, True)], run[("ew", m2, True)], d, a, b, bar, ic)
    for n, x, ok in rows:
        L.append(f"  {'PASS' if ok else 'FAIL'}  {n}: {x}")
    passed = all(ok for *_, ok in rows)
    L += [f"  VERDICT: {'PASS' if passed else 'FAIL'} ({sum(ok for *_, ok in rows)} of 5 criteria met)", "",
          "5) SENSITIVITY TRIALS (same criteria; information only, they can't rescue or sink the textbook rule)"]
    for v in out["variants"][1:]:
        k = label(v)
        r2, _ = criteria(run[(k, 1, True)], run[("ew", 1, True)], run[(k, 1, False)], run[("ew", 1, False)],
                         run[(k, m2, True)], run[("ew", m2, True)], d, a, b, bar, ic)
        fails = [str(i + 1) for i, (*_, ok) in enumerate(r2) if not ok]
        L.append(f"  {names[k]:<18} {'PASS' if not fails else 'FAIL'}" + (f" (fails {', '.join(fails)})" if fails else "")
                 + f"   after tax ${1000 * (1 + run[(k, 1, True)]['ret']):,.0f}")

    L += ["", "6) SURVIVORSHIP STRESS (signals on members without prices, mostly dead companies; pre-registered formulas;"
              " after tax, honest costs)",
          f"  {'scenario':<36} {'strategy':>9} {'equal wt':>9} {'edge':>8}"]
    s_f, e_f = run[(tb, 1, True)]["curve"][-1], run[("ew", 1, True)]["curve"][-1]
    L.append(f"  {'as measured':<36} ${s_f:>8,.0f} ${e_f:>8,.0f} {'-' if s_f < e_f else '+'}${abs(s_f - e_f):>6,.0f}")
    for dedupe, name in ((False, "literal (pre-registered)"), (True, "corrected (after 1st run)")):
        for dr, sf, ef in stress(out, tb, R, sp, hidden, ic, sim, dedupe):
            L.append(f"  {name + ', ' + format(dr, '+.0%'):<36} ${sf:>8,.0f} ${ef:>8,.0f} "
                     f"{'-' if sf < ef else '+'}${abs(sf - ef):>6,.0f}")
    L += ["  The literal formula has two flaws found after the first run: it counts every missing FILING (a dead company",
          "  with 10 insider filings takes 10 slots at once) and it ADDS the phantom losses as shares of the final value,",
          "  so the account can go below zero (impossible). The corrected line counts missing signals like real ones (one",
          "  per company per day, not again while held) and compounds the losses. Both fixes came after seeing the",
          "  literal result; the verdict above doesn't depend on either line."]
    L += ["", "7) LUCK",
          f"  Strategy trials on research data so far: {n_trials} (portfolio 14 + trend 3 + insider 4); robustness "
          f"re-scorings {n_robust} (not counted). Luck bar over {len(years)} years: {bar:.2f}.", "",
          "CAVEATS: survivorship (members without Yahoo prices can't be traded; see 3 and 6); the filing time is "
          "conservative (up to a day late); taxes paid at each sale at a flat 25%; dividends inside adjusted prices, "
          "untaxed; company size is a $-volume proxy."]
    return "\n".join(L), {"passed": passed, "criteria": rows, "edge": edge}
