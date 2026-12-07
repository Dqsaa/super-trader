"""Data for the portfolio research phase (daily bars only, cached in data/cache/pf/ so Part 1/2's cache never changes).

Universe = the S&P 500 as it was on each date, from 1996 on. The list of past members comes from a free,
MIT-licensed project (github.com/fja05680/sp500): `ticker_start_end.csv` gives each ticker's time(s) in the index.
On every rebalance day a strategy may only pick stocks that were members THAT day: no "future winners" added in
hindsight, the biggest part of survivorship bias. What's still missing: companies Yahoo no longer has data for
(many that went bankrupt or were bought). `coverage()` measures how many members have data, year by year.

Ticker reuse: an old ticker can now belong to a different company (e.g. AAL meant two companies). A membership
span only counts if the downloaded prices already exist when the span starts (within a month). If they start
later, the data probably belongs to someone else, and that span is dropped. A span is also dropped if the stock's
median dollar volume during it is under $1M a day or its price ever passes $1M (Yahoo garbage, or a small company's
prices under a giant's old ticker: found 2026-12-06 for EP, AIT 1996-99 and PARA).

Earnings dates come from SEC EDGAR: the acceptance time of each 8-K that reports "Item 2.02 Results of Operations
and Financial Condition" (the earnings press release). Item 2.02 exists since August 2004, so earnings data starts
then. SEC requires a real contact in every request's User-Agent: we read `sec_user_agent` from trader/config.json
and never print or store it.
"""
import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from . import data

PF = os.path.join("data", "cache", "pf")
RAW = "https://raw.githubusercontent.com/fja05680/sp500/master/"
SOURCES = {"ticker_start_end.csv": RAW + "sp500_ticker_start_end.csv",
           "membership.csv": RAW + "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"}
SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/"
SEC_PAUSE = 0.15            # SEC allows 10 requests/second; we stay well under
REUSE_DAYS = 31             # a span's prices must exist within this many days of its start (see the top)
MIN_ADV, MAX_PRICE = 1e6, 1e6   # sanity: S&P 500 members trade far more than $1M a day and never cost $1M a share


# ---- membership ---------------------------------------------------------------------------------------------
def download_membership(pf=PF):
    """Fetch the past-members files (public GitHub, no personal data in the request)."""
    os.makedirs(pf, exist_ok=True)
    for name, url in SOURCES.items():
        req = urllib.request.Request(url, headers={"User-Agent": data.UA})
        with urllib.request.urlopen(req, timeout=60) as r, open(os.path.join(pf, name), "wb") as fh:
            fh.write(r.read())


def spans(pf=PF):
    """{ticker: [(start date, end date or None if still a member)]} from ticker_start_end.csv."""
    df = pd.read_csv(os.path.join(pf, "ticker_start_end.csv"), dtype=str).fillna("")
    out = {}
    for t, s, e in df[["ticker", "start_date", "end_date"]].itertuples(index=False):
        out.setdefault(t.strip().upper(), []).append((s, e or None))
    return out


def held_out(tickers, part2_holdout, share=0.2):
    """The tickers hidden from research entirely (~share of them), by a fixed rule anyone can re-check:
    the first byte of sha256(ticker) < share x 256. Part 2's held-out stocks are always hidden too."""
    return sorted({t for t in tickers if hashlib.sha256(t.encode()).digest()[0] < share * 256} | set(part2_holdout))


# ---- daily bars (Yahoo, reusing data.py's fetch / adjust / clean) -------------------------------------------
def download_bars(tickers, pf=PF, refresh=False):
    """Daily bars for SPY + every ticker into pf/1d/. Skips tickers already cached unless refresh. Returns
    (downloaded, failed) lists; failures are normal for old tickers Yahoo no longer has."""
    os.makedirs(os.path.join(pf, "1d"), exist_ok=True)
    order = ["SPY"] + sorted(set(tickers) - {"SPY"})
    ok, failed = [], []
    for n, sym in enumerate(order, 1):
        path = os.path.join(pf, "1d", f"{sym}.csv")
        if os.path.exists(path) and not refresh:
            ok.append(sym)
            continue
        try:
            d, _ = data.adjust_daily(data.to_frame(data.fetch(sym, "1d"), "1d"))
            d, _ = data.clean(d, "1d")
            if len(d) < 30:
                raise RuntimeError("fewer than 30 daily bars")
            d.to_csv(path, index_label="time", date_format="%Y-%m-%d")
            ok.append(sym)
        except (RuntimeError, OSError, KeyError, ValueError, TypeError) as e:
            failed.append((sym, str(e)[:80]))
        time.sleep(data.PAUSE)
        if n % 50 == 0:
            print(f"  {n}/{len(order)} tickers ({len(failed)} without data so far)", flush=True)
    with open(os.path.join(pf, "missing.csv"), "w", encoding="utf-8") as fh:
        fh.write("ticker,reason\n" + "".join(f"{s},{r.replace(',', ';')}\n" for s, r in failed))
    return ok, failed


def build_panel(pf=PF):
    """All cached daily bars on SPY's calendar, as one compressed file (much faster to load than 1,000 CSVs).
    Arrays are days x tickers, NaN where a stock has no bar. adv = average dollar volume of the 20 days before."""
    spy = pd.read_csv(os.path.join(pf, "1d", "SPY.csv"), index_col="time", parse_dates=True)
    cal = spy.index
    names = sorted(f[:-4] for f in os.listdir(os.path.join(pf, "1d")) if f.endswith(".csv"))
    o, c, adv = (np.full((len(cal), len(names)), np.nan) for _ in range(3))
    for j, sym in enumerate(names):
        d = pd.read_csv(os.path.join(pf, "1d", f"{sym}.csv"), index_col="time", parse_dates=True)
        a = (d["close"] * d["volume"]).rolling(20).mean().shift(1)     # on the stock's own days, like data.load
        d = d.reindex(cal)
        o[:, j], c[:, j], adv[:, j] = d["open"].to_numpy(), d["close"].to_numpy(), a.reindex(cal).to_numpy()
    np.savez(os.path.join(pf, "panel.npz"), dates=np.array(cal.strftime("%Y-%m-%d"), dtype=str), tickers=np.array(names, dtype=str),
             open=o, close=c, adv=adv)


def load_panel(pf=PF):
    """{dates, tickers, open, close, adv, member} (no internet). member[i, j] = ticker j was an S&P 500 member on
    day i AND its prices are trustworthy for that span (see the reuse rule at the top)."""
    with np.load(os.path.join(pf, "panel.npz")) as z:
        p = {k: z[k] for k in z.files}
    p["dates"], p["tickers"] = p["dates"].astype(str), p["tickers"].astype(str)
    p["member"], p["coverage"] = membership_matrix(p["dates"], p["tickers"], p["close"], spans(pf), p["adv"])
    return p


def membership_matrix(dates, tickers, close, sp, adv=None):
    """(member matrix, {year: (members with data, all members)}). A span counts only if the ticker has prices
    within REUSE_DAYS of the span's start and passes the sanity check (MIN_ADV, MAX_PRICE); it stops when the
    prices stop (delisting)."""
    member = np.zeros(close.shape, dtype=bool)
    col = {t: j for j, t in enumerate(tickers)}
    dd = dates.astype("datetime64[D]")
    years = dd.astype("datetime64[Y]").astype(int) + 1970
    total = {}
    for t, ss in sp.items():
        j = col.get(t)
        has = np.isfinite(close[:, j]) if j is not None else None
        first = dd[np.argmax(has)] if has is not None and has.any() else None
        for s, e in ss:
            a = int(np.searchsorted(dates, s))
            b = int(np.searchsorted(dates, e, side="right")) if e else len(dates)
            for y in set(years[a:b]):
                total.setdefault(int(y), [0, 0])[1] += 1       # one member-year, data or not
            if first is None or first > np.datetime64(s) + np.timedelta64(REUSE_DAYS, "D"):
                continue
            if not sane(close[a:b, j], None if adv is None else adv[a:b, j]):
                continue
            member[a:b, j] = has[a:b]
            for y in set(years[a:b][has[a:b]]):
                total[int(y)][0] += 1
    return member, {y: tuple(v) for y, v in sorted(total.items())}


def sane(close, adv):
    """False for prices that can't be an S&P 500 member's: over MAX_PRICE, or median dollar volume under MIN_ADV."""
    if np.nanmax(close, initial=0) > MAX_PRICE:
        return False
    a = adv[np.isfinite(adv)] if adv is not None else np.zeros(0)
    return not len(a) or float(np.median(a)) >= MIN_ADV


# ---- earnings dates (SEC EDGAR) -----------------------------------------------------------------------------
def user_agent(config_path=os.path.join("trader", "config.json")):
    """SEC's required contact string from trader/config.json. Refuses the placeholder. Never printed."""
    with open(config_path, encoding="utf-8") as fh:
        ua = json.load(fh).get("sec_user_agent", "")
    if "@" not in ua or "example.com" in ua:
        raise SystemExit("Fill in sec_user_agent in trader/config.json (your name and email; SEC requires it).")
    return ua


def sec_get(url, ua):
    """One SEC request (JSON), politely paced, with a retry after 429/5xx."""
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
            time.sleep(SEC_PAUSE)
            return json.loads(raw)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 + 3 * attempt)
                continue
            raise


def earnings_rows(sub):
    """[(accepted 'YYYY-MM-DD HH:MM', form)] of the earnings 8-Ks (item 2.02) in one SEC submissions table.
    SEC's acceptanceDateTime ends in 'Z' but is New York time (a known EDGAR quirk)."""
    out = []
    for form, items, acc in zip(sub.get("form", []), sub.get("items", []), sub.get("acceptanceDateTime", [])):
        if form == "8-K" and "2.02" in str(items).split(","):
            out.append((acc[:10] + " " + acc[11:16], form))
    return out


def download_earnings(tickers, ua, pf=PF):
    """Earnings 8-K acceptance times for every ticker SEC can map to a company -> pf/earnings.csv.
    shortcut: SEC's ticker map lists CURRENT tickers only, so companies that are gone (or changed ticker) get no
    earnings dates. That's extra survivorship bias in the drift strategy (see CLAUDE.md)."""
    m = sec_get(SEC_TICKERS, ua)
    cik = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in m.values()}
    rows, done = [], 0
    for t in sorted(tickers):
        if t not in cik:
            continue
        sub = sec_get(f"{SEC_SUBMISSIONS}CIK{cik[t]:010d}.json", ua)
        if not sub:
            continue
        tables = [sub["filings"]["recent"]]
        for f in sub["filings"].get("files", []):        # older filings live in extra pages
            if f.get("filingTo", "9999") >= "2004-08-01":
                tables.append(sec_get(SEC_SUBMISSIONS + f["name"], ua) or {})
        for tb in tables:
            rows += [(t, cik[t], acc) for acc, _ in earnings_rows(tb)]
        done += 1
        if done % 50 == 0:
            print(f"  earnings: {done} companies", flush=True)
    df = pd.DataFrame(rows, columns=["ticker", "cik", "accepted"]).drop_duplicates().sort_values(["ticker", "accepted"])
    df.to_csv(os.path.join(pf, "earnings.csv"), index=False)
    return df


def reaction_days(accepted, dates):
    """Trading-day index when the market can first react to each earnings release: the same day if accepted
    before the 16:00 close, else the next trading day. -1 if outside the calendar."""
    out = []
    for a in accepted:
        day, hhmm = a[:10], a[11:16]
        i = int(np.searchsorted(dates, day))                   # first trading day on/after the filing day
        if i < len(dates) and dates[i] == day and hhmm >= "16:00":
            i += 1
        out.append(i if i < len(dates) else -1)
    return np.array(out, dtype=int)


def load_earnings(dates, tickers, pf=PF):
    """[(ticker column, reaction day index)] for every earnings release with a usable reaction day."""
    path = os.path.join(pf, "earnings.csv")
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path, dtype=str)
    col = {t: j for j, t in enumerate(tickers)}
    df = df[df["ticker"].isin(col)]
    r = reaction_days(df["accepted"].tolist(), dates)
    return [(col[t], int(i)) for t, i in zip(df["ticker"], r) if i > 0]
