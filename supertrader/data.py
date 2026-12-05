"""Market data: download from Yahoo's free chart API (the same source the day-trader-skill pack uses),
adjust for splits and dividends, check quality, and cache as CSV so backtests never touch the internet.

Adjusted prices: after a 2-for-1 split, old prices are halved so the chart has no fake 50% crash.
Yahoo already does that for splits. For dividends we scale old prices by Yahoo's adjclose/close
ratio, for daily AND hourly bars, so signals and fills both use the same adjusted series.
"""
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

CACHE = os.path.join("data", "cache")
UA = "Mozilla/5.0 (compatible; super-trader/0.1)"    # generic client name, nothing personal
PAUSE, BACKOFF = 0.5, 5.0          # seconds between requests / after a 429, as in the pack
HOSTS = ("query2", "query1")
NY = "America/New_York"
HOUR_STARTS = [570, 630, 690, 750, 810, 870, 930]   # Yahoo's 1h bars start 9:30, 10:30 ... 15:30 (minutes)
JUMP = 0.25                        # flag any one-bar move bigger than 25%
PX = ["open", "high", "low", "close"]


def _url(sym, interval, host):
    # range=730d is the most 1h history Yahoo serves; range=max with 1d silently returns MONTHLY bars, so ask by date.
    span = "range=730d" if interval == "1h" else f"period1=0&period2={int(time.time())}"
    return (f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym.replace('.', '-')}"
            f"?{span}&interval={interval}&events=div%7Csplit&includeAdjustedClose=true")


def fetch(sym, interval):
    """One chart request, with the pack's retry rules: query2 first, one retry after a 429, then query1."""
    last = None
    for host in HOSTS:
        for attempt in (0, 1):
            try:
                req = urllib.request.Request(_url(sym, interval, host),
                                             headers={"User-Agent": UA, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    res = json.loads(r.read())["chart"]["result"]
                if not res:
                    raise RuntimeError(f"Yahoo has no data for {sym}")
                return res[0]
            except urllib.error.HTTPError as e:
                last = e.code
                if e.code == 429 and attempt == 0:
                    time.sleep(BACKOFF)
                    continue
                if e.code == 429 or e.code >= 500:
                    break
                raise RuntimeError(f"Yahoo answered HTTP {e.code} for {sym}") from None
        time.sleep(PAUSE)
    raise RuntimeError(f"Yahoo failed for {sym} (last HTTP {last}); try again later")


def to_frame(res, interval):
    """Yahoo JSON -> DataFrame indexed by New York time (no timezone attached). Only finished bars."""
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q.get(k) for k in PX + ["volume"]}, dtype=float)
    df.index = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(NY).tz_localize(None)
    if interval == "1d":
        df.index = df.index.normalize()
        df["adjclose"] = np.array(res["indicators"]["adjclose"][0]["adjclose"], dtype=float)
    df = df[~df.index.duplicated(keep="last")]
    now = pd.Timestamp.now(tz=NY).tz_localize(None)
    if now.hour * 60 + now.minute < 16 * 60:   # market still open today: today's bars aren't finished
        df = df[df.index.normalize() < now.normalize()]
    return df


def adjust_daily(d):
    """Daily bars scaled by adjclose/close (dividends; splits are already in). Returns (bars, factor by date)."""
    f = (d["adjclose"] / d["close"]).ffill().fillna(1.0)
    out = d[PX].mul(f, axis=0)
    out["volume"] = d["volume"]
    return out, f


def adjust_hourly(h, factor):
    """Hourly bars scaled by the same day's daily factor, so both series line up."""
    fh = factor.reindex(h.index.normalize(), method="ffill").fillna(1.0).to_numpy()
    h = h.copy()
    h[PX] = h[PX].to_numpy() * fh[:, None]
    return h


def clean(df, interval, ref=None):
    """Skip bad rows, repair impossible bars, flag suspicious ones. Returns (df, report).

    ref: SPY's cleaned bars, used as the market calendar to spot missing days and short days."""
    rep = {}
    if interval == "1h":
        on_grid = np.isin(df.index.hour * 60 + df.index.minute, HOUR_STARTS)
        rep["off_grid"] = int((~on_grid).sum())          # e.g. Yahoo's 16:00 closing tick
        df = df[on_grid]
    weekday = df.index.dayofweek < 5
    rep["weekend"] = int((~weekday).sum())
    df = df[weekday]
    nan = df[PX].isna().any(axis=1)
    rep["no_price"] = int(nan.sum())
    df = df[~nan]
    bad = (df[PX] <= 0).any(axis=1)
    rep["bad_price"] = int(bad.sum())
    df = df[~bad]
    hi, lo = df[PX].max(axis=1), df[PX].min(axis=1)
    rep["fixed_ohlc"] = int(((df["high"] < hi) | (df["low"] > lo)).sum())   # e.g. close above the high
    df = df.assign(high=hi, low=lo, volume=df["volume"].fillna(0))
    jumps = (df["close"] / df["close"].shift(1) - 1).abs() > JUMP
    rep["jumps"] = [str(t) for t in df.index[jumps]]
    days = df.index.normalize()
    if ref is not None:
        ref_days = ref.index.normalize()
        span = ref_days[(ref_days >= days.min()) & (ref_days <= days.max())].unique()
        rep["missing_days"] = int(len(span.difference(days.unique())))
    if interval == "1h":
        # A full day has 7 bars. Early-close days (e.g. the day after Thanksgiving) run 9:30 to ~12:30 only;
        # any other short day is a hole in Yahoo's data. (Not checked against SPY: SPY can have holes too.)
        g = pd.Series(df.index.hour * 60 + df.index.minute, index=days).groupby(level=0)
        early_close = (g.min() == 570) & (g.max() <= 750) & (g.size() >= 3)
        short = (g.size() < 7) & ~early_close
        rep["short_days"] = [str(t.date()) for t in short.index[short]]
    return df, rep


def _issues(rep):
    """Report dict -> short text listing only what was found."""
    parts = [f"{k} {v}" for k, v in rep.items() if isinstance(v, int) and v]
    for k in ("jumps", "short_days"):
        if rep.get(k):
            parts.append(f"{k} {len(rep[k])} ({', '.join(rep[k][:3])}{'...' if len(rep[k]) > 3 else ''})")
    return "; ".join(parts) or "clean"


def download(tickers, cache=CACHE):
    """Fetch 1h + daily bars for every ticker, adjust, clean, cache, and print what was found."""
    for sub in ("1h", "1d"):
        os.makedirs(os.path.join(cache, sub), exist_ok=True)
    ref = {}
    order = ["SPY"] + [t for t in tickers if t != "SPY"]    # SPY first: it is the market calendar
    for sym in order:
        try:
            d_raw = to_frame(fetch(sym, "1d"), "1d")
            time.sleep(PAUSE)
            h_raw = to_frame(fetch(sym, "1h"), "1h")
            time.sleep(PAUSE)
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            print(f"{sym:6} FAILED: {e}")
            continue
        d, factor = adjust_daily(d_raw)
        d, rep_d = clean(d, "1d", ref.get("1d"))
        h, rep_h = clean(adjust_hourly(h_raw, factor), "1h", ref.get("1h"))
        if sym == "SPY":
            ref = {"1d": d, "1h": h}
        d.to_csv(os.path.join(cache, "1d", f"{sym}.csv"), index_label="time", date_format="%Y-%m-%d")
        h.to_csv(os.path.join(cache, "1h", f"{sym}.csv"), index_label="time", date_format="%Y-%m-%d %H:%M")
        bh = h["close"].iloc[-1] / h["open"].iloc[0] - 1
        print(f"{sym:6} 1h {len(h):5} bars {h.index[0].date()}..{h.index[-1].date()} (stock {bh:+6.1%}) "
              f"| {_issues(rep_h)}\n{'':6} 1d {len(d):5} bars {d.index[0].date()}..{d.index[-1].date()} "
              f"| {_issues(rep_d)}")
    print("\nKey: off_grid = non-hourly ticks skipped; no_price/bad_price = rows skipped; fixed_ohlc = "
          "high/low repaired;\n     jumps = one-bar moves > 25% (kept, check them); missing_days = days SPY "
          "traded but this stock has no bars;\n     short_days = days with missing hourly bars (early closes "
          "excluded). Backtests skip over the holes.")


def make_bars(times, open_, high, low, close, volume, adv, intraday):
    """The plain arrays the backtester reads. times are 'YYYY-MM-DD HH:MM' (1h) or 'YYYY-MM-DD' (1d)."""
    times = np.asarray(times, dtype=str)
    _, day = np.unique([t[:10] for t in times], return_inverse=True)    # trading-day number 0, 1, 2...
    if intraday:
        minute = np.array([int(t[11:13]) * 60 + int(t[14:16]) for t in times])
        edge = (minute == 570) | (minute + 60 > 15 * 60)    # first hour, or a bar reaching into the last hour
    else:
        minute = np.full(len(times), 570)                   # daily bars: fills happen at the 9:30 open
        edge = np.ones(len(times), dtype=bool)
    f = lambda x: np.asarray(x, dtype=float)
    return {"time": times, "open": f(open_), "high": f(high), "low": f(low), "close": f(close),
            "volume": f(volume), "adv": f(adv), "edge": edge, "day": day, "minute": minute,
            "last_of_day": np.append(day[1:] != day[:-1], True), "intraday": intraday}


def load(sym, interval, cache=CACHE):
    """Read cached bars for one ticker (no internet). adv = average dollar volume of the 20 days BEFORE each bar's day."""
    d = pd.read_csv(os.path.join(cache, "1d", f"{sym}.csv"), index_col="time", parse_dates=True)
    adv = (d["close"] * d["volume"]).rolling(20).mean().shift(1)
    if interval == "1d":
        df, adv_bar, fmt = d, adv.to_numpy(), "%Y-%m-%d"
    else:
        df = pd.read_csv(os.path.join(cache, "1h", f"{sym}.csv"), index_col="time", parse_dates=True)
        adv_bar, fmt = adv.reindex(df.index.normalize()).to_numpy(), "%Y-%m-%d %H:%M"
    return make_bars(df.index.strftime(fmt), df["open"], df["high"], df["low"], df["close"],
                     df["volume"], adv_bar, interval == "1h")
