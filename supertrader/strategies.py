"""Strategies as DNA.

A strategy = a signal function + a schema of "genes": name -> (type, min, max, default).
Part 2's genetic algorithm only needs the schema to create, mutate and breed strategies:
pick random values inside the ranges, nudge them, or mix two parents' values.

A signal function sees bars up to and including bar t and returns two boolean arrays:
  enter[t] True -> "buy at bar t+1's open"     exit[t] True -> "sell at bar t+1's open"
It must only use past data. tests/test_lookahead.py checks every strategy in STRATEGIES.
"""
import numpy as np


def sma(x, n):
    """Simple moving average of the last n values (NaN until n values exist). Past data only."""
    out = np.full(len(x), np.nan)
    if 0 < n <= len(x):
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rolling_std(x, n):
    """Standard deviation of the last n values, via E[x^2] - E[x]^2. Past data only."""
    return np.sqrt(np.maximum(sma(x * x, n) - sma(x, n) ** 2, 0.0))


def ma_cross(bars, p):
    """Trend following: buy when the fast average crosses above the slow one, sell when it crosses back."""
    fast, slow = sorted((p["fast"], p["slow"]))
    above = sma(bars["close"], fast) > sma(bars["close"], slow)   # NaN compares False
    before = np.concatenate(([False], above[:-1]))
    return above & ~before, ~above & before


def dip_buy(bars, p):
    """Mean reversion: buy when price is unusually far below its average (z-score), sell once it recovers."""
    c, n = bars["close"], p["lookback"]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (c - sma(c, n)) / rolling_std(c, n)
    return z < p["entry_z"], z > p["exit_z"]


# Genes every strategy carries: its own exits and position size (the rails still cap the size).
COMMON = {
    "stop_pct": ("float", 0.5, 15.0, 3.0),          # stop-loss, % below the entry fill
    "take_profit_pct": ("float", 0.5, 40.0, 6.0),   # take-profit, % above the entry fill
    "size_frac": ("float", 0.1, 1.0, 1.0),          # fraction of the biggest size the rails allow
}

STRATEGIES = {
    "ma_cross": {"signals": ma_cross, "genes": {
        "fast": ("int", 2, 50, 10),
        "slow": ("int", 5, 200, 40),
        **COMMON}},
    "dip_buy": {"signals": dip_buy, "genes": {
        "lookback": ("int", 5, 100, 20),
        "entry_z": ("float", -4.0, -0.5, -2.0),
        "exit_z": ("float", -1.0, 2.0, 0.0),
        **COMMON}},
}


def check_params(name, params):
    """Fill missing genes with defaults, clip each into its range, round int genes. Unknown genes are an error."""
    genes = STRATEGIES[name]["genes"]
    unknown = set(params) - set(genes)
    if unknown:
        raise ValueError(f"unknown params for {name}: {sorted(unknown)}; valid: {sorted(genes)}")
    out = {}
    for g, (kind, lo, hi, default) in genes.items():
        v = min(max(float(params.get(g, default)), lo), hi)
        out[g] = int(round(v)) if kind == "int" else v
    return out


def random_params(name, rng):
    """A random strategy of this type: every gene uniform inside its range (rng = numpy Generator)."""
    return {g: int(rng.integers(lo, hi + 1)) if kind == "int" else float(rng.uniform(lo, hi))
            for g, (kind, lo, hi, _) in STRATEGIES[name]["genes"].items()}
