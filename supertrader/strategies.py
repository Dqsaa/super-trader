"""Strategies as DNA.

A strategy = a signal function + a schema of "genes": name -> (type, min, max, default).
Types: "int", "float", or "bool" (an on/off switch, min 0 and max 1).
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
    """Mean reversion: buy when price is unusually far below its average (z-score), sell once it recovers.
    Math limit: over n bars the last bar's z-score is always between -sqrt(n-1) and +sqrt(n-1) (Samuelson's
    inequality), so with lookback 5 an exit_z of 2 or more can never fire: the bot only sells at its stop/target."""
    c, n = bars["close"], p["lookback"]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (c - sma(c, n)) / rolling_std(c, n)
    return z < p["entry_z"], z > p["exit_z"]


# Genes every strategy carries: its own exits and position size (the rails still cap the size).
COMMON = {
    "stop_pct": ("float", 0.5, 15.0, 3.0),          # stop-loss, % below the entry fill
    "take_profit_pct": ("float", 0.5, 100.0, 6.0),  # take-profit, % above the entry fill
    "take_profit_on": ("bool", 0, 1, True),         # False: no take-profit (sells only at the stop or the signal)
    "size_frac": ("float", 0.1, 1.0, 1.0),          # fraction of the biggest size the rails allow
}

STRATEGIES = {
    "ma_cross": {"signals": ma_cross, "genes": {
        "fast": ("int", 2, 150, 10),
        "slow": ("int", 5, 500, 40),
        **COMMON}},
    "dip_buy": {"signals": dip_buy, "genes": {
        "lookback": ("int", 5, 400, 20),
        "entry_z": ("float", -4.0, -0.5, -2.0),
        "exit_z": ("float", -1.0, 4.0, 0.0),
        **COMMON}},
}


def check_params(name, params):
    """Fill missing genes with defaults, clip each into its range, round int genes, make switches True/False.
    Unknown genes are an error."""
    genes = STRATEGIES[name]["genes"]
    unknown = set(params) - set(genes)
    if unknown:
        raise ValueError(f"unknown params for {name}: {sorted(unknown)}; valid: {sorted(genes)}")
    out = {}
    for g, (kind, lo, hi, default) in genes.items():
        if kind == "bool":
            out[g] = bool(params.get(g, default))
            continue
        v = min(max(float(params.get(g, default)), lo), hi)
        out[g] = int(round(v)) if kind == "int" else v
    return out


def random_params(name, rng):
    """A random strategy of this type: every gene uniform inside its range (rng = numpy Generator)."""
    draw = {"int": lambda lo, hi: int(rng.integers(lo, hi + 1)), "float": lambda lo, hi: float(rng.uniform(lo, hi)),
            "bool": lambda lo, hi: bool(rng.integers(0, 2))}
    return {g: draw[kind](lo, hi) for g, (kind, lo, hi, _) in STRATEGIES[name]["genes"].items()}


def describe(name, p, interval="1h"):
    """A strategy's genes in plain English (for the evolution report)."""
    span = (lambda n: f"{n} hourly bars (~{n / 7:.1f} trading days)") if interval == "1h" else (lambda n: f"{n} days")
    side = lambda z: f"{abs(z):.1f} standard deviations {'above' if z >= 0 else 'below'}"
    if name == "ma_cross":
        fast, slow = sorted((p["fast"], p["slow"]))
        what = (f"Trend follower: buys when the average price of the last {span(fast)} rises above the average of "
                f"the last {span(slow)} (an uptrend starting), and sells when it falls back below.")
    elif name == "dip_buy":
        what = (f"Dip buyer: buys when the price drops {side(p['entry_z'])} its average of the last "
                f"{span(p['lookback'])} (an unusually big dip), and sells once it is back to {side(p['exit_z'])} that average.")
    else:
        what = f"{name}."
    tp = (f"a take-profit {p['take_profit_pct']:.1f}% above it (reward:risk {p['take_profit_pct'] / p['stop_pct']:.1f})"
          if p.get("take_profit_on", True) else "no take-profit (it sells only at the stop or on its sell signal)")
    return (f"{what}\nEvery trade has a stop-loss {p['stop_pct']:.1f}% below the buy price and {tp}, and uses "
            f"{p['size_frac']:.0%} of the biggest position the risk rails allow.")
