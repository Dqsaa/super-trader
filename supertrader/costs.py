"""Trading costs. Alpaca charges $0 commission, so the real costs are:

1. Slippage: you buy a bit above the price you saw and sell a bit below it (the bid/ask
   spread plus the price moving while your order fills). This is the big one.
2. Regulatory fees: tiny, mostly on sells (SEC fee, FINRA TAF) plus the CAT fee on both sides.

All rates live in config/sim.json (with the date they were checked), never in code.
"""
import math

import numpy as np


def round_up_cent(x):
    """Brokers round each fee UP to the next cent: $0.0003 becomes $0.01."""
    return math.ceil(x * 100 - 1e-9) / 100 if x > 0 else 0.0


def buy_fees(qty, fees):
    """Buys pay only the CAT fee (plus commission, which is $0 at Alpaca)."""
    return round_up_cent(qty * fees["cat_per_share"]) + fees["commission_per_trade"]


def sell_fees(qty, value, fees):
    """Sells pay the SEC fee (on dollar value), FINRA TAF (per share, capped) and the CAT fee.
    shortcut: rounds each fee per trade; Alpaca rounds the day's total per fee type, so we overpay by
    at most a few cents a trade (pessimistic on purpose)."""
    sec = round_up_cent(value * fees["sec_fee_rate"])
    taf = round_up_cent(min(qty * fees["taf_per_share"], fees["taf_max_per_trade"]))
    cat = round_up_cent(qty * fees["cat_per_share"])
    return sec + taf + cat + fees["commission_per_trade"]


def slippage_pct(adv, edge, slip):
    """Slippage per side for every bar, as a fraction of price (0.001 = 0.1%).

    adv:  the stock's average daily dollar volume over the PREVIOUS 20 days (NaN if unknown)
    edge: True for bars in the first or last hour of the day, when spreads are wider
    Thinly traded stocks get more: base x sqrt(liquid volume / this stock's volume). The result
    never goes below the base, and unknown volume is treated as the worst case."""
    with np.errstate(divide="ignore", invalid="ignore"):
        liq = np.sqrt(slip["liquid_dollar_volume"] / adv)
    liq = np.where(np.isfinite(liq), liq, slip["max_liquidity_mult"])
    liq = np.clip(liq, 1.0, slip["max_liquidity_mult"])
    return slip["base_pct"] / 100 * liq * np.where(edge, slip["edge_hour_mult"], 1.0)
