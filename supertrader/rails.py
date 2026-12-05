"""Risk rails: the rules every bot must obey, read from trader/config.json (written by /trader-setup).

Ported from the day-trader-skill pack so the backtest follows the same rules as the live tools:
  - size_entry  <- trader-budget/size.py: shares = the smallest of four limits (whole, or fractional if enabled)
  - entry_block <- trader-risk/check.py: reward:risk, trades per day, PDT, order size, daily loss
A strategy can choose to trade SMALLER than these limits (its size_frac gene), never bigger.
The engine is long-only with no margin, and every strategy has a stop, so the pack's
short / margin / options / require_stop checks always pass.
"""
import json
import math
import os

# Same defaults as the pack (trader-budget/size.py), for keys the config leaves out.
DEFAULTS = {
    "budget": None,
    "cash_buffer_pct": 10,
    "max_position_pct": 75,
    "max_order_usd": 4000,
    "min_order_usd": 5,
    "max_loss_per_trade_usd": 50,
    "max_daily_loss_usd": 150,
    "max_trades_per_day": 3,
    "min_reward_risk": 1.0,
    "no_entries_before": "09:45",
    "no_entries_after": "15:30",
    "flat_by": "15:55",
    "blocked": [],
    "pdt_guard": False,
}
REQUIRED = ("budget", "max_loss_per_trade_usd", "max_daily_loss_usd", "max_trades_per_day")
# config/sim.json can set these two rails as % of the budget, so results scale when the account grows.
PCT_RAILS = {"max_loss_per_trade_pct": "max_loss_per_trade_usd", "max_daily_loss_pct": "max_daily_loss_usd"}


def _minutes(hhmm):
    """'09:45' -> 585 minutes after midnight; None or '' -> None (that limit is off)."""
    if not hhmm:
        return None
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


def make_rails(cfg, pct=None):
    """Config dict -> rails dict (defaults filled in, times turned into minutes).
    pct: optional {"max_loss_per_trade_pct": 1.0, ...} from config/sim.json; replaces those dollar rails
    with that % of the budget (at a $1,000 budget, 1% = $10)."""
    for key in REQUIRED:      # checked on the user's file itself: never fall back to a default for these
        if not isinstance(cfg.get(key), (int, float)) or cfg[key] <= 0:
            raise ValueError(f"trader/config.json needs a positive {key!r} (run /trader-setup)")
    r = dict(DEFAULTS)
    r.update(cfg)
    for key, usd_key in PCT_RAILS.items():
        if pct and pct.get(key) is not None:
            r[usd_key] = r["budget"] * pct[key] / 100
    r["_win_lo"] = _minutes(r["no_entries_before"])
    r["_win_hi"] = _minutes(r["no_entries_after"])
    r["_flat_min"] = _minutes(r["flat_by"]) or 24 * 60
    r["blocked"] = {str(s).upper() for s in r["blocked"] or []}
    return r


def load_rails(pct=None, path=os.path.join("trader", "config.json")):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run /trader-setup in Claude Code to create it "
                         "(or copy ~/.claude/skills/trader-budget/config.example.json there and edit it).")
    with open(path, encoding="utf-8") as fh:
        return make_rails(json.load(fh), pct)


def round_qty(x, fractional):
    """Shares, always rounded DOWN so no limit is ever exceeded: whole shares, or fractional shares
    to the 9 decimal places Alpaca accepts."""
    return math.floor(x * 1e9) / 1e9 if fractional else math.floor(x)


def size_entry(fill, risk_per_share, cash, r, size_frac, fractional=False, fee_reserve=0.0):
    """Shares for one entry: the smallest of the pack's four limits, times the strategy's size gene.

    fill:           the price we pay per share (slippage included)
    risk_per_share: what one share loses if the stop fills (worst-case exit slippage included)
    cash:           settled cash right now (unsettled sale proceeds can't be used)
    fractional:     allow fractions of a share (Alpaca: DAY orders only, no brackets; see config/sim.json)
    fee_reserve:    the most this trade's buy + sell fees can cost; kept out of the max loss so that
                    a stop-out (without a gap) never loses more than max_loss_per_trade_usd in total.
                    Stricter than the pack, which counts only (entry - stop) x shares."""
    limits = (
        (r["max_loss_per_trade_usd"] - fee_reserve) / risk_per_share,    # max loss per trade
        r["budget"] * r["max_position_pct"] / 100 / fill,                # position cap
        (r["max_order_usd"] or math.inf) / fill,                         # max order
        (cash - r["budget"] * r["cash_buffer_pct"] / 100) / fill,        # cash above the buffer
    )
    return max(0, round_qty(min(limits) * size_frac, fractional))


def entry_block(r, rr, qty, order_usd, trades_today, risk_today, new_risk, day_trades):
    """Why this entry is not allowed (a short reason), or None if it is.

    risk_today: max losses at the stop of today's entries, win or lose (the pack's daily-loss rule)
    day_trades: same-day round trips in the last 5 trading days, plus today's entries (the pack's PDT count)"""
    if rr < r["min_reward_risk"] - 1e-9:
        return "reward_risk"
    if trades_today >= r["max_trades_per_day"]:
        return "trades_per_day"
    if r["pdt_guard"] and day_trades >= 3:
        return "pdt"
    if qty <= 0 or order_usd < r["min_order_usd"]:
        return "size"
    if risk_today + new_risk > r["max_daily_loss_usd"] + 1e-9:
        return "daily_loss"
    return None
