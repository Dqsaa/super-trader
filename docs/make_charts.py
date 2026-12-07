"""Make the README charts from results that already exist. Never touches the test period or held-out stocks.

    pip install -r requirements-docs.txt
    python docs/make_charts.py

1. evolution.png  : a saved evolution run's generations.csv (training vs validation per generation)
2. trend.png      : the trend filter on the RESEARCH period only (1994-2015, recomputed from cached SPY data with trial
                    logging switched off; the final test is not re-run)
3. costs.png      : the cost-sensitivity table from the saved robustness report (numbers copied below)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supertrader import cli, trend  # noqa: E402
from supertrader.rails import load_rails  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # reference palette slots 1-3, validated (light)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
EVO_RUN = "20261205-193055-1h-seed42"                          # seed 42 of the batch whose consensus bot was final-tested


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=22 + 12 * subtitle.count("\n"), fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9.5, color=INK)


def evolution():
    g = pd.read_csv(os.path.join("data", "runs", EVO_RUN, "generations.csv"))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.plot(g["gen"], g["best_fitness"], color=BLUE, lw=2, label="Best bot's TRAINING score")
    ax.plot(g["gen"], g["best_val"], color=ORANGE, lw=2, label="Same bot's VALIDATION score (data it never saw)")
    ax.axhline(0, color="#999999", lw=1)
    end_label(ax, g["gen"].iloc[-1], g["best_fitness"].iloc[-1], f"training {g['best_fitness'].iloc[-1]:+.2f}R")
    end_label(ax, g["gen"].iloc[-1], g["best_val"].iloc[-1], f"validation {g['best_val'].iloc[-1]:+.2f}R")
    ax.set_xlabel("generation", color=INK2)
    ax.set_ylabel("fitness (R per trade, after costs and tax)", color=INK2)
    ax.set_xlim(1, g["gen"].iloc[-1] * 1.18)
    style(ax, "Evolution memorizes: the training score climbs while validation falls",
          f"Hourly bars, 1,000 bots per generation, fitness v3 (run {EVO_RUN})")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.3, 0.6), labelcolor=INK)   # the empty middle
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "evolution.png"))


def trend_chart():
    sim = cli.load_sim()
    S = trend.load_spy(sim["trend"])                            # research years only (rows after 2015 dropped)
    out, a, b = trend.run(S, sim, load_rails(sim["rails_pct_of_budget"]), None, record=lambda *x, **k: None)
    dates = pd.to_datetime(S["dates"][a - 1:b])
    f, h = out[(10, "honest", "0%", False)]["curve"][:-1], out[("bh", "honest", "0%", False)]["curve"][:-1]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for (y0, y1), name in (((2000, 2002), "2000-02 crash"), ((2008, 2009), "2008-09 crash")):
        ax.axvspan(pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1}-12-31"), color="#f2f2f2", lw=0)
        ax.text(pd.Timestamp(f"{y0}-02-01"), 7600, name, fontsize=8.5, color=INK2)
    ax.plot(dates, h, color=ORANGE, lw=2, label="SPY buy & hold")
    ax.plot(dates, f, color=BLUE, lw=2, label="10-month trend filter")
    ff, hf = out[(10, "honest", "0%", False)]["final"], out[("bh", "honest", "0%", False)]["final"]   # after the final sale
    end_label(ax, dates[-1], f[-1], f"filter ${ff:,.0f}", dy=6)
    end_label(ax, dates[-1], h[-1], f"buy & hold ${hf:,.0f}", dy=-6)
    ax.set_yscale("log")
    ax.set_yticks([1000, 2000, 4000, 8000])
    ax.set_yticklabels(["$1,000", "$2,000", "$4,000", "$8,000"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(700, 9000)
    ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=1250))
    ax.set_ylabel("account value, before tax (log scale)", color=INK2)
    style(ax, "Trend filter, 1994-2015: much smaller crashes (then FAILED on 2016-2026)",
          "Research period only: max drawdown 18.5% vs 53.8%, honest costs, cash at 0%.\n"
          "The final-test curve isn't drawn: the hidden period is never re-run.")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.93), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "trend.png"))


# From data/runs/portfolio-robustness-20261206-212235.txt ("vs EW $": after-tax total minus equal weight's, same cost).
COSTS = [0, 0.02, 0.05, 0.10, 0.25]
EDGE = {"Reversal (2002-15)": [1850, 1363, 1018, 461, -1184],
        "Momentum (2002-15)": [37, -14, -42, -87, -224],
        "Earnings drift (2010-15)": [-185, -197, -205, -218, -259]}


def costs():
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.axhline(0, color="#999999", lw=1)
    for (name, ys), col, dy in zip(EDGE.items(), (ORANGE, BLUE, AQUA), (0, 7, -7)):
        ax.plot(COSTS, ys, color=col, lw=2, marker="o", ms=7, mec="white", mew=2, label=name)
        end_label(ax, COSTS[-1], ys[-1], name.split(" (")[0], dy=dy)
    ax.text(0.003, 60, "equal-weight buy & hold", fontsize=8.5, color=INK2)
    ax.set_xticks(COSTS)
    ax.set_xticklabels([f"{c:.2f}%" for c in COSTS])
    ax.set_xlim(-0.01, 0.30)
    ax.set_xlabel("trading cost per side (slippage), plus fees", color=INK2)
    ax.set_ylabel("$ ahead of equal weight, after tax", color=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{'-' if v < 0 else '+'}${abs(v):,.0f}"))
    style(ax, "Costs decide it: reversal's edge is gone by ~0.14% per side",
          "Portfolio strategies vs equal-weight buy & hold of the same stocks (research years, yearly $1,000 accounts added up)")
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "costs.png"))


if __name__ == "__main__":
    evolution()
    trend_chart()
    costs()
    print("Saved evolution.png, trend.png, costs.png in", OUT)
