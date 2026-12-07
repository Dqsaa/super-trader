# super-trader

I built a paper-trading research system for US stocks. It has three parts:
- a realistic backtester;
- a genetic algorithm that breeds trading strategies;
- a portfolio-research lab for textbook strategies from the finance literature.

The goal was to find a strategy that beats simply buying and holding the market. I spent most of the effort on not
fooling myself. Every cost comes from an official source or published research. Rules were committed to git before
results existed. The hidden test data can only be opened through a command that logs every look (two so far).

**The main finding: across every experiment, simple buy & hold beat trading once costs were honest and the testing
was strict.** One strategy (a trend filter) passed its pre-registered rules on 1994-2015, then failed all four on
2016-2026.

Paper money only. Nothing here places real orders.

| Experiment | Looked promising on old data? | Held up on honest, unseen data? |
|---|---|---|
| Evolved single-stock bots (hourly, 624,532 bots scored) | Validation +0.46R per trade | **No.** Test +0.05R, held-out stocks −0.19R; $1 vs buy & hold's $132 per $1,000 |
| Momentum, reversal, earnings drift (past S&P 500 members) | Reversal: +$1,850 vs equal weight with zero costs | **No.** None cleared the luck bar; reversal's edge is gone by 0.14% cost per side |
| SPY 10-month trend filter | All 4 pre-registered criteria passed (1994-2015) | **No.** All 4 failed on 2016-2026 |

![The trend filter passed on 1994-2015, then failed on 2016-2026](docs/trend.png)

---

## Contents
1. [What it is](#what-it-is)
2. [How it works](#how-it-works)
3. [How I avoided fooling myself](#how-i-avoided-fooling-myself)
4. [Experiments and results](#experiments-and-results)
5. [What I learned](#what-i-learned)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Status and next steps](#status-and-next-steps)
9. [Disclaimer](#disclaimer)

---

## What it is

**A realistic backtester.** It replays the past bar by bar for 40 US stocks and ETFs:
- hourly bars for the last ~2.9 years and daily bars back to 1993;
- every real fee and a pessimistic slippage model;
- my own risk rules: a $1,000 account, at most 1% risk per trade, at most 3% loss per day;
- next-day cash settlement (T+1), fractional shares and a 25% tax.

**A genetic algorithm.**
- Strategies are written as "DNA", a few numbers such as a lookback window, an entry threshold and a stop-loss.
- A population of up to 1,000 bots trades the training years. Losers are killed and winners breed with crossover
  and mutation.
- Each run's champion is picked on validation years that evolution never trains on.

**Portfolio research.**
- **Universe:** every stock that was in the S&P 500 on each past day, including companies that later went bankrupt or
  were bought, when free data exists.
- **Strategies:** three textbook strategies from the finance literature (momentum, short-term reversal, post-earnings
  drift).
- **Testing:** walk-forward, year by year.
- **Robustness checks:** cost and survivorship stress tests.
- **Trend filter:** a pre-registered experiment on SPY.

**Overfitting protection.** The test period and a set of held-out stocks are locked away. The only way to see them is
a `final-test` command that writes every use into a log I can't quietly skip.

It is plain Python with numpy and pandas: about 4,000 lines of code and 1,400 lines of tests (103 tests, ~5 seconds).
It runs on Windows and is meant to run on a Raspberry Pi 5 later.

I built it with Claude Code, an AI coding assistant, as a pair programmer. I set the goals, the risk rules and the
pass/fail criteria, and decided what to test and when to spend a peek. [CLAUDE.md](CLAUDE.md) is our shared project
memory: the running log of decisions, results and limitations.

## How it works

```mermaid
flowchart LR
    A["Market data<br/>Yahoo daily + hourly bars,<br/>past S&P 500 members,<br/>SEC earnings dates, T-bill rates"] --> B["Costs and risk rails<br/>official fees, slippage model,<br/>1% risk per trade, T+1, taxes"]
    B --> C["Strategies as DNA<br/>ma_cross, dip_buy;<br/>momentum, reversal, drift;<br/>trend filter"]
    C --> D["Backtester<br/>decide at a close,<br/>fill at the next open"]
    D --> E["Evolution<br/>(genetic algorithm)"]
    D --> F["Portfolio research<br/>(walk-forward)"]
    E --> G["Reports<br/>train + validation only"]
    F --> G
    G -. "rare, logged peek" .-> H["final-test<br/>test period +<br/>held-out stocks"]
```

| Module | What it does |
|---|---|
| [`data.py`](supertrader/data.py) | Downloads Yahoo bars, adjusts for splits and dividends, checks data quality, caches to CSV. Backtests never touch the internet. |
| [`costs.py`](supertrader/costs.py) | Slippage (wider for thinly traded stocks and in the first and last hour) plus SEC, FINRA TAF and CAT fees. |
| [`rails.py`](supertrader/rails.py) | My risk rules (budget, max loss per trade and per day, position and order limits), loaded from a local config file. A strategy can trade smaller than the rails allow, never bigger. |
| [`strategies.py`](supertrader/strategies.py) | Strategies as a signal function plus a gene schema (name, type, min, max). |
| [`backtest.py`](supertrader/backtest.py) | The single-stock engine: no lookahead, stops and targets inside bars (worst case assumed), gaps, settlement, taxes, buy & hold benchmark. |
| [`ga.py`](supertrader/ga.py), [`evolve.py`](supertrader/evolve.py) | The genetic algorithm (species seats, tournaments, crossover, mutation), multiprocessing, checkpoints, early stopping. |
| [`agree.py`](supertrader/agree.py) | "Do the seeds agree?": clusters the champions of separate runs, flags outliers, builds a consensus bot. |
| [`pfdata.py`](supertrader/pfdata.py), [`portfolio.py`](supertrader/portfolio.py), [`pfresearch.py`](supertrader/pfresearch.py), [`pfrobust.py`](supertrader/pfrobust.py) | Portfolio phase: past index members, a multi-stock engine, walk-forward research and stress tests. |
| [`trend.py`](supertrader/trend.py) | The SPY trend filter and its final test. |
| [`tradelog.py`](supertrader/tradelog.py) | SQLite log: runs, trades, generations, every trial and every peek. |

## How I avoided fooling myself

Backtests lie easily. These are the safeguards, roughly in the order I added them.

**1. No lookahead, and a test that proves the check works.**
- A decision made at a bar's close fills at the next bar's open, never at prices the strategy already saw.
- A test scrambles every bar after some point and checks that nothing decided before that point changes.
- A deliberately cheating strategy that peeks one bar ahead must be caught by that same check, and it is
  ([tests/test_lookahead.py](tests/test_lookahead.py)). A check that can't fail proves nothing.

**2. Real fees from official sources.**
- $0 commission (Alpaca's fee schedule).
- SEC fee of $20.60 per million dollars sold.
- FINRA TAF of $0.000195 per share sold.
- CAT fee of $0.000003 per share.
- Each rate in [config/sim.json](config/sim.json) is stored with its source and the date I checked it.

**3. Pessimistic slippage, and honest costs fixed before running.**
- The default slippage model is harsh on purpose.
- For the robustness checks I took cost levels by era from published research (Bessembinder 2003; Angel, Harris &
  Spatt; Hagströmer 2021) and committed them ([`b398107`](../../commit/b398107)) before running the checks, so I
  couldn't pick the level that flattered a strategy.

**4. The boring details that change results.**
- Prices are adjusted for splits and dividends.
- A price gap past a stop fills at the open, not at the stop.
- If one bar touches both the stop and the target, the stop is assumed.
- Cash takes a trading day to settle before it can buy again (T+1).
- Profits are taxed at 25%.
- Buy & hold pays exactly the same costs and taxes.

**5. Data I never train on.**
- **Time split:** every experiment splits time into train, validation and test.
- **Held-out stocks:** 8 of the 40 single-stock tickers, and about 20% of the portfolio universe, never appear in
  research at all.
- **Tests prove it:** evolution and research only ever receive a copy of the data with the test period and
  held-out stocks cut off, and tests check this.

**6. Early stopping, many seeds, and clustering.**
- A run stops when its validation score hasn't improved for 50 generations.
- I ran batches of 10 seeds and compared their champions. If evolution keeps landing on the same idea from different
  random starts, that's evidence; if every seed finds something different, it's probably noise.
- Champions are clustered on the genes that actually matter, and outliers are flagged for an audit instead of
  trusted.

**7. A luck bar based on how many things I tried.**
- Try enough strategies and one will look good by chance.
- The best of N random strategies reaches a Sharpe ratio of about √(2 ln N) / √(years) from luck alone.
- Every strategy and setting I ever ran on research data is counted in SQLite (17 so far), and reports compare
  results to that bar.
- Robustness re-runs are logged separately and shown, so they can't silently move the count either way.

**8. A peek log.**
- The test period and the held-out stocks are only visible through `final-test`, `pf-final-test` and
  `trend-final-test`, plus a `backtest --peek` flag.
- Every use is written to a log. Each peek that changes what I do next quietly turns test data into training data,
  so peeks have to be rare. **I have peeked twice in the whole project.**

**9. Pre-registration with commit hashes.**
For the trend filter I wrote the rule, the trials, the pass/fail criteria and the assumptions into
[docs/trend-filter-preregistration.md](docs/trend-filter-preregistration.md). I committed it before writing any code.
The git history shows the order:

| Step | Research period (1994-2015) | Final test (2016-2026) |
|---|---|---|
| Rules and criteria committed | [`161f5a6`](../../commit/161f5a6) | [`e7cf978`](../../commit/e7cf978) |
| Code and tests committed, before any run | [`60c04c4`](../../commit/60c04c4) | [`e4bdbc2`](../../commit/e4bdbc2) |
| Results | [`c091840`](../../commit/c091840) (PASS) | [`3046d69`](../../commit/3046d69) (FAIL) |

## Experiments and results

All money figures are per $1,000 account after every cost. "After tax" means a flat 25% on gains.

### 1. Single-stock bots evolved by a genetic algorithm

Two strategy families:
- `ma_cross`: buy when a fast moving average crosses above a slow one;
- `dip_buy`: buy when the price falls a set number of standard deviations below its recent average.

Each has a stop-loss and a take-profit. Fitness is the after-tax profit per trade in units of the money the trade
risked ("R"). A trade that hits its stop loses about 1R.

**Evolution memorizes.** The training score keeps climbing while the same bot's score on unseen validation data
falls:

![Training score rises while validation falls](docs/evolution.png)

**Batch results** (10 seeds × 1,000 bots each, fitness v3; training and validation only):

| Batch | Champions | Validation profit vs buy & hold (after tax, per $1,000) | Do the seeds agree? |
|---|---|---|---|
| Hourly bars (624,532 bots scored) | 10/10 dip buyers | +$13 to +$25, vs +$132 | Split (2 groups, none with 60%) |
| Daily bars (train 1993-2010) | 10/10 dip buyers, 5-day lookback | +$54 to +$69, vs +$1,137 | Split |

The daily champions were in the market 98% of the time but only 8% invested on average. They were mostly a small
buy & hold with a stop, not a real edge.

**The one final test of an evolved bot (peek #1).** This is the consensus bot of the hourly batch's biggest cluster
(the median genes of 4 seeds):

| Period | Fitness (R per trade) | Bot, after tax | Buy & hold, after tax |
|---|---|---|---|
| Train | +0.110R | +$7.63 | +$120.52 |
| Validation | +0.459R | +$22.80 | +$132.24 |
| **Test** (~10 months, unseen) | **+0.050R** | **+$1.11** | +$131.92 |
| **Held-out stocks** (never seen) | **−0.185R** | **−$58.96** | −$134.87 |

Validation helped pick this bot, so its +0.46R was inflated. On honest data it was a coin flip: slightly positive on
the test period, negative on the held-out stocks.

### 2. Portfolio strategies (past S&P 500 members, 2002-2015, walk-forward)

Each year is a fresh $1,000 account; the totals add the 14 years up (6 years for drift).

| Strategy | After tax, total | Sharpe | Beat equal weight | 2008 |
|---|---|---|---|---|
| Momentum (12-1 month, top 10, monthly) | +$385 | 0.25 | 5 of 14 years | −46.6% |
| Short-term reversal (1 week, 10 biggest losers, weekly) | −$2,734 | −0.63 | 1 of 14 years | −20.4% |
| Post-earnings drift (2010-2015) | +$224 (equal weight +$528) | 0.37 | 1 of 6 years | not traded |
| Equal-weight buy & hold (benchmark) | +$810 | 0.47 | | −35.0% |
| SPY buy & hold (benchmark) | +$526 | | | |

Luck bar: Sharpe 0.61 for 14 combinations over 14 years. **None cleared it.**

### 3. Cost and survivorship stress tests

These ask whether the strategies were only losing because my cost model was harsh.

![Reversal's edge disappears as costs rise](docs/costs.png)

**Cost check** (dollars ahead of equal weight, after tax):

| Strategy | Break-even cost per side | At honest costs by era | At 2× honest costs |
|---|---|---|---|
| Momentum | 0.005% (only ties at zero cost) | −$47 | −$100 |
| Reversal | 0.142% | +$937 | +$285 |
| Drift | none (trails even at zero cost) | −$200 | −$208 |

**Survivorship check.** Reversal buys last week's biggest losers, and the stocks missing from free data are mostly
companies that went bankrupt: exactly the losers it would have bought. Charging the 17 known bankruptcies a realistic
−30% delisting loss (Shumway 1997), the result with honest costs drops to +$553 over 14 years.

All of that came from 2008-2009 (+$689); the other 12 years add up to −$136. At 2× honest costs it is −$127. That's
probably the fairer cost level, because loser stocks trade at wider spreads. **Verdict: no dependable edge.**

### 4. SPY trend filter (pre-registered)

The rule: hold SPY when it closes a month above its 10-month average, otherwise hold cash. It aims at smaller
crashes, not higher returns.

| | Research 1994-2015: filter | Research 1994-2015: buy & hold | **Final test 2016-2026: filter** | **Final test 2016-2026: buy & hold** |
|---|---|---|---|---|
| Final value, after tax | $4,266 | $4,743 | **$1,717** | **$2,989** |
| Max drawdown | 18.5% | 53.8% | **23.7%** | 31.6% |
| Annualized return ÷ max drawdown | 0.368 | 0.136 | **0.230** | 0.360 |
| Sharpe | 0.76 | 0.53 | **0.66** | 0.84 |
| Bear market (2008-09 / 2022) | +19.7% | −19.6% | **−20.1%** | −17.4% |
| Pre-registered criteria | **4/4 PASS** | | **0/4 FAIL** | |

- **2016-2026:** all 10 of the filter's exits were false alarms that bought back in at a higher price.
- **March 2020:** better than expected. It sold on 2020-03-02 and lost 10.8% vs buy & hold's 31.6% through the low.
- **The no-tax and T-bill versions:** both fail too.
- **Why the pass didn't count for much:** the rule became famous (Faber, 2007) because it dodged 2000-02 and 2008,
  which is exactly my research period. The test period came after it was published.

### Bugs and loopholes the system caught

| Problem | How it showed up | Fix |
|---|---|---|
| **The tiny-bets cheat** | The first fitness rewarded money made. Evolution learned to bet about $16 per trade, so its champion "lost less" than the defaults without any edge. | Fitness became profit per unit of risk (R), with position size fixed at the maximum the rails allow. |
| **The $10.04 sizing bug** | With fractional shares on, 318 trades lost more than the $10 max loss. Trades were sized to lose exactly $10 at the stop, and fees plus wider end-of-day slippage pushed them to about $10.04. Rounding down to whole shares had been hiding it. | Sizing assumes the stop fills in the most expensive hour and sets fees aside first. A test checks a stop-out never loses more than $10 without a gap. |
| **The lottery-ticket R exploit** | A bot with a very tight stop scored +1.1R on validation. Its training score rested on about 10 of 762 trades: one +40% move on a 1.3% stop counts as +28R. | Each trade is capped at +5R, with a penalty for too few trades. That bot's training shape went from +1.90R to −0.40R. |
| **A validation exam that was mostly penalty** | The few-trades penalty used the training window's trade count on a 6-month exam, so it picked frequent traders. | The minimum trade count scales with each window's length. |
| **Garbage-price tickers** | One ticker showed an $80 million share price, another had almost no volume, and a third traded a different company's prices under a reused ticker. | A sanity rule drops price spans with under $1M a day of trading or a price above $1M. |
| **The $0 benchmark** | Equal-weight buy & hold showed $0. It runs on 100× the money, and I had scaled its $5 minimum order to $500 too, so its $225 slices never bought anything. | The minimum order isn't scaled; a test runs it with 400 stocks. |

## What I learned

- **Trading costs kill most strategies.**
  - Reversal earned about +$1,850 more than equal weight with zero costs, and lost to it at 0.25% per side.
  - A strategy that trades every week pays spread and slippage about a thousand times a year, so the edge has to be
    bigger than all of that combined.
- **Luck looks like skill.**
  - I scored 624,532 bots in a single batch. Some will look great on old data by chance, the way a few of a thousand
    coins land heads ten times in a row.
  - Counting trials and comparing to a luck bar keeps that honest.
- **Optimizers find loopholes, not edges.**
  - Every time I gave evolution a scoring rule, it found the cheapest way to score: betting tiny, or buying lottery
    tickets with tight stops.
  - Most of my progress was closing those loopholes. Very little was finding something real.
- **Survivorship bias flatters everything.** Free data mostly lacks the companies that died. Strategies that buy
  beaten-down stocks look best exactly because their worst purchases are missing.
- **Passing on old data isn't the same as working.**
  - The trend filter passed every rule I set on 1994-2015, but that period is part of why the rule is famous.
  - On the next ten years it lost to buy & hold on every measure I had committed to in advance.
  - A strategy can fit the history it was discovered on and still fail on what comes next. That's why the test data
    stays locked and peeks are counted.
- **Writing the rules down first changes how you work.** Pre-registering criteria and costs took away my ability to
  move the goalposts after seeing a number, which is the easiest way to fool yourself.

## Limitations

**Data:**
- **Survivorship gaps.** Yahoo has no prices for about half of past S&P 500 members, mostly bankrupt, bought or
  renamed companies. Coverage is 36% of 1996's members, 48% in 2002, 58% in 2008 and 71% in 2015, so every portfolio
  result is too good.
- **Survivor basket.** The single-stock basket is stocks that trade today; its "laggards" were picked with hindsight.
- **Yahoo data quality.**
  - The data is free and unofficial.
  - Hourly history only goes back about 2.9 years, so the hourly test period is about 10 months.
  - There are known holes, such as two days in early 2026 that are missing most hourly bars.
  - Some reused tickers can still pull in another company's prices.
- **Earnings dates** come from SEC 8-K filings, only for companies in the SEC's current ticker list.

**Costs and fills:**
- **The slippage model** is a heuristic, not calibrated on real fills.
- **Honest costs** are era averages from research, not measured on these exact stocks. The 1994-2001 SPY costs are
  estimated from the minimum price step of the time.
- **Fees** use today's rates for all of history.
- **Bars, not ticks.** Inside a bar the price path is unknown: stops fill at the stop price (or worse on gaps), and
  take-profits always fill when touched.

**Taxes and account:**
- **The flat 25% tax** ignores the difference between short-term and long-term gains. Real taxes would favor buy &
  hold more, since its gains are long-term.
- **No refunds, no dividend tax.** Losses get no tax refund. Dividends are reinvested inside adjusted prices and never
  taxed.
- **Paper-only assumptions.** Long only, no margin, a cash account. Fractional shares follow Alpaca's rules, but I
  haven't verified that every ticker is fractionable.

**Method:**
- **Thresholds are judgment calls**, such as the clustering tolerance, what counts as an outlier, and the luck-bar
  formula.
- **Small samples.** One ~10-month hourly test period, one 10-year trend test.

The full list, with numbers, is in [CLAUDE.md](CLAUDE.md) under "Known limitations".

## How to run it

**Setup (Windows, Git Bash):**
```bash
python -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt
```

**Setup (Raspberry Pi / Linux):**
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

**Your risk rules.**
- The backtester reads `trader/config.json`. It's gitignored because it can hold personal details.
- I create it with my `trader-setup` skill for Claude Code (a guided wizard), or you can write it by hand. The four
  required fields are below; other settings fall back to defaults in [rails.py](supertrader/rails.py):

```json
{"budget": 1000, "max_loss_per_trade_usd": 10, "max_daily_loss_usd": 30, "max_trades_per_day": 3, "paper": true}
```

- `pf-download` also needs a `sec_user_agent` field. Per the SEC's rules it holds your name and email; it is sent
  only to the SEC.

**Commands.** The data cache isn't in the repo, so download first.

```bash
python -m pytest                                # all 103 tests (~5 s)
python -m supertrader download                  # hourly + daily bars for the 40-ticker basket
python -m supertrader backtest --strategy ma_cross   # one strategy with default genes, training period only
python -m supertrader evolve --generations 20   # a short evolution run (~30 s): training + validation report
python -m supertrader evolve --seeds 10 --population 1000 --hours 4 --workers 8   # an overnight batch + "do the seeds agree?"
python -m supertrader show-champion             # the newest run's champion (training + validation)
python -m supertrader compare <run id>          # clusters, outliers and consensus bots of a seeds batch
python -m supertrader pf-download               # past S&P 500 members (~1,200 files, ~25 min) + SEC earnings dates
python -m supertrader pf-research               # walk-forward report on 2002-2015 (research years only)
python -m supertrader pf-robustness             # cost sensitivity + survivorship stress test
python -m supertrader trend-download            # T-bill rates from FRED
python -m supertrader trend                     # the pre-registered trend filter on 1994-2015
```

**Peek commands.** These open the test period and are each logged as a peek. Use them rarely:

```bash
python -m supertrader final-test <run id> [--consensus A]   # an evolved bot
python -m supertrader pf-final-test momentum                # a portfolio strategy
python -m supertrader trend-final-test                      # the trend filter
```

**Charts.** To rebuild the README charts from saved results (none of it touches hidden data):

```bash
pip install -r requirements-docs.txt && python docs/make_charts.py
```

**Raspberry Pi notes:**
- Use 64-bit Raspberry Pi OS and the venv: the Pi blocks system-wide `pip`.
- Copy `trader/config.json` over with `scp`, then run `download`.
- Multiprocessing uses the "spawn" method, so it works the same on Windows and Linux.
- Use `--workers 2` or `3` on the Pi's 4 cores. I haven't benchmarked the Pi yet; on my PC (Ryzen 7 5800X) one
  process runs about 500 hourly backtests a second.
- Heavy evolution belongs on a desktop; the Pi is meant for the future live paper-trading part.

## Status and next steps

**Done:**
- the backtester (Part 1);
- the genetic algorithm with overfitting protection (Part 2);
- the portfolio research phase with its stress tests;
- the trend filter with its final test.

**Results:**
- No strategy has passed a final test.
- Two peeks used in total.
- 17 strategy trials counted against the luck bar.

**Next:**
- **Part 3, neuroevolution (NEAT):** let evolution design the strategy's structure, not just tune numbers. This
  needs the same locks: a new pre-registration and a peek budget.
- **Accept the benchmark:** equal-weight or SPY buy & hold is the bar any future idea has to beat after costs.
- **Later:** a profit-and-loss dashboard, and a paper-only bot running 24/7 on a Raspberry Pi 5, only if something
  ever earns it.

## Disclaimer

This is an educational project. It uses paper money only, never places real orders and has no brokerage keys. Nothing
in this repository is financial advice. Most strategies that look good on past data, including every one I tested,
don't hold up.
