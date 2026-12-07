# super-trader

Paper-trading system that uses evolution to breed a "super trader".
Read this file first on any new machine: it is the project's memory.

## Big picture
- **Part 1** (done): fast, realistic paper trader + backtester for US stocks.
- **Part 2** (done): genetic algorithm over a population of strategies (kill losers, breed winners).
- **Portfolio research** (2026-12-06, first pass done): textbook portfolio strategies (momentum, short-term reversal,
  post-earnings drift) on past S&P 500 members, walk-forward, no evolution. See "Portfolio research" below.
- **Trend filter** (2026-12-06/07, done): SPY above its 10-month average = hold SPY, else cash; aimed at smaller crashes.
  Pre-registered in `docs/trend-filter-preregistration.md` before any code or result. Passed research (1994-2015),
  FAILED the logged final test (2016-10 to 2026-12, 0 of 4 criteria). See "Trend filter" below.
- **Insider buying** (2026-12-07, done): officer/director open-market purchases (SEC Form 4 bulk data) on past S&P 500
  members, pre-registered in `docs/insider-preregistration.md`. FAILED all 5 research criteria. See "Insider buying" below.
- **Part 3** (later): neuroevolution (NEAT) so bots can find new patterns.
- **Later**: P&L dashboard; the champion paper-trades live 24/7 on a Raspberry Pi 5 (64-bit Linux, ARM, over SSH).
  Heavy evolution runs on the PC (Ryzen 7 5800X, 16 threads, 32 GB RAM, Windows 11).

## Rules (never break these)
- Paper money only. Never place real orders. No Alpaca keys yet.
- Never put API keys or secrets in code, commits or chat. `trader/config.json` is gitignored (it has an email).
- Backtests never touch the internet: they read the local cache only.
- No lookahead: a decision on bar t's close executes at bar t+1's open.
- Risk rails from `trader/config.json` apply to every bot and can never be loosened by a strategy.
- Evolution never sees test-period or held-out data (`evolve.training_data` cuts them off; tests prove it).
  Runs only show training + validation. Test and holdout are shown ONLY by `final-test`, and every call is
  logged as a "peek" (SQLite table `evo_final_tests`). Never choose between runs by their test score, and keep
  peeks rare: each peek that changes what you do next quietly turns the test period into training data.
- Costs are deliberately pessimistic. Anything not modeled goes in "Known limitations" below, never hidden.
- Plain Python + numpy/pandas, venv + requirements.txt (the Pi blocks system-wide pip).
- Must run on Windows (PC) and Linux ARM64 (Pi). Multiprocessing must work with "spawn" (Windows).
- Git: commit + push after each working change with tests passing. Never commit secrets. No Claude co-author lines.
- Update "Status / next steps" and "Known limitations" at the end of every work session.

## Skills used
- `day-trader-skill` pack (github.com/Jakeschincariol/day-trader-skill, MIT) in `~/.claude/skills/trader-*`.
  We ported its logic (Yahoo chart data source + retry rules, trader-budget sizing, trader-risk entry checks)
  into `supertrader/`; we never call its scripts inside the backtest loop (too slow).
- `trader-setup` (user's own skill; didn't sync from claude.ai, so the user copied SKILL.md into
  `~/.claude/skills/trader-setup/` by hand). It writes `trader/config.json`.

## Layout
| file | what |
|---|---|
| `supertrader/data.py` | Yahoo download, split/dividend adjustment, data-quality checks, CSV cache in `data/cache/{1h,1d}/` |
| `supertrader/costs.py` | slippage model (liquidity + first/last hour, never below base) and SEC/TAF/CAT fees |
| `supertrader/rails.py` | loads `trader/config.json` (+ the % rails from sim.json); sizing (pack's 4 limits) and entry checks (pack's rules) |
| `supertrader/strategies.py` | strategies as DNA: signal function + gene schema (type int/float/bool, min, max, default); `ma_cross`, `dip_buy`; `take_profit_on` switch; `describe` (genes in plain English) |
| `supertrader/backtest.py` | `run_backtest` (pure function; also exposure: time in market, share invested; each trade's R; window days), buy & hold benchmark (return, drawdown, share invested), train/test/holdout `evaluate` (test/holdout only with `peek=True`), `exposure` (fair ratios vs B&H), `summarize` |
| `supertrader/ga.py` | Part 2's genetic algorithm as pure functions: random bots, mutation, crossover, tournament, species seats, `next_generation`, `fitness`, diversity, hall of fame |
| `supertrader/evolve.py` | Part 2's run loop: train/validation/test cut dates, `training_data` (the only data evolution sees), spawn pool, JSON checkpoint every generation, early stop, CSV + SQLite logs, `period_rows` (test/holdout only for final-test) |
| `supertrader/tradelog.py` | SQLite (`data/trades.sqlite`) for the dashboard: backtest runs + trades; evolution runs (with `fitness_version`), generations, species, hall of fame; every peek in `evo_final_tests` (final-test on a champion or consensus bot, `backtest --peek`) |
| `supertrader/agree.py` | do seeds agree? pure functions: gene nudges + sensitivity, which genes matter, clusters, outliers, consensus bot, verdict |
| `supertrader/cli.py` | `download`, `backtest`, `bench`, `evolve`, `resume`, `show-champion`, `sensitivity`, `compare`, `final-test` (`--consensus X`); backtest report (train only unless `--peek`), run summary (train/val), final-test report, seeds comparison (clusters, outliers, consensus bots, validation $ vs B&H); exposure table in every report |
| `supertrader/pfdata.py` | portfolio phase data: past S&P 500 members (github.com/fja05680/sp500, MIT), daily bars for each into `data/cache/pf/1d/`, `panel.npz` (all stocks on SPY's calendar), membership matrix with the ticker-reuse rule, held-out rule, SEC EDGAR earnings 8-K dates (`earnings.csv`) |
| `supertrader/portfolio.py` | portfolio engine (`backtest`: decide at a close, sells then settled-cash buys at the next open, T+1, costs, fractional, 20% cap, $5 min order, window end sells all; optional `tax_on_sale` (average cost, losses carried forward) and `slip_days` (cost per day), returns curve/costs_day/taxes_day), strategies `Momentum`, `Reversal`, `Drift`, benchmark `BuyHold`, `view` (research copy without test days / held-out stocks) |
| `supertrader/pfresearch.py` | yearly walk-forward (textbook + walk-forward pick), benchmarks (SPY, equal weight), combined summary, 2008, nearby settings, luck bar, coverage, the research report; `final_test_text` |
| `supertrader/pfrobust.py` | robustness checks: cost sensitivity (flat cost per side, honest-by-era levels, break-even vs equal weight) and the reversal survivorship stress test (missing index exits, delisting returns) |
| `supertrader/trend.py` | SPY trend filter: month-end SMA signal, one compounding cash account (T+1, $4,000 order cap, tax at each sale with loss carryforward, optional T-bill interest), periods, whipsaws, the pre-registered criteria, report; FRED T-bill download (`data/cache/tbill_DTB3.csv`); `final_test` + `final_test_text` (the only code that loads SPY's test period) |
| `supertrader/insider.py` | insider buying: SEC quarterly Form 4 data sets (`data/cache/insider/`, parsed to `purchases.csv`), `qualify` (code P, officers/directors, >= $10k, originals only), `decision_days` (2nd trading day after the filing date), `map_filings` (point-in-time symbol -> membership, CIK check, missing/hidden), `cluster_filter`, `Insider` fixed-slot strategy, `YearlyEW`, criteria, survivorship stress, report. `qualify` + `decision_days` are pure so a daily live job could reuse them |
| `docs/insider-preregistration.md` | insider rule, 4 trials, 5 criteria, stress test; committed (392bd92) before code (d1805e3) or results |
| `docs/trend-filter-preregistration.md` | the trend filter's rule, 3 trials, four pass/fail criteria and assumptions, committed (c97b054) before any code or result; "Final test" section (test-period criteria) committed (04a864c) before the final-test code |
| `README.md` | the public overview (for admissions readers, recruiters, programmers): summary, safeguards, results tables, lessons, limitations, how to run. Numbers only from existing results |
| `docs/make_charts.py` | rebuilds `docs/evolution.png`, `docs/trend.png`, `docs/costs.png` from saved results (research data only; needs `requirements-docs.txt` = matplotlib, not needed by the system itself) |
| `config/sim.json` | fees (with sources + date checked), slippage, settlement/tax/flat_by/fractional switches (with Alpaca's fractional rules), loss rails as % of budget, evolution settings, basket, holdout, train_frac; `portfolio` (incl. robustness costs) and `trend` (pre-registered) sections |
| `data/runs/<run id>/` | one evolution run: `checkpoint.json`, `generations.csv`, `hall_of_fame.json`, `summary.txt` (train/val), `final_test_<n>.txt` (gitignored). A `--seeds` batch (or `compare`) also writes `data/runs/<batch>-seeds.txt` and `<batch>-consensus.json` (the consensus bots `final-test --consensus` reads) |
| `data/runs/portfolio-research-<time>.txt` | each `pf-research` report (gitignored); `portfolio-<strategy>-<settings>-final_test_<n>.txt` for portfolio peeks; `portfolio-robustness-<time>.txt`; `trend-filter-<time>.txt`; `trend-months=10-final_test_<n>.txt` (trend peeks); `insider-<time>.txt` |
| `trader/config.json` | the user's risk rails (gitignored; recreate with `/trader-setup` on each machine, or copy `trader/config.example.json`, which is committed and has no personal data) |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT for this repo; the day-trader-skill pack's MIT notice (logic ported into data.py/rails.py) and the data sources' terms (none of their data is committed) |
| `tests/` | cost math, lookahead, rails, gap fills, same-bar worst case, take-profit off, settlement, fractional shares, trade log; evolution (gene ranges, reproducibility, no test/holdout leak, train-only fitness, resume, Ctrl+C, old checkpoints); agreement (clusters, outliers, consensus, nudges, report uses training data only); fitness v3 (R cap, penalty, window scaling, v2 still loads, no mixing); exposure + B&H drawdown; backtest hides test/holdout unless `--peek` (logged); final-test of a consensus bot; portfolio (no lookahead, fills at next open, rebalance diffs + 20% cap + $5 minimum, T+1, costs on flat prices, benchmark fairness, delisting, research never sees test/held-out data, walk-forward pick uses the past, peek logged, EDGAR parsing, ticker-reuse rule, held-out rule); trend filter (month-end rule never looks ahead, next-open fills, tax only at the end for B&H and at each gain for the filter with loss carryforward, cash interest uses yesterday's rate and is taxed, order cap + T+1, whipsaws, criteria, 3 trials recorded, no data past the research years; final test starts at the test start in the last month-end position, never trades before it, logged as one peek); insider (transaction code / owner / size / form filtering, filings used two trading days later, point-in-time ticker mapping with CIK check, missing vs hidden, cluster rule, fixed slots, per-sale tax in the engine, 4 trials recorded, stress counting) |

## How to run
Setup (Windows, Git Bash):
```bash
python -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt
```
Setup (Raspberry Pi / Linux):
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
On a new machine also create `trader/config.json` (`/trader-setup`, or copy it over with scp) and run `download`
(the data cache is gitignored).
```bash
python -m pytest                                   # all tests (~6 s)
python -m supertrader download                     # 1h (~2.9 years) + daily (full history) bars, prints data-quality report
python -m supertrader backtest --strategy ma_cross # default genes, 1h bars, whole basket, TRAIN period only; saves to data/trades.sqlite
python -m supertrader backtest --strategy ma_cross --peek   # also test + held-out stocks: logged as a peek (like final-test)
python -m supertrader backtest --strategy dip_buy --params lookback=30,entry_z=-2.5,stop_pct=4 --tickers AAPL,KO
python -m supertrader backtest --strategy ma_cross --interval 1d --params fast=20,slow=100,stop_pct=8,take_profit_pct=20
python -m supertrader bench                        # backtests/second, 1 process vs all cores
python -m supertrader evolve --generations 20      # short evolution run (~30 s): training + validation summary
python -m supertrader evolve --seeds 5 --hours 8   # 5 runs (seeds 42-46), 1.6 h cap each, then "do the champions agree?"
python -m supertrader evolve --bars daily          # evolve on daily bars (train 1993-2010, validation 2010-2016)
python -m supertrader resume                       # continue the newest run, or the rest of its --seeds batch
python -m supertrader show-champion                # newest run's champion with training + validation scores
python -m supertrader sensitivity <run id>         # nudge each champion gene +-5%/+-15% of its range: which genes matter (train/val)
python -m supertrader compare <run id>             # redo a --seeds batch's comparison (any run of the batch; ~6 s for 10)
python -m supertrader final-test <run id>          # THE ONLY way to see an evolved bot's test + held-out scores; logged as a peek
python -m supertrader final-test <run id> --consensus A   # the same for cluster A's consensus bot of that run's batch (run compare first)
python -m supertrader pf-download                  # portfolio phase: past S&P 500 members, ~1,200 daily-bar files (~25 min first time), SEC earnings dates
python -m supertrader pf-research                  # walk-forward report on 2002-2015 (research years only; records each setting in pf_trials)
python -m supertrader pf-robustness                # cost sensitivity + break-even + reversal survivorship stress (research years, ~30 s)
python -m supertrader pf-final-test momentum       # THE ONLY way to see a portfolio strategy's test period + held-out stocks; logged as a peek
python -m supertrader pf-final-test drift --settings k=20   # a nearby setting instead of the textbook one
python -m supertrader trend-download               # T-bill rates from FRED (cash-interest check of the trend filter)
python -m supertrader trend                        # the pre-registered SPY trend filter on 1994-2015 (research only, no peek)
python -m supertrader insider-download             # SEC quarterly Form 4 data sets 2006-2015 (40 files, ~0.5 GB, cached) -> purchases.csv
python -m supertrader insider                      # the pre-registered insider-buying experiment on 2006-2015 (research only, ~35 s)
python -m supertrader trend-final-test             # THE ONLY way to see the trend filter's test period; logged as a peek (done once: #2)
```
Evolution options: `--population` (200), `--generations` (50, or no limit with `--hours`), `--hours` (total, split
evenly between seeds), `--seed` (42), `--seeds` (1), `--bars` (hourly/daily), `--workers` (default `evolution.workers` in
`config/sim.json`, null = all threads but 2; lower it if the CPU runs hot; `--processes` still works as an alias).
Each run also stops early when the best validation score hasn't improved for `patience` (50) generations.
`resume` takes a run id (default: newest) and new TOTAL limits per run. Ctrl+C stops after saving and prints the
training/validation summary. Same seed + same data + same code = same run (checked: also across a resume).

Settings: `config/sim.json` -> `account.cash_settlement` (T+1, default true), `account.tax_rate` (0.25),
`account.flat_by_enabled` (default false; when true, positions close by `flat_by` from trader/config.json),
`account.fractional_shares` (default true; false = whole shares only, like a bracket order needs).
Note: the pack's own `"fractional"` field in trader/config.json is unrelated (trader-budget's weights mode only).
`rails_pct_of_budget` sets max loss per trade (1%) and the daily loss limit (3%) as % of the budget; they replace
the dollar values in trader/config.json inside the simulation (equal at $1,000: $10 and $30). The live
day-trader-skill tools still read the dollars in trader/config.json.
The backtest report shows each period in % and in $ on the $1,000 budget (each stock = its own $1,000 account),
plus a note on scaling (with % rails and fractional shares, % carries over to a bigger account).

Windows note: `python3` was made to work by copying `python.exe` to `python3.exe` in
`%LOCALAPPDATA%\Programs\Python\Python312` (the Store alias otherwise intercepts it). Redo after a Python update.

## Benchmark (this PC, random genomes, train period of 32 stocks)
- Latest (2026-12-04, fractional ON): 1h bars (~3,550 bars/backtest) ~520 backtests/s on 1 process, ~3,200/s on
  16 processes (~99 genomes/s scored on all 32 stocks). 1d bars (~7,000 bars) ~310/s and ~1,600/s.
- Wall-clock numbers on this PC drift by +-20% between runs (the unchanged old code measured 680/5,600 in the
  morning and 445-590/3,700-4,200 later the same day). Use CPU time to compare code changes:
  fractional ON costs ~7% more CPU per backtest (548 vs 590 per CPU-second) because every stock now trades.
- Evolution (2026-12-05, 14 processes): hourly (train ~1.5 years x 32 stocks) 200 bots ~1.0 s/generation,
  1,000 bots ~5 s; daily (train 1993-2010 x 29 stocks) 200 bots ~2 s, 1,000 bots ~9 s. With early stopping
  (patience 50) a 200-bot hourly run ended after 52 generations (~1 min). With `--workers 8` (cooler):
  200 bots hourly ~1.4-1.5 s/generation (2026-12-05, after the exposure stats were added).
- Pi 5 not measured yet (expect several times slower: 4 slower cores).

## Known limitations
Data
- **Survivorship bias**: the basket is stocks listed today. Bankrupt/delisted companies can't be included, so results look better than reality.
- **Hindsight bias in the "laggards"**: they were picked because we already knew they did badly. Several weren't even losers over the 1h window (MRNA +122%, TGT +40%); 7 of 40 lost money (ENPH, LULU, NKE, DOW, UNH, BA, TLT).
- Yahoo is free and unofficial. 1h history is only ~2.9 years (from 2024-01-09), so the 1h test period is ~10.5 months. Known hole: 2026-01-30 and 2026-02-02 are missing most hourly bars (all stocks); early-close days lack the last half hour; ~16 null bars per stock are skipped. Backtests just skip over holes (a stop "during" a hole fills at the next bar's open).
- Adjusted prices: past prices are scaled for dividends (dividends implicitly reinvested). Old price levels are lower than real quotes, so historical whole-share counts are slightly off. Dividend cash and dividend taxes aren't modeled separately.
Fills and costs
- Fractional shares (default ON) follow Alpaca's rules as checked 2026-12-04: market/limit/stop/stop-limit, DAY orders only,
  no bracket/OCO, and only ONE resting sell per position. A live bot holding fractions must keep a DAY stop at the broker
  (re-placed every morning) and watch the take-profit itself (market sell when reached). The backtest's exit model already
  matches that (target fills at target minus slippage, like a market order on the touch). The day-trader-skill's
  trader-budget/trader-broker flow assumes whole-share brackets, so the live Part needs its own exit handling.
  Assumes all 40 tickers are fractionable on Alpaca (not verified: needs API keys, GET /v2/assets/{symbol}).
- Bars, not ticks: within a bar the path is unknown. If one bar touches stop and target, we assume the stop. A stop inside a bar fills at the stop minus slippage; a real stop in a fast market can fill worse (gaps are only modeled at bar opens).
- Take-profit (limit) orders always fill when touched (a real limit may not fill if only touched); we charge slippage on them anyway.
- Slippage model is a heuristic (base 0.1% x sqrt(liquidity ratio), x1.5 first/last hour, capped at 5x), not calibrated on real fills. No market impact from order size (fine at $1,000). On 1h bars the 14:30 bar counts as "last hour" (it reaches into it).
- Fees use today's rates for all history (the SEC fee was $27.80/M in 2024 and $0 from May 2025 to Apr 2026; TAF is paused to $0 for Q4 2026 but we charge the regular rate). Fees are rounded up per trade (Alpaca rounds per day): pessimistic by cents.
Account and rails
- One stock per account per backtest; basket scores are averages across stocks. No multi-stock portfolio yet.
- Long only, no margin, no shorting (matches the config).
- Only the two loss rails scale with the budget. `max_order_usd` ($4,000) and `min_order_usd` ($5) are still fixed
  dollars: max_order starts capping positions above a ~$5,333 budget (75% position cap).
- Settlement T+1 counts trading days present in our data (no explicit holiday calendar). Only "buy with settled cash" is modeled, not every cash-account violation type.
- Max loss per trade is stricter than the pack: sizing assumes the stop sells in the worst (first/last) hour and keeps the
  trade's biggest possible fees out of the $10, so a stop-out without a gap never loses more than the max loss.
  It can still be exceeded two ways, both counted in the report: a price gap past the stop (can be large: worst
  -$85.27, INTC earnings 2026-10-30), or by cents when the stock's volume falls while the trade is open (exit slippage
  wider than estimated at entry; worst -$10.05). Guaranteeing the latter would mean sizing every trade for 5x slippage.
- Daily loss limit uses the pack's definition: each entry counts its full max loss at the stop (fees included), win or lose. `max_orders_per_day` isn't enforced (with 3 trades/day it can't bind). The PDT guard is applied like the pack does, even though PDT rules don't legally apply to cash accounts.
- Entry window (09:45-15:30) applies only to 1h bars; a blocked entry waits for the next allowed bar (usually 10:30). Daily bars fill at the 9:30 open with the wider opening slippage instead.
- flat_by (when ON): exits at the open of the first bar at/after the flat_by time, else at the last bar's close (16:00 on 1h bars, 5 minutes after 15:55).
- With fractional_shares OFF, a $1,000 budget and $10 max loss, expensive stocks (SPY, QQQ, COST, META, MSFT, DIA, mostly TSLA) can't fit one share and never trade ("size" blocks). With it ON (default) every stock trades.
Benchmark comparison and taxes
- Buy & hold pays the same slippage, fees, share rules (fractional or whole) and taxes, but invests ~90% of the account with no stop; bots under the $10 max-loss rail hold far smaller positions, so they lag B&H in rising markets by construction.
- Taxes: one flat rate on the whole period's net profit; losses get no tax benefit; no per-year taxes, wash-sale rule, or carryforward.
Evolution (Part 2)
- Fitness v3 (2026-12-05) = median over stocks of (after-tax expectancy in R, each trade counted at most +r_cap = +5R,
  minus a few-trades penalty of up to 3R: 3R x the shortfall below min_trades). R = a trade's profit / the money
  it risked at entry (its max loss at the stop, incl. worst-hour slippage and fees), so a plain stop-out is about
  -1R and a gap past the stop can be worse (losses aren't capped). Tax is applied to each stock's average R (taxed if
  positive, no refund if negative), not per trade. min_trades (10) is for a window as long as the training window
  (each run freezes that length as `min_trades_days`, 559 days hourly); each backtest window needs min_trades x its
  calendar days / min_trades_days (validation ~3.3, test ~6). Without that, the 6-month validation exam was mostly
  penalty (20-generation check: +0.37R expectancy, -0.58R score) and picked frequent traders. Per-stock calendar days,
  so on daily bars a stock listed mid-training needs fewer training trades than one with the full 17 years. R ignores position size (that was the point: the old fitness let bots win by
  betting $16), so it also ignores that tight-stop trades are capped by the 75% position limit (smaller risk).
  size_frac is fixed at 1 during evolution (`fixed_genes`).
- Median R and average money can disagree in sign (2026-12-05 champion: train +0.099R but -$7.88 after tax on
  average): the median ignores the worst stocks, and taxes hit each winning stock separately.
- Validation picks the champion (best exam score of the run), so the validation score is optimistic too; the more
  generations, the more exams, the more luck. Only test and holdout are honest, and they're one ~10-month period
  (hourly). The validation exam is noisy (~8 trades per stock in ~6 months), and one lucky early champion can
  end a run 50 generations later (it happened: champion from gen 2, stopped at gen 52).
- (Fixed by fitness v3's +5R cap and 3R penalty; history:) R rewarded tight stops with far targets: one +40% move
  on a 1.3% stop is about +28R, while the v2 few-trades penalty was at most 1R. That's how the lookback=5 outliers scored +1.1R on validation (audit 2026-12-05: not a code bug;
  its hourly score rests on ~10 of 762 training trades, and its validation profit is almost all positions still open
  at the window's end; it's in the market 86% of the time, i.e. mostly buy & hold with a stop, and it still made
  less money than buy & hold). Under v3 that bot's training shape (one +28R, nine -1R) scores -0.40R instead of +1.90R.
- Every champion so far loses to buy & hold in money on validation (hourly ~-$105, daily ~-$1,100 per $1,000):
  1%-risk positions are small. The seeds report shows this per champion.
- dip_buy math limit (Samuelson): over n bars |z| <= sqrt(n-1), so lookback 5 can't go past +-2: exit_z >= 2 turns
  the sell signal off, and entry_z near -2 needs a sharp drop after 4 flat bars.
- Seeds comparison (agree.py) thresholds are judgment calls: a gene matters if a +-15% nudge moves training
  fitness >= 0.05R (median over the species' champions); champions cluster if every gene that matters is within
  15% of its range of every member (greedy, best validation first: it cuts a continuum, like the hourly entry_z
  -0.8..-2.5, into chunks); "agree" = one cluster holds >= 60% and its validation scores' middle half spans
  <= 0.10R; a score is an outlier beyond 3 robust SDs (and 0.10R) from the median. Training fitness is rugged:
  5% nudges often move it 0.1R+, so almost every number gene "matters". Consensus bots score lower in training
  than their members (each member sits on its own sharp peak). `--hours` is split evenly; time saved by an early
  stop isn't given to the other seeds.
- Gene ranges were widened 2026-12-05 (lookback 5-400, exit_z -1..4, take_profit 0.5-100% + `take_profit_on`,
  fast 2-150, slow 5-500). Mutation and nudges are % of range, so wider ranges = bigger steps (a typical lookback
  mutation is now ~40 bars; a log scale would suit such genes better) and the 15% agreement tolerance is looser in
  absolute terms. stop_pct stays >= 0.5% although a third of the hourly hall of fame sits there: tighter stops are
  at cost level and only inflate R. A switch flips with probability mutation_sigma when it mutates.
  Older checkpoints load with `take_profit_on` = on (their old behavior); their champions came from the old ranges.
- The Part 1 `backtest` command shows the train period only (its train = evolution's train + validation). `--peek`
  adds test + holdout and is logged in `evo_final_tests` (run_id 'backtest'), counted in the same peek total.
  Its peek scores use the current config's fitness, not a run's frozen one.
- Daily bars: stocks listed after the validation cut (META, DOW, MRNA) have no training data and are skipped
  everywhere, including final-test. Train 1993-2010 spans very different markets from the test (2016-2026).
- Checkpoints carry the fitness version (`evolve.VERSION`, now 3; every report prints it, SQLite has `fitness_version`).
  Version 1 (money fitness) can't be loaded. Version 2 runs (no R cap, penalty 1R, no window scaling) still load,
  resume and final-test with their own frozen settings, labeled v2; the comparison refuses to mix versions.
  Fitness numbers of different versions can't be compared (the overnight batches are v2).
- Species seats: each species keeps >= 25% of the population; the other 50% follow the top 20% bots' species mix.
  Two species with 5-6 genes each is a small search space: a few thousand bots already cover most of it.
- Resume refuses if the cached training data changed (fingerprint). Cut dates are frozen in the checkpoint.
  Reproducibility is per machine: PC vs Pi floats could differ in the last bits (not checked).
- Ctrl+C: the recovery logic is tested (fake interrupt), the real Windows console signal with a pool wasn't.
- Exposure stats are measured at bar closes: a trade opened and closed inside one bar counts as 0% time in the market.
  "Invested" averages over every bar (0 while out), so per $ invested = return / that average. Ratios are of
  averages over accounts (not averages of ratios), after tax, and not annualized: compare bot vs B&H over the same
  window, not across windows of different length. Return/maxDD uses each account's max drawdown on bar closes.
- final-test of a consensus bot reads `<batch>-consensus.json` as of the last `compare`: resume the batch and the
  letters/genes can change, so run `compare` again first. Its peeks are logged as `<batch>-consensus-<letter>`.
Portfolio research (2026-12-06)
- Universe = S&P 500 members on each decision day (github.com/fja05680/sp500, MIT; first ~5 years may miss some
  symbols per its author). Survivorship bias remains: Yahoo has no data for roughly half of past members (mostly
  bankrupt, bought, or renamed companies; the report prints coverage per year). The missing ones are mostly the worst
  outcomes, so every result is too good; "buy the losers" (reversal) is flattered most. Comparing with equal-weight
  buy & hold of the SAME stocks cancels part of it.
- Ticker reuse: a span counts only if the ticker's prices exist within 31 days of the span's start. A ticker that
  later belonged to a company with OLDER history (e.g. "T": SBC's history under AT&T's old ticker) slips through and
  trades the wrong company's prices for that span. Not measured.
- Delisting: a held stock whose prices stop is sold at its last close (optimistic for bankruptcies, and the engine
  knows the prices won't come back: mild lookahead). No adjustment for delisting returns.
- Drift: earnings dates = acceptance time of 8-Ks with item 2.02 (exists since Aug 2004; SEC's acceptance time is New
  York time despite its 'Z'). Only companies in SEC's CURRENT ticker map get dates (extra survivorship bias), and an
  8-K can come days after the actual release (rare for large caps). Reaction = 3-day return minus SPY's, not the
  textbook earnings surprise vs analyst estimates (not free). Releases before the 16:00 close count that day.
- A month = 21 trading days, a week = 5 for lookbacks. Sharpe uses no risk-free rate (lowers everything alike).
- Each walk-forward year is a fresh $1,000 account that sells everything at the year's last close (one extra round
  trip a year for every strategy and benchmark; taxes per year, no carry-forward of losses).
- Equal-weight buy & hold runs on 100x the money (fees round up per order to the cent; at $1,000 its ~$2 positions
  would mostly pay rounding) and is reported per $1,000. Strategies run on the real $1,000.
- Costs reuse the hourly model on daily bars: every fill is at the open (x1.5 opening slippage) and the liquidity
  multiplier uses dividend-adjusted dollar volume vs $1B/day, so 1990s/2000s fills pay up to 0.75% per side.
  Pessimistic on purpose, and it hits high-turnover strategies hardest (reversal, then momentum).
- T+1: a rebalance sells at the next open and buys with settled cash, the rest a day later, so weekly reversal
  enters a day late (real for a cash account; the effect decays within days).
- Robustness (pf-robustness): honest costs per side by era (2002-03 0.10%, 2004-07 0.05%, 2008-09 0.10%, 2010-15
  0.03%; sources in config/sim.json) were fixed and committed (85cbf8b) BEFORE the check ran. They are averages for
  S&P 500 stocks; reversal buys the week's biggest losers, which trade at wider spreads (Chen & Velikov 2023: ~4x the
  median), so "honest x2" is the fairer guess for reversal (a caveat noticed after seeing results). Flat costs ignore
  market impact (fine at $1,000). Fees still round up per order (~0.03% of a $90 sale), which matters at 0.02%.
- Survivorship stress: events = members that left the index with no usable prices (203 in 2002-2015; 17 known
  bankruptcies, final ticker ending in Q). Realistic case = known bankruptcies at Shumway's -30%; it assumes reversal
  caught each one in its final week (harsh) but not the weeks of decline before (lenient). "Every missing exit" is
  an impossible bound (most were buyouts). Amounts are on the starting $1,000; Sharpe can't include the adjustment.
- pf_trials has a `kind` column: 'strategy' (14, the luck count) vs 'robustness' (30: the same textbook strategies
  re-scored; counting them would raise the 14-year bar from 0.61 to 0.74). Relabeling a scenario creates a new row:
  delete the old label's rows (done once, 2026-12-06).
- The walk-forward pick scores the previous 5 yearly windows by average after-tax return / average max drawdown.
- The test start is frozen at 2016-10-04 (Part 2's daily cut) in config/sim.json; held-out = sha256 rule (~20%)
  plus Part 2's held-out stocks. pf_trials counts every strategy/setting ever run on research data (14 so far).
- Data sanity: a span is dropped if its median dollar volume is under $1M/day or a price passes $1M (caught EP, AIT
  1996-99 and PARA: another company's or garbage prices). Reused tickers whose new owner has older history (e.g. "MD"
  1996-97 = McDonnell Douglas, Yahoo's MD = another company) still slip through.
- Coverage of each year's members with usable prices: 36% (1996), 48% (2002), 58% (2008), 71% (2015). Earnings dates:
  54,989 releases for 677 companies (22,011 in the research view).
Trend filter (2026-12-06)
- Hindsight in the CHOICE of rule: the 10-month filter is famous (Faber 2007, data through 2006) largely because it
  dodged 2000-02 and 2008, and our research period is that same history. Passing on 1994-2015 was expected, not a
  discovery. Only the test period (from 2016-10-04, after publication) is a fair exam.
- Taxes: one flat 25% on every gain. In reality buy & hold's gain is long-term (lower rate) while most of the filter's
  gains are held under a year (short-term, higher rate): the flat rate flatters the filter. Taxes leave the account at
  the moment of each sale (really next April). Losses carry forward; no refund for what's left at the end.
- Dividends are inside the adjusted prices and never taxed (real dividends are taxed yearly; flatters buy & hold,
  which holds SPY more of the time). The signal uses adjusted (total-return) closes, not the quoted price.
- Cash interest = FRED DTB3 (3-month T-bill, discount basis), taxed at 25% as it accrues. A broker's cash rate is
  usually lower unless you actually buy T-bills or a T-bill fund. Main result uses 0%.
- Costs: 1994-2001 levels are half the minimum tick at SPY's price (tick history from memory, not a paper); 2002-2015
  reuse the S&P 500 stock levels (pessimistic for SPY). Both legs hold 90% (the cash buffer rail), as in the
  portfolio phase's SPY benchmark. The $4,000 max order splits big re-entries over 2 days.
- Monthly checks only: a crash inside a month (like 1987 or March 2020) is fully taken before the filter can act.
  Its worst drawdown (18.5%) came from 2010-15 false alarms, not from the crashes.
- Small sample: two crashes decide the result; 9 of the 10-month rule's 12 exits were whipsaws.
- SPY's rows after 2015 are read from disk and dropped right away (like the portfolio phase's view).
- pf_trials: 'trend' months=10/8/12 are kind 'strategy' (count 14 -> 17); cost/T-bill variants are 'robustness' (+9 -> 39).
- Final test: 0.03% per side for 2016-2026 (continuing 2010-15; pessimistic for SPY). The 10-month average at the test
  start uses month-end closes from before it (known at the time). The test period overlaps nothing in research, but
  2016-01..2016-10-03 is used only to warm up the average. One 10-year period with one slow bear (2022), one fast crash
  (2020) and a sharp dip (2018): still a small sample, in the other direction.
Insider buying (2026-12-07)
- SEC's bulk data starts in 2006 (research 2006-2015) and has filing DATES, not acceptance times: every filing is
  treated as known the next trading day and bought the open after (up to one day later than a live bot could).
- Survivorship: 11-26% of qualifying filings at S&P 500 members each year have no Yahoo prices (mostly bought or
  bankrupt companies), so they can't be traded; another ~20% are on held-out tickers (hidden). The stress test's
  "all missing ones lose 30% / 100%" is a harsh bound (most missing companies were buyouts at a premium).
- The pre-registered stress formula was flawed (it counted every filing, even repeats for a company already in a slot,
  and added compounding losses, so values went below zero). The report shows it literally and a corrected version
  (counted like real signals, losses compounded), labeled as fixed after the first run. The verdict doesn't use it.
- Ticker mapping trusts the symbol written on each filing (self-reported; 15 or fewer filings a year dropped by the
  CIK check). Company size is proxied by 20-day $ volume (market caps aren't in our data).
- One compounding account with tax at each sale; equal weight is rebalanced yearly with the same per-sale tax. A buy
  that can't fully fill for lack of settled cash stays partial (slots re-decided daily).
- Opportunistic vs routine insiders (Cohen, Malloy & Pomorski) isn't modeled: it needs 3 years of history per insider.
- Broader (small-cap) universe deferred: it needs a new price download and has far worse survivorship.

## Status / next steps
- 2026-12-04: Part 1 done. 32 tests pass. Data for 40 tickers cached; ma_cross/dip_buy backtests run on 1h and 1d.
  Default genes lose slightly after costs and trail buy & hold (expected: nothing has been optimized yet).
- 2026-12-04 (later): position-size bottleneck fixed with fractional shares (Alpaca rules checked, setting default ON);
  max-loss sizing now includes worst-hour exit slippage + fees; report in $ and %; 38 tests pass.
  Default genes, test period, avg per $1,000 account: ma_cross -$20.53 before tax (whole shares: -$7.14) vs B&H +$190.34;
  all 72 runs now trade (was 61). Fractional removes an artificial handicap; it doesn't create an edge: unoptimized
  genes now trade more (incl. expensive stocks) at the full $10 risk, so they lose a bit more. B&H also gains (+$366 vs +$340 train).
- TODO (user): `sec_user_agent` in `trader/config.json` is still the placeholder. Claude's privacy plugin blocks it
  from writing an email into files, so fill it in by hand. Part 1 doesn't use it.
- 2026-12-05: Part 2 done. Loss rails are now % of budget (1% / 3%). 50 tests pass. 20-generation run (200 bots,
  seed 42, ~25 s, reproducible): best training fitness rose from -0.08% to +0.40%, but those bots (dip_buy, shallow
  dips, long holds) scored -1.4% to -2.6% on validation: memorizing. dip_buy took 148 of 200 seats; the champion
  (best validation) is a ma_cross (17/38 bars, 8.8% stop, 15.3% target, size 14%). Honest scores after tax: test
  -$0.84, holdout -$2.92 per $1,000 (defaults -$23.19 / -$14.61; B&H test +$131.92). Losing less than the defaults
  only because of the bet-small loophole ($16 positions). Conclusion so far: no edge in these two strategy families
  on 1h bars after costs.
- 2026-12-05 (later): fitness switched to expectancy in R (size_frac fixed at 1), early stopping (patience 50),
  `--seeds N` batches with a "do the champions agree?" comparison, `--bars daily`, and test/holdout moved to a
  separate logged `final-test` command. 57 tests pass. Peek count starts at 0 (the earlier session's report showed
  test numbers for the old-fitness champion; that wasn't logged).
  20-generation hourly check (seed 42, train/val only): best training bots rose to +0.288R but scored -0.82R on
  validation (memorizing). Champion = gen 2 dip_buy (lookback 100, entry -2.0 sd, exit +1.1 sd, stop 1.4%,
  target 26.3%): train +0.099R, validation +0.243R; after tax per $1,000: train -$7.88, validation +$23.25
  (defaults -$47.92 / -$2.81); average position ~$500 (no more betting small). 3-seed check (8 generations):
  all dip_buy (lookback 78-100, entry -1.5 to -2.1 sd), validation +0.03R to +0.24R, genes spread 15-56%: "disagree".
- 2026-12-05 (later): CPU hit 90°C during evolve, so `--workers N` on evolve/resume plus a default in
  `config/sim.json` (`evolution.workers`, null = all threads but 2). Same seed = same result whatever the worker
  count (tested). 58 tests pass.
- 2026-12-05 (overnight batches, 10 seeds x 1000 bots, old gene ranges): hourly 10/10 dip_buy (lookback 85-100 and
  exit_z ~2 at the old maxima, stop 1.4-2.1%); daily 8/10 ma_cross in two groups (47/118 x3 seeds; 14-25/120-193),
  stop 4-6%, take-profit near the 40% max. Each batch had a lookback=5 dip_buy outlier at ~+1.1R validation
  (audited: see Known limitations). No final-test run: peek count still 0.
- 2026-12-05 (later): widened gene ranges + `take_profit_on` switch; `sensitivity` and `compare` commands; seeds
  report now clusters champions on the genes that matter, flags outliers, builds a consensus bot per cluster and
  shows validation $ vs B&H. 64 tests pass. Re-run on the overnight batches (training/validation only):
  hourly "split": the 9 non-outliers agree on lookback (4%), exit_z (2%), stop (5%) but not entry_z (48%);
  daily "split": cluster A 5 seeds (fast ~20 / slow ~178), B 3 seeds (47/118); both lookback=5 bots flagged.
- 2026-12-05 (evening): fitness v3 (R capped at +5R per trade, few-trades penalty up to 3R, min_trades scaled to each
  window's length; VERSION 3, v2 runs still load labeled v2); exposure stats + return per $ invested + return/maxDD
  for bots and B&H in every report; Part 1 `backtest` hides test/holdout unless `--peek` (logged as a peek);
  `final-test --consensus X`. 72 tests pass. Peek count still 0.
  20-generation hourly check (200 bots, seed 42, v3, train/val only): champion = gen 10 dip_buy (lookback 125, entry
  -0.94 sd, exit +2.25 sd, stop 3.0%, target 10.9%): train +0.178R, validation +0.354R; after tax per $1,000:
  train +$13.06, validation +$18.87 (first champion positive in money on both; B&H +$120.52 / +$132.24). Exposure on
  validation: in market 51%, 16% invested on average; per $ invested +11.5% vs B&H +14.6%; return/maxDD +0.50 vs
  B&H +0.96. Wider stop than the v2 champion (3.0% vs 1.4%): the cap stopped rewarding tight stops. v2 and v3
  fitness numbers aren't comparable.
- 2026-12-06: portfolio research phase built (pfdata/portfolio/pfresearch, `pf-download`, `pf-research`,
  `pf-final-test`); risk rules for portfolios approved (see portfolio.py). 88 tests pass. 1,210 past-member tickers:
  750 with Yahoo data. Walk-forward 2002-2015 (drift 2010-2015), research years only, per $1,000 a year, after tax:
  momentum (12-1, top 10, monthly) +$385 total vs equal weight +$810 and SPY +$526, Sharpe 0.25 (EW 0.47), beat EW
  5/14 years, 2008 -46.6% (EW -35.0%); costs $48/yr; before costs ~+$1,446 vs EW ~+$1,397 (a tie sunk by costs).
  Reversal (1 week, 10 losers, weekly) -$2,734, Sharpe -0.63; costs ~$400/yr (~1,000 trades/yr) wipe out a gross
  ~+$2,917 (partly survivorship-flattered); 2008 -20.4%. Drift (top 10% reactions, hold 60 days) +$224 vs EW +$528,
  Sharpe 0.37 (EW 0.78), behind even before costs. Nearby settings and the walk-forward pick didn't change the picture.
  Luck bar: 0.61 Sharpe (14 combinations, 14 years), 0.94 for drift (6 years). NONE clears it, on raw Sharpe or on the
  edge over equal weight. No pf-final-test run: peek count still 1 (the user's consensus-A final-test of 2026-12-06).
- 2026-12-06 (later): robustness checks (`pf-robustness`), research years only, textbook settings, after tax vs
  equal weight at the same cost. 92 tests pass. Break-even cost per side: momentum 0.005% (it ties equal weight even
  at zero cost: +$37 over 14 years), reversal 0.142%, drift none (trails at zero cost). At honest costs by era:
  momentum -$47 vs EW, drift -$200, reversal +$937 (Sharpe 0.63, vs-EW Sharpe 0.45 < luck bar 0.61), but at 2x honest
  only +$285. Survivorship (before costs): reversal's edge +$2,345 drops to +$1,897 (known bankruptcies at -30%),
  +$1,525 (-55%), +$854 (-100%). Honest costs AND realistic survivorship: +$553 vs EW over 14 years, beat EW in 5/14
  years; 2008-2009 alone +$689, the other 12 years -$136; at 2x honest costs -$127. Verdict: no dependable edge.
  Peek count still 1.
- 2026-12-06 (late): trend filter, pre-registered (c97b054) before code (52d94c5) or results. 101 tests pass.
  Research 1994-2015, one compounding $1,000 account, honest costs, cash 0%, 25% tax at each gain. 10-month filter vs
  SPY buy & hold: after tax $4,266 vs $4,743 (before tax $6,350 vs $5,990: taxes at each sale flip it), max DD 18.5%
  vs 53.8%, annualized return/maxDD 0.368 vs 0.136, Sharpe 0.76 vs 0.53, invested 69%, 25 switches, 9 of 12 exits
  whipsaws. 2000-02: -6.0% vs -36.4%; 2008-09: +19.7% vs -19.6%; bulls missed 15 points (2003-07) and 60 points
  (2010-15). All four criteria PASS; also for 8/12 months, harsh costs and T-bill cash (with T-bill interest the
  after-tax totals are about even: $4,762 vs $4,796). Luck bar 0.51 (17 trials, 22 years); the 14-year bar is now
  0.64. Peek count still 1.
- 2026-12-07: `trend-final-test` built after its criteria were pre-registered (04a864c) and committed (0d877e7), run
  ONCE: peek #2. 103 tests pass. Test 2016-10-04..2026-12-04, cash 0%, 25% tax, 0.03% cost, 10-month rule vs SPY
  buy & hold: after tax $1,717 vs $2,989 (before tax $2,023 vs $3,652), max DD 23.7% vs 31.6% (needed <= 22.1%),
  annualized return/maxDD 0.230 vs 0.360, Sharpe 0.66 vs 0.84, 2022 -20.1% vs -17.4%: FAIL on all four criteria,
  also with T-bill cash and with no taxes. 21 switches, 10 of 10 exits whipsaws (2018, 2019, 2022 x2, 2023, 2025,
  2026...). March 2020 went better than expected (out at the 2020-03-02 open after February's drop: -10.8% vs -31.6%
  from the 2020-02-19 peak) but the June re-entry at a higher price missed part of the rebound. Verdict: the research
  pass didn't hold after the rule was published; don't trade it, and don't tweak it on these results.
- 2026-12-05 (night, recorded 2026-12-07 from the saved seeds reports): v3 batches with the wider ranges, 10 seeds x
  1000 bots each. Hourly (624,532 bots): 10/10 dip_buy, validation +$13..+$25 after tax vs B&H +$132, verdict "split"
  (cluster A = seeds 44/49/47/42); its consensus bot A was final-tested = peek #1 (test +0.050R / +$1.11, holdout
  -0.185R / -$58.96). Daily: 10/10 dip_buy with lookback 5, 98% in market but 8% invested, validation +$54..+$69 vs
  B&H +$1,137, "split"; not final-tested.
- 2026-12-07: README.md + 3 charts (docs/make_charts.py; matplotlib in requirements-docs.txt). Nothing re-run on hidden
  data: peek count still 2, pf_trials still 17 strategy / 39 robustness. 103 tests pass.
- 2026-12-07: insider buying, pre-registered (392bd92) before code (d1805e3) or results. 111 tests pass. 102,657
  qualifying filings (all US issuers) 2006-2015; at S&P 500 members 332-1,107 a year, ~40 per year get a slot (20 slots
  x ~2 turns). Textbook (hold 126 days, 20 slots), honest costs, 25% tax at each gain: after tax $1,718 vs equal weight
  $1,892 and SPY $1,673; Sharpe 0.43 vs 0.50 (edge +0.07, luck bar 0.78 for 21 trials over 10 years); beat equal weight
  in 3 of 10 years; 2x costs $1,695 vs $1,889; yearly edges sum to -1.8 points with 2009 alone +31.0; max DD 63.4% vs
  53.2%; 2008 -43.9% vs -35.7%. FAIL on all 5 criteria. Sensitivity (information only): hold 63 days $2,313 (beats
  equal weight on money but fails Sharpe/luck, years and concentration), hold 252 days $1,753, cluster 2+ $1,435.
  Survivorship stress (corrected, harsh): edge -$1,030 at -30%, -$780 at -100%. Peek count still 2.
- 2026-12-07: public-release prep. README adds the insider experiment, Credits and License; LICENSE (MIT) and
  THIRD_PARTY_NOTICES.md added; `trader/config.example.json` committed and the missing-config message points to it.
  Audit of all files in every commit: no email, name, secret, absolute path, data cache, SQLite file or
  trader/config.json was ever committed; largest file is a 100 KB chart. All commits' author email is the user's
  personal Gmail (decision on noreply email / history rewrite left to the user). Fresh clone + venv + pytest: 111 pass.
- 2026-12-07: history rewritten with git filter-repo: author/committer email on all 25 commits changed from the
  personal Gmail to 94066214+Dqsaa@users.noreply.github.com (dates, order, messages and file contents unchanged, checked
  against a backup bundle); every hash cited in README.md, CLAUDE.md and the pre-registration docs updated to the new
  hashes. Older file versions inside the history still cite the pre-rewrite hashes. This repo's git config now uses the
  noreply email, so new commits don't bring the Gmail back.
- Next: (0) portfolio phase: no strategy earned a peek (robustness checks agree). Options: a cheaper-to-trade variant (e.g. momentum with a
  turnover buffer: only replace a holding when it falls well out of the top k) counts as a new trial; or accept that
  equal-weight buy & hold of the universe is the bar to beat. (1) overnight v3 batches with the wider ranges: `python -m supertrader evolve --seeds 10 --population 1000
  --hours 4 --workers 8 && python -m supertrader evolve --seeds 10 --population 1000 --hours 4 --bars daily
  --workers 8`. (2) Only if a batch's verdict is "agree", `final-test` one bot from it (a champion, or
  `--consensus <letter>`; one peek). (3) Part 3 (NEAT).
