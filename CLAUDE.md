# super-trader

Paper-trading system that uses evolution to breed a "super trader".
Read this file first on any new machine: it is the project's memory.

## Big picture
- **Part 1** (done): fast, realistic paper trader + backtester for US stocks.
- **Part 2** (next): genetic algorithm over a population of strategies (kill losers, breed winners).
- **Part 3**: neuroevolution (NEAT) so bots can find new patterns.
- **Later**: P&L dashboard; the champion paper-trades live 24/7 on a Raspberry Pi 5 (64-bit Linux, ARM, over SSH).
  Heavy evolution runs on the PC (Ryzen 7 5800X, 16 threads, 32 GB RAM, Windows 11).

## Rules (never break these)
- Paper money only. Never place real orders. No Alpaca keys in Part 1.
- Never put API keys or secrets in code, commits or chat. `trader/config.json` is gitignored (it has an email).
- Backtests never touch the internet: they read the local cache only.
- No lookahead: a decision on bar t's close executes at bar t+1's open.
- Risk rails from `trader/config.json` apply to every bot and can never be loosened by a strategy.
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
| `supertrader/rails.py` | loads `trader/config.json`; sizing (pack's 4 limits) and entry checks (pack's rules) |
| `supertrader/strategies.py` | strategies as DNA: signal function + gene schema (type, min, max, default); `ma_cross`, `dip_buy` |
| `supertrader/backtest.py` | `run_backtest` (pure function), buy & hold benchmark, train/test/holdout `evaluate`, `summarize` |
| `supertrader/tradelog.py` | SQLite log of runs + trades (`data/trades.sqlite`) for the dashboard |
| `supertrader/cli.py` | `download`, `backtest`, `bench`; the bench's `_init`/`_job` pool pattern is what Part 2 should reuse |
| `config/sim.json` | fees (with sources + date checked), slippage, settlement/tax/flat_by/fractional switches (with Alpaca's fractional rules), basket, holdout, train_frac |
| `trader/config.json` | the user's risk rails (gitignored; recreate with `/trader-setup` on each machine) |
| `tests/` | cost math, lookahead, rails, gap fills, same-bar worst case, settlement, fractional shares, trade log |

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
python -m pytest                                   # all tests (~1 s)
python -m supertrader download                     # 1h (~2.9 years) + daily (full history) bars, prints data-quality report
python -m supertrader backtest --strategy ma_cross # default genes, 1h bars, whole basket; saves to data/trades.sqlite
python -m supertrader backtest --strategy dip_buy --params lookback=30,entry_z=-2.5,stop_pct=4 --tickers AAPL,KO
python -m supertrader backtest --strategy ma_cross --interval 1d --params fast=20,slow=100,stop_pct=8,take_profit_pct=20
python -m supertrader bench                        # backtests/second, 1 process vs all cores
```
Settings: `config/sim.json` -> `account.cash_settlement` (T+1, default true), `account.tax_rate` (0.25),
`account.flat_by_enabled` (default false; when true, positions close by `flat_by` from trader/config.json),
`account.fractional_shares` (default true; false = whole shares only, like a bracket order needs).
Note: the pack's own `"fractional"` field in trader/config.json is unrelated (trader-budget's weights mode only).
The backtest report shows each period in % and in $ on the $1,000 budget (each stock = its own $1,000 account),
plus a note on scaling: % carries over to a bigger account only if the dollar rails are scaled with it.

Windows note: `python3` was made to work by copying `python.exe` to `python3.exe` in
`%LOCALAPPDATA%\Programs\Python\Python312` (the Store alias otherwise intercepts it). Redo after a Python update.

## Benchmark (this PC, random genomes, train period of 32 stocks)
- Latest (2026-12-04, fractional ON): 1h bars (~3,550 bars/backtest) ~520 backtests/s on 1 process, ~3,200/s on
  16 processes (~99 genomes/s scored on all 32 stocks). 1d bars (~7,000 bars) ~310/s and ~1,600/s.
- Wall-clock numbers on this PC drift by +-20% between runs (the unchanged old code measured 680/5,600 in the
  morning and 445-590/3,700-4,200 later the same day). Use CPU time to compare code changes:
  fractional ON costs ~7% more CPU per backtest (548 vs 590 per CPU-second) because every stock now trades.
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
- Long only, whole shares, no margin, no shorting (matches the config).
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
- Buy & hold pays the same slippage, fees, share rules (fractional or whole) and taxes, but invests ~90% of the account with no stop; bots under the $10 max-loss rail hold far smaller positions, so they lag B&H in rising markets by construction. Part 2's fitness should also look at risk-adjusted results.
- Taxes: one flat rate on the whole period's net profit; losses get no tax benefit; no per-year taxes, wash-sale rule, or carryforward.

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
- Next, Part 2 (genetic algorithm): genome = (strategy name, params); random genomes via `strategies.random_params`;
  mutation = nudge genes, then `check_params` clips them to range; crossover = mix genes of two parents of the same type;
  fitness from `evaluate()` **train** rows only (consider risk-adjusted return, penalize too few trades and gap overshoots);
  run fitness in a spawn-safe `multiprocessing` pool like `cli.cmd_bench`; look at test/holdout only at the end so
  evolution can't overfit to them. Consider a fitness cache keyed by genome.
