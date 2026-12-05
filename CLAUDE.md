# super-trader

Paper-trading system that uses evolution to breed a "super trader".
Read this file first on any new machine: it is the project's memory.

## Big picture
- **Part 1** (current): fast, realistic paper trader + backtester for US stocks.
- **Part 2**: genetic algorithm over a population of strategies (kill losers, breed winners).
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
- Must run on Windows (PC) and Linux ARM64 (Pi). Multiprocessing must work with Windows "spawn".
- Git: commit + push after each working change with tests passing. Never commit secrets. No Claude co-author lines.

## Skills used
- `day-trader-skill` pack (github.com/Jakeschincariol/day-trader-skill, MIT), installed in `~/.claude/skills/trader-*`.
  We port its logic (Yahoo chart data source, trader-budget sizing, trader-risk rails) into our engine;
  we do NOT call its scripts inside the backtest loop (too slow).
- `trader-setup` (the user's own skill, synced from claude.ai) creates `trader/config.json`.

## How to run
Setup (Windows, Git Bash):
```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```
Setup (Raspberry Pi / Linux):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Commands: to be filled in once the engine is built.

Windows note: `python3` was made to work by copying `python.exe` to `python3.exe` in
`%LOCALAPPDATA%\Programs\Python\Python312` (the Store alias otherwise intercepts it).

## Known limitations
(Filled in as Part 1 is built.)

## Status / next steps
- 2026-12-04: Tools checked (git 2.56, Python 3.12.10, gh 2.106). day-trader-skill installed.
  BLOCKED: `trader-setup` skill not found on this machine, so `trader/config.json` does not exist yet.
  Next: user runs `/reload-skills`; then run the trader-setup wizard (practice mode ON);
  then user approves the Part 1 plan; then build the engine.
