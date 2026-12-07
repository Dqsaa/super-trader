# Trend filter on SPY: pre-registration

Written and committed on 2026-12-06, BEFORE any trend-filter code existed and before any result was seen.
The numbers the code reads are in `config/sim.json` under `"trend"`, committed together with this file.
None of it may be changed after results are seen. A changed rule would be a new trial.

## Goal
The goal is smaller crashes, not higher returns. The filter holds SPY in uptrends and cash in downtrends, so it may
step aside for most of a long crash (2000-02, 2008). The expected price is some lost return from false alarms.

## 1. The rule (textbook)
- At each month-end close (the last trading day of each calendar month), compute the 10-month simple moving average.
  This is the mean of the last 10 month-end closes, including this one.
- SPY's close above that average: hold SPY. Otherwise: hold cash.
- Orders fill at the next trading day's open. Nothing else is checked between month ends.
- Prices are the dividend-adjusted closes in our cache (`data/cache/1d/SPY.csv`), the only ones we have. This makes
  them a total-return series.

## 2. Trials
- Textbook: 10 months. Sensitivity only: 8 and 12 months.
- These 3 trials are added to the luck count (SQLite `pf_trials`, kind 'strategy', strategy name `trend`).
- The 12-month version needs 12 month-ends before its first signal. SPY's data starts 1993-01-29, so all three can
  decide at the 1993-12-31 close.
- Cost and cash-interest variants are assumption checks (kind 'robustness'), not new trials.

## 3. Success criteria
The filter PASSES only if ALL four hold for the textbook 10-month rule on the research period. It is compared with
SPY buy & hold paying the same costs and taxes.

**Main assumption set:**
- honest costs by era;
- cash earning 0%;
- 25% tax.

**Criteria:**
1. **Max drawdown at least 30% smaller.**
   - Test: filter max DD <= 0.70 x buy & hold max DD.
   - Max DD is measured on the account's daily closing value before tax.
2. **Return / max drawdown better.**
   - Return = annualized (compound) after-tax return over 1994-2015, divided by max DD.
   - Annualized because over 22 years total return compounds and would favor whichever side simply earned more.
   - The report also shows total return / max DD, for information only.
3. **Sharpe at least about equal.**
   - Test: filter Sharpe >= buy & hold Sharpe - 0.05.
   - Sharpe = daily returns of the before-tax account value x sqrt(252), with no risk-free rate, as in the
     portfolio phase.
4. **Helps in BOTH crashes.**
   - The two crashes are 2000-02 (from the 1999-12-31 close to the 2002-12-31 close) and 2008-09 (from the
     2007-12-31 close to the 2009-12-31 close).
   - In each of these spans, the filter must have:
     - a smaller max drawdown inside the span than buy & hold, AND
     - a higher return over the span than buy & hold.

The 8- and 12-month results are reported against the same criteria for information. They cannot rescue a failing
10-month rule, and they cannot sink a passing one; they only show whether 10 is a lucky spot.

## 4. Assumptions
**Research period:**
- One account compounds from the first open of 1994 to the last close of 2015. It sells everything at that close, as
  in the portfolio phase.
- The hidden test period (from 2016-10-04) is never loaded.

**Account:**
- $1,000 budget, fractional shares.
- Cash account with T+1 settlement: buys use settled cash only.
- Rails from `trader/config.json`:
  - the 10% cash buffer: "hold SPY" means 90% of the account in SPY;
  - $5 minimum order;
  - $4,000 maximum order per day (the rest of a buy waits for the next open).
- Buy & hold invests the same 90% at the first open and sells at the last close. This matches the portfolio phase's
  SPY benchmark: an index fund is not held to the 20% single-stock cap.

**Costs:**
- Honest per side. SPY is the most heavily traded ETF and nearly always quoted at the minimum price step (tick), so:
  - **1994-1996: 0.15%.** Half of a 1/8-dollar tick at SPY's real price of ~$45-75 is 0.08-0.14%; rounded up.
  - **1997-2001: 0.05%.** Sixteenths from mid-1997, then decimals in 2001. Half of 1/16 at ~$75-150 is
    0.02-0.04%; rounded up.
  - **2002-2015: the portfolio phase's S&P 500 stock levels** (0.10% / 0.05% / 0.10% / 0.03%; sources in
    `config/sim.json` robustness). These are pessimistic for SPY, whose spread after decimalization was about one
    cent on ~$100, i.e. ~0.005% per side. Kept anyway, so no new number was chosen for this era.
- Stress test: the old harsh model.
  - It is the liquidity-based slippage from `costs.py` at the open.
  - It uses SPY's dividend-adjusted dollar volume, up to 0.75% per side.
- SEC/TAF/CAT fees at today's rates in all cases.

**Taxes** (25%, `account.tax_rate`):
- **Gains:** a sale pays 25% of its realized gain at the moment of the sale, after using up any losses carried
  forward. A loss is carried forward to later gains.
  - Buy & hold sells once, at the end, so it pays tax only then.
  - The filter pays at every sale with a gain, which shrinks what compounds afterwards.
- **Interest:** interest on cash is taxed at 25% as it accrues.
- **No refund:** losses still carried forward at the end get no refund.
- **"Before tax":** the same run with no tax at all.

**Cash interest:**
- 0% (main), and the actual 3-month T-bill rate as a check.
  - The rate comes from FRED series DTB3 (secondary market, daily).
  - Each day's interest uses the previous trading day's rate.
- It applies to all cash, settled or not, for both the filter and buy & hold (buy & hold's 10% buffer also earns it).

## 5. Report definitions
**Switches:**
- Every change of position counts: each exit and each entry, the first entry included.
- Buy & hold has 1 (its final sale is the window end, not a switch).

**Whipsaw:** an exit followed by a re-entry whose open price is higher than the exit's open price.

**Periods** (each from the previous year's last close):

| Period | Years |
|---|---|
| 2000-02 crash | 2000-2002 |
| 2003-07 bull | 2003-2007 |
| 2008-09 crash | 2008-2009 |
| 2010-15 bull | 2010-2015 |

For each period, the report shows:
- the return and the max drawdown inside the period;
- for crashes, the share of buy & hold's loss that was avoided;
- for bull markets, the percentage points of buy & hold's gain that were missed.

**Luck bar:** sqrt(2 ln N) / sqrt(years), with N = all strategy trials so far including these 3, and years = 22.

## Not in this experiment
Changing the rule after seeing results, other assets, leverage, final-test.

# Final test: pre-registration

Written and committed on 2026-12-07, after the research result (PASS, commit c091840) and BEFORE any
`trend-final-test` code existed or any test-period number was seen. Numbers in `config/sim.json` under
`"trend" -> "final_test"`. The test runs once and is logged as a peek (SQLite `evo_final_tests`).

## What is tested
- The 10-month textbook rule only, exactly as in section 1. 8 and 12 months are not run.
- Test period: from the frozen test start 2016-10-04 to the last day in the cache (2026-12-04 when written).
- **Account:**
  - one $1,000 account, compounding;
  - first fills at the 2016-10-04 open, everything sold at the last close.
- **Starting position:** 2016-10-04 is not a month end, so the account starts in the position given by the last
  month-end signal before it (the 2016-09-30 close). That signal's average uses month-end closes from before the
  test start, which were known at the time.
- **Account rules:** the same as in research: 90% invested when in, T+1, $5 minimum and $4,000 maximum order, fees,
  tax at each sale with a gain after losses carried forward.
- **Honest cost:** 0.03% per side for all test years. This continues the 2010-15 level; it is pessimistic for SPY.

## Pass criteria (main assumptions: honest cost, cash 0%, 25% tax, vs SPY buy & hold with the same)
Definitions are as in research section 3: max DD and Sharpe from the before-tax daily account value; return =
annualized after-tax return.
1. **Max drawdown at least 30% smaller.** Test: filter max DD <= 0.70 x buy & hold max DD.
2. **Return / max drawdown better.**
3. **Sharpe no more than 0.05 lower.**
4. **Helps in the 2022 bear market.**
   - The span runs from the 2021-12-31 close to the 2022-12-30 close.
   - Test: the filter's return over it (before tax) is higher than buy & hold's, i.e. a smaller loss.

PASS = all four. Each criterion is reported PASS or FAIL.

## Reported, not criteria
- **March 2020 COVID crash:** the 2020-02-19 close (the S&P 500's pre-COVID record) to the 2020-03-23 close (its
  low), and from 2020-02-19 to the end of 2020 (the rebound). Return and max DD for both, plus whether the filter was
  in or out on 2020-02-19. A monthly rule is expected to do badly here.
- Switches and whipsaws (definitions in section 5).
- **Variants:**
  - the same four criteria with cash earning the T-bill rate;
  - a no-tax version (as if in a tax-advantaged account: tax 0 for both, so criterion 2 uses before-tax returns).
- Final value in $ and %, before and after tax.

## Not allowed
Changing the rule, the period, the costs or these criteria after seeing the test result. Running it again to "check"
is a second peek and is logged as one.
