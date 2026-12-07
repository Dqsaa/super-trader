# Insider buying: pre-registration

Written and committed on 2026-12-07, BEFORE any insider-buying code existed and before any result was seen. Only
one quarterly data file (2010 Q1) had been downloaded, to read its columns and count signals for the plan. No returns
were computed.

The numbers the code reads are in `config/sim.json` under `"insider"`, committed with this file. Nothing here may
change after results are seen; a changed rule is a new trial.

## Idea
When officers and directors buy their own company's stock on the open market, research finds the stock tends to do
better afterward (Lakonishok & Lee 2001; Jeng, Metrick & Zeckhauser 2003; Cohen, Malloy & Pomorski 2012).

The research also says the effect is weakest in large companies like the S&P 500. A practitioner estimate (2026) is
that most of the gain comes before the Form 4 is public. So a weak result in this universe is the expected outcome.

## Data
- **Source:** SEC "Insider Transactions Data Sets", one ZIP per quarter, 2006 Q1-2015 Q4. This bulk data starts in
  2006, which is why the research period is 2006-2015.
- **Download:** with `sec_user_agent` from trader/config.json, slowly, cached in `data/cache/insider/`.
- **Which filings count:** original Form 4 only. Amendments (4/A) and Form 5 are filed late and are skipped.
- **Qualifying purchase rows:**
  - transaction code `P` (open-market purchase) with acquired/disposed = `A`;
  - a positive price and share count;
  - a security title that isn't preferred stock, notes, debentures, warrants, rights, units, options or bonds.
- **Officer or director:** at least one reporting owner on the filing has a relationship containing "Officer" or
  "Director". 10% owners and "Other" alone don't count.
- **Minimum size:** the filing's qualifying purchases must total at least **$10,000** (shares x price summed over its
  P rows). No classic paper fixes a cutoff; $10,000 is the common practitioner filter, and small purchases are found
  to carry little information.

## Timing (no lookahead)
- The bulk data has the filing DATE but not the acceptance time, and a Form 4 can be accepted until 10 pm with that
  day's date.
- So every filing is treated as public only after the close of its filing date. It counts as known on the next
  trading day, the decision is made at that day's close, and the buy fills at the following open: **the second
  trading day after the filing date.**
- The transaction date is never used for timing.

## Mapping filings to tickers
- **Point-in-time matching:** the filing's own trading symbol (as filed that day) is normalized (upper case, trimmed,
  first token, "-" or "/" to ".") and matched to the S&P 500 membership list (github.com/fja05680/sp500) on the
  filing date.
- **CIK consistency:** within each membership span of a ticker, the issuer CIK must be the same. Filings whose CIK
  differs from the span's most common CIK are dropped and counted (this catches a reused or mistyped ticker).
- **Tradeable signal:** the ticker is in the research view (not held out, has prices) and is a member with a price
  on the decision day (the existing reuse and sanity rules apply).
- **Missing signal:** a member on the filing date whose ticker has no usable prices (mostly dead companies). Missing
  signals are counted per year and used in the survivorship stress test.
- **Hidden:** signals on held-out tickers are dropped without being counted as missing, because those stocks stay
  hidden.

## The textbook rule (trial 1)
- **Account:** one $1,000 account compounding from the first open of 2006 to the last close of 2015. Everything is
  sold at that close.
- **Checked daily.** Positions are held **126 trading days (6 months)**, then sold at the next open.
- **Fixed slots:** 20 slots of 1/20 of the account each (of the 90% invested after the cash buffer). The 20% per-stock
  cap never binds.
- **When there's room:** a new signal fills a free slot (first come, first served). If a day has more signals than
  free slots, the biggest purchase in dollars goes first. Empty slots stay in cash.
- **Duplicates:** a stock already held isn't bought again (no top-up, no extension).
- **Existing portfolio risk rules:** long only, settled cash only (T+1), $5 minimum, $4,000 maximum order, fractional
  shares, no stop-loss.
- **Costs:** honest by era (`portfolio.robustness.honest_costs`, committed in 85cbf8b before any result): 0.05%
  (2006-07), 0.10% (2008-09), 0.03% (2010-15) per side, plus SEC/TAF/CAT fees.
- **Taxes:** 25% at each sale with a gain, after losses carried forward (average cost per stock). No refund for
  losses left at the end.

## Sensitivity (trials 2-4)
1. Hold 63 trading days (3 months).
2. Hold 252 trading days (12 months).
3. **Cluster buying:** a signal fires only when 2+ different insiders (reporting-owner CIKs) have qualifying filings
   on that company with filing dates within the last 30 calendar days, this filing included. It fires on the filing
   that completes the cluster; held 6 months.

These 4 trials are added to the luck count (SQLite `pf_trials`, kind 'strategy', strategy name `insider`): 17 -> 21.

## Benchmarks (same account rules, costs and per-sale taxes)
- **Equal weight:** every member of the universe (research view) with a price, rebalanced each January (decided at
  the last close of the year before). It runs on 100x the money, as in the portfolio phase, and is reported per
  $1,000.
- **SPY buy & hold:** 90% of the account, bought at the first open and sold at the last close.

## Success criteria
Textbook rule vs equal weight, research period 2006-2015, honest costs and tax. PASS only if ALL hold:

1. **Higher after-tax return:** final after-tax value above equal weight's.
2. **Higher Sharpe, and the edge clears the luck bar.**
   - Sharpe = daily returns of the before-tax account x sqrt(252), no risk-free rate.
   - The strategy's Sharpe must be above equal weight's.
   - The Sharpe of the daily return difference (strategy - equal weight) must be >= the luck bar
     sqrt(2 ln N) / sqrt(10), with N = all strategy trials including these 4 (21: bar 0.78).
3. **Beats equal weight in most research years:** at least 6 of 10 calendar years. Yearly return = the after-tax
   account's value at the year's last close / the previous year's.
4. **Still beats equal weight at double the honest costs** (criterion 1 again, both at 2x).
5. **The edge isn't concentrated.** Yearly edge = strategy yearly return - equal weight's, in percentage points. The
   sum over the 10 years must be positive, and no single year's edge may exceed half of that sum.

Only if all five pass do we talk about a final test. The sensitivity trials are reported against the same criteria
for information; they can't rescue or sink the textbook rule.

## Survivorship stress test (robustness runs, not trials)
Signals on members with no usable prices (mostly dead companies, often the worst outcomes) can't be traded. Their
effect is estimated with a delisting return d = -30% (Shumway 1997) and d = -100%.

- **Strategy:**
  - Each missing signal in year Y would have taken a slot with probability q_Y, the share of tradeable eligible
    signals in Y that got a slot.
  - The slot's alternative is the average return r_Y of the real positions opened in Y.
  - Each missing signal changes the final value by **q_Y x (0.9 / 20) x final value x (d - r_Y)**.
- **Equal weight:**
  - Each distinct missing company with a signal in Y that was a member on Y's first trading day would have been held
    at 1 / N_Y (N_Y = all members that day, with or without data). Its alternative is equal weight's return in Y.
  - It changes the final value by **(0.9 / N_Y) x final value x (d - equal weight's return in Y)**.
- **Applied to the after-tax final values** (no tax relief on the loss).
- **Reported:** the edge vs equal weight as measured, at -30% and at -100%.
- Logged in `pf_trials` as kind 'robustness'; double-cost runs are logged the same way.

## Report
- **Per year and combined:** return ($ and %), before and after tax, max drawdown, return / max drawdown, Sharpe,
  % invested, trades, costs paid; 2008 separately.
- **Benchmarks:** SPY and equal weight.
- **Signals:** signals per year (qualifying, tradeable, missing, dropped by CIK or data rules), and the share of days
  with empty slots (fewer than 20 holdings at the close).
- **Company size:** proxied by the 20-day average dollar volume at entry vs the median member's (market caps aren't
  in our data).
- PASS/FAIL per criterion, and the updated luck bar.

## Not allowed
Changing the rule, period, costs, criteria or stress test after seeing results; final-test (not in this experiment);
real money.
