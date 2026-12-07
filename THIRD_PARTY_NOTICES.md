# Third-party notices

## day-trader-skill

`supertrader/data.py` (Yahoo chart data source and retry rules) and `supertrader/rails.py` (position sizing and
entry checks) port logic from the day-trader-skill pack: https://github.com/Jakeschincariol/day-trader-skill

```
MIT License

Copyright (c) 2026 Jake Schincariol

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Data (not included in this repository)

- **S&P 500 membership history:** https://github.com/fja05680/sp500 (MIT License, Copyright (c) 2019-2020 Farrell J.
  Aultman). Downloaded at run time by `pf-download`; not redistributed here.
- **SEC EDGAR filings and Insider Transactions Data Sets:** U.S. government data, downloaded at run time under the
  SEC's fair-access policy.
- **Yahoo Finance price data:** downloaded at run time for personal research; not redistributed here.
- **FRED (DTB3, 3-month T-bill rate):** downloaded at run time.
