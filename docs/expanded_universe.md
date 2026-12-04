# Expanded universe for new takes

Picker’s live workshop combines the original global universe with additional US-listed stocks and ETFs. The December 2026 extension contains weekly Yahoo Finance adjusted-close and traded-value histories through the week of 16 November 2026 for 10,198 additional securities. The downloader attempted all 11,226 candidates from the Nasdaq Trader US exchange listing directories after excluding duplicates and assorted non-common instruments. Weekly bar dates use the exchange’s timezone, including daylight-saving changes. The source file records counts, dates and request outcomes.

An additional listing needs 26 observed weeks by the selected decision date, a price for that week, and 20 observed weeks with a median weekly traded value of at least USD 10 million over the preceding 26-week window. These rules qualify 4,224 additional securities for the January decision and 4,638 for July. The wider pool includes 3,426 stocks and 1,696 ETFs and funds in July. Only selected additional tickers’ weekly return histories are sent to the browser. The rest of the catalog is available to the model for screening.

The directory is an as-of-today listing snapshot, so the extension has survivorship bias and does not reconstruct the full set of securities that were listed in early 2026. A broader candidate pool can surface more relevant suppliers. Performance depends on the thesis and holdings. These are exploratory runs using the browser strategy. The manuscript reports the expanded historical comparison based on fixed shortlists and the original frozen-universe study. The live workshop generates new maps on request.

The live spotlight comparator uses individual eligible stocks. Its target stock exposure is 95%. When there are fewer than four names, the spotlight position cap relaxes enough to permit that exposure. Both sides use the same return window and the same schedule and cost assumptions.

- [Nasdaq Trader symbol directory definitions](https://www.nasdaqtrader.com/Trader.aspx?id=SymbolDirDefs)
- [Yahoo Finance historical data](https://help.yahoo.com/kb/SLN2311.html)

To fetch a replacement extension for the configured historical window, run `python scripts/fetch_expanded_us.py --stocks 10000 --etfs 10000` from the extracted archive and restart Picker. This may change coverage as listing directories and provider histories evolve.
