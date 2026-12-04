# Picker with Claude

1. Open [Claude Console API keys](https://platform.claude.com/docs/en/get-api-key), create a workspace API key, and ensure the account has API credits. Copy the key.
2. On macOS, extract the ZIP and open **Start Picker.command** inside the `picker` folder. The first launch installs the Python dependencies. The launcher can use Python 3.12 or 3.13.
3. The launcher opens **Research**. If the browser does not open, go to [the local app](http://127.0.0.1:8765/#research). Under **Rerun all takes**, paste the key once and click **Run all 16 takes**.
4. The default backtest starts on 14 April 2025, the earliest available batch start, with 4,274 eligible stocks and funds. Research shows the wins, losses, ties and any takes without a usable comparison as they finish. Select a take to inspect the two weekly return series.
5. For a new thesis, open **Write a take**, select a historical start date, and enter the key in that form before clicking **Map the supply chain**. Leave Terminal running. Press Ctrl+C in Terminal to stop.

The batch uses the key in local server memory for its Claude requests and saves only the latest report to `outputs/live_batch_results.json`. Claude bills API usage. Each mapping sends the thesis and the eligible ticker list to Claude’s Messages API. Claude proposes holdings and rationales. Picker checks the response against the eligible universe, then Picker simulates the proposed portfolio and headline comparator using the frozen prices. The resulting practice backtest is retrospective. The official manuscript results use the archived model responses and require no key.

The default model is Claude Haiku 5.5. If your account uses another Claude model, you can start the server with `python serve_app.py --model MODEL_ID`. If Terminal already has `ANTHROPIC_API_KEY` set, the server reads it automatically. Claude can charge API usage for each mapping.

## Terminal setup

From the extracted `picker` folder on macOS:

```bash
./"Start Picker.command"
```

With a Python 3.12 or 3.13 environment activated, you can also run:

```bash
python -m pip install -r requirements-app.txt
python serve_app.py --browser-key
```

## Reproduce the capstone

Use the commands under **Reproduce the results** in `README.md`.

## Expanded universe and the main comparison

Start the local app to use the larger stock and ETF universe. The workshop reports the number that pass the screen for the selected date. The December 2026 extension contains 10,198 additional US-listed weekly price histories. Applying the screen adds 4,224 listings to the January cohort and 4,638 to July. See `docs/expanded_universe.md` for the data and screening details.

Research and the manuscript compare Picker with spotlight stocks across 16 takes. The Research page shows how often Picker had higher returns, lower volatility, and shallower drawdowns. The standalone HTML includes the archived comparison and calculator without a key. Choose **Write a take** there for the link to your local Claude workshop.

## Compare drawdown in dollars

In Research, use **Historical drawdown in dollars** to set a take and a dollar amount. The calculator shows the loss and remaining value at each basket’s worst weekly drawdown, scaled from each basket’s own peak. The same calculator appears on recorded takes and on new takes with backtest results.

## Read the history charts

Archived Research charts begin at the selected backtest start. When a newly generated take has earlier shared price history, the workshop can show that history too. The dashed marker identifies the backtest start. The earlier series replay the later-selected holdings in hindsight. The return cards and recorded Research tables measure the selected backtest window. Use **Chart range → Backtest window** to make the plotted baseline match those cards.
