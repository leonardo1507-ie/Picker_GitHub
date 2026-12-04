# Picker study protocol

## Objective

Test whether turning a thematic investment thesis into a tiered supplier basket can reduce realized volatility relative to the headline stocks that express the same broad view. Compare the approach with a TF-IDF keyword screen, thematic ETFs, SPY and structure-matched random portfolios. Economic performance is evaluated through net returns, annualized volatility, drawdown, Sharpe, turnover and assumed trading costs.

## Data and provenance

The frozen price snapshot is sourced from Yahoo Finance. Verify its full SHA-256 with `python fetch_data.py`. The two cohort labels are the weeks of 29 December 2025 and 6 July 2026. The final incomplete week is excluded. Historical prices are aligned by exchange-local week, converted to USD and adjusted for listing overrides. The cleaning log records nonpositive, nonfinite and KRW unit-error observations. Gap fills use earlier prices only. Snapshot coverage, survivor selection and retrospectively sourced descriptions limit historical representativeness.

The evaluation replays 32 Claude responses originally produced in a work session. The response cache preserves the text and hashes of the exact prompts. The supplied 30 June 2026 boundary is an assumed model cutoff. Its use is diagnostic because the themes, description set and responses were assembled retrospectively.

## Model and evaluation

The LLM proposes headline candidates, tier budgets, holdings, rationales and invalidation conditions. Validation resolves eligible tickers and constrains budgets. Sizing uses the frozen construction search across 2018–2022, with equal weighting, inverse volatility and hierarchical risk parity as candidates. The volatility model predicts log realized volatility over the next 13 weeks. Gradient boosting is tuned on 2019–2022 and ranked with trailing volatility and HAR on 2023–2025. Training labels must have matured by the fit date. Validation labels must mature in their fold and selection must be complete by the first portfolio decision. The separate 2026 forecast evaluation scores only complete target horizons.

Weights chosen at week t earn week t+1 returns. The model retains short-sale proceeds in the cash sleeve, charges trading and borrow costs, and drifts weights against net NAV. The pooled series averages weekly sleeve returns. Paired stationary block bootstrap intervals use 2,000 draws and a mean block of four weeks.

Trailing headline volatility is observable at each decision date. The hot/calm threshold is the pooled sample median, which makes the group analysis exploratory. Market-regime and cost sensitivities and the retrospective Scenario C stop examples are diagnostics. They do not constitute prospective tests.

## Results and verification

Follow the repository README and run `python reproduce.py` from the repository root. `outputs/results.md` assembles comparisons and points to generated charts, and the CSVs and `metrics.json` contain the numerical results. The separate manuscript explains the economic interpretation, limitations and implementation risks.
