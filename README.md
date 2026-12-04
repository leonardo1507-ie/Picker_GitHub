# Picker and the Risk of Thematic Portfolios

**Leonardo Gandini, MiF AG-1. AI for Finance capstone, Type A Free Application.**

Picker maps a written investment thesis to a portfolio of headline stocks and suppliers. It compares realized risk and cumulative net returns with each theme’s spotlight stocks. The default reproduction uses the bundled market data, recorded Claude maps, and fixed candidate lists.

## Reproduce the results

Clone this repository or use **Code → Download ZIP** and extract it. Run the following from the folder containing this README, using Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r manuscript/requirements.txt
python reproduce.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. No API key, account, or separate data download is required after dependency installation.

The script checks the inputs, runs 16 tests, regenerates the expanded and original studies, verifies ten reference tables, and rebuilds the figures, manuscript body, and HTML. A successful run prints `PASS expanded_take_results.csv (48 rows)` and `All manuscript reference tables match.` The same commands run under **Actions → Reproduce capstone**.

| Start week | Eligible securities | Beat spotlight | Median gap |
| --- | ---: | ---: | ---: |
| 14 Apr 2025 | 4,274 | 12 of 16 | +19.5 pp |
| 29 Dec 2025 | 4,701 | 12 of 16 | +13.7 pp |
| 6 Jul 2026 | 5,122 | 9 of 16 | +1.5 pp |

All windows end the week of 16 November 2026. Returns are cumulative in USD after modeled costs. The April replay uses the maps for the 29 December 2025 start. In the April replay, Picker had lower volatility in 14 of 16 takes, a shallower drawdown in 13, and led on all three measures in 10.

## Files

| Path | Purpose |
| --- | --- |
| [outputs/picker_app.html](outputs/picker_app.html) | Download and open locally to explore the expanded results |
| [reference/expanded_take_results.csv](reference/expanded_take_results.csv) | Verified take-level returns across all three starts |
| [scripts/run_expanded_takes.py](scripts/run_expanded_takes.py) | Expanded-universe backtest |
| [run_all.py](run_all.py) | Original-study backtest and figure generation |
| [Presentation PDF](docs/Picker_Presentation.pdf) | Four-slide capstone presentation |
| [Timed script](docs/Picker_Defense_Notes.txt) | Speaking notes for the two-minute slot |
| [manuscript/](manuscript/) | Manuscript text and builder for the empirical exhibits |
| [METHODOLOGY.md](METHODOLOGY.md) | Original-study methods |
| [docs/expanded_take_study.md](docs/expanded_take_study.md) | Expanded comparison methods |
| [docs/expanded_universe.md](docs/expanded_universe.md) | Listing coverage and eligibility |

The frozen Yahoo Finance inputs include adjusted weekly closes and weekly FX rates. The additional US listings come from the Nasdaq Trader directories. The historical tests use a later listing snapshot and retrospective maps, which limit inference about prospective performance.

Claude assisted with the original project and supplied the archived responses. OpenAI Codex assisted with auditing, the fixed expansion shortlists, code revisions, verification, and the manuscript. Claude Code improved the manuscript's figure labels.

## Optional live workshop

On macOS open [Start Picker.command](Start%20Picker.command), or install `requirements-app.txt` and run `python serve_app.py --browser-key`. In **Write a take**, paste a workspace-scoped Developer API key from the [Claude Console](https://platform.claude.com/docs/en/get-api-key) into the local app. Use **Research → Rerun all takes** to enter it once for a batch. Keep the key out of GitHub. See [Start Here](Start%20Here.md) for the full setup. The archived results and graded reproduction require no key.
