# Expanded-universe results by take

Run `python scripts/run_expanded_takes.py` from the extracted archive to refresh the results. It writes one CSV and one JSON file under `outputs/`. The Research page shows the JSON after `python run_all.py` regenerates the app.

The experiment takes the recorded Claude holdings and spotlight names for each of the 16 themes. It screens both against price availability and liquidity as of the selected date, and adds up to three eligible names per deeper long tier from the fixed Codex-authored shortlist in `config/expanded_take_candidates.json`. Both versions use the same inverse-volatility engine, rebalancing schedule, and trading costs. The spotlight uses a position cap that permits its 95% target stock exposure. The original and expanded versions have the same archived spotlight comparator. Comparing the expanded return with the original-map return isolates this particular expansion under the same engine.

The earlier 14 April 2025 start has at least 26 weeks of price history for eligible additions and gives an 83-week evaluation. It reuses the recorded January selection and theme text and is a retrospective replay. The listings directory is a later snapshot, and this analysis cannot establish forward performance. No fresh Claude API responses are used. The recorded manuscript study remains separate from this exercise.
