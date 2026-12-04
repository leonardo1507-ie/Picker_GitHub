"""Write the exact agent prompts for every take and decision date to outputs/site/prompts.json.

The Picker app's regenerate view (#regenerate) sends these strings verbatim to
Claude and stores each answer; scripts/import_app_answers.py brings the answers
back into cache/recorded_demo.json with the prompt's SHA-256, so the pipeline
refuses to replay an answer if the prompt or the universe has changed since.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from picker.agent import build_prompt  # noqa: E402
from picker.data import load_market  # noqa: E402


def main():
    m = load_market()
    spec = json.loads((ROOT / "data" / "takes.json").read_text())
    out = {}
    for d in spec["as_of_dates"]:
        elig = m.eligible_universe(d)
        for t in spec["takes"]:
            out[f"{t['id']}|{d}"] = build_prompt(t, d, m.universe, elig)
    path = ROOT / "outputs" / "site" / "prompts.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {len(out)} prompts, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
