"""Reproduce the capstone from frozen inputs without API credentials."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPANSION_INPUTS = {
    "data/expanded_us.json.gz": "5482e6bd86b81901cbce7e33966657802a9b3a046611f9b7e4140bd0e092cdf4",
    "config/expanded_take_candidates.json": "3c0738b06660713a86dee9ae252b3855fca4ee5ba3e9cc7f533b1065fb0a06c0",
}


def main():
    for path, expected in EXPANSION_INPUTS.items():
        digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"{path}: snapshot checksum differs")
        print(f"{path}: checksum OK", flush=True)

    env = {**os.environ, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    commands = [
        ("fetch_data.py",),
        ("-m", "pytest", "-q"),
        ("scripts/run_expanded_takes.py",),
        ("run_all.py", "--provider", "recorded"),
        ("verify_manuscript.py",),
        ("manuscript/build_manuscript.py",),
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)

    print("Reproduction complete. See outputs/ for tables, figures, the manuscript body, and the HTML app.")


if __name__ == "__main__":
    main()
