"""Compare regenerated manuscript inputs with the frozen reference CSVs."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = (
    "error_analysis.csv", "expanded_take_results.csv", "hot_spotlight.csv", "metrics_by_take.csv", "paired_tests.csv",
    "pooled_performance.csv", "robustness_construction.csv", "robustness_costs.csv", "robustness_regimes.csv",
    "vol_forecast_accuracy.csv",
)


def verify(outputs=ROOT / "outputs"):
    for name in TABLES:
        path = ROOT / "reference" / name
        with path.open(newline="") as expected, (outputs / name).open(newline="") as generated:
            ref, actual = list(csv.reader(expected)), list(csv.reader(generated))
        if not ref or len(actual) != len(ref) or ref[0] != actual[0]:
            raise AssertionError(f"{path.name}: row count or header differs")
        for line, (want, got) in enumerate(zip(ref[1:], actual[1:]), start=2):
            if len(want) != len(got):
                raise AssertionError(f"{path.name}:{line}: column count differs")
            for i, (a, b) in enumerate(zip(want, got)):
                if a == b:
                    continue
                try:
                    close = math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)
                except ValueError:
                    close = False
                if not close:
                    raise AssertionError(f"{path.name}:{line} {ref[0][i]}: expected {a!r}, got {b!r}")
        print(f"PASS {path.name} ({len(ref)-1} rows)")


if __name__ == "__main__":
    verify()
    print("All manuscript reference tables match.")
