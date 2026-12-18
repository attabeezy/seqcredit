"""Print mean and spread of baseline results by split, model and label budget."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from config import RESULTS


def main():
    files = sorted(RESULTS.glob("baselines_*.csv"))
    if not files:
        raise SystemExit("No results yet. Run src/02_run_baselines.py first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    g = df.groupby(["split", "model", "budget_defaults"])
    out = g.agg(draws=("draw", "size"), auc=("auc", "mean"), auc_sd=("auc", "std"),
                ap=("ap", "mean"), brier=("brier", "mean"), ece=("ece", "mean"),
                mean_pred_over_rate=("mean_pred_over_rate", "mean")).round(4)
    pd.set_option("display.width", 200)
    print(out.to_string())
    out.to_csv(RESULTS / "baselines_summary.csv")
    print("wrote", RESULTS / "baselines_summary.csv")


if __name__ == "__main__":
    main()
