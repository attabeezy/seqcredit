"""Mean and spread of every grid result by features, labels, split, model and budget.

Reads each results/*.csv written by src/02_run_baselines.py (baselines,
encoder embeddings, permutation controls) and writes results/grid_summary.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from config import RESULTS

KEYS = ["features", "labels", "split", "model", "budget_defaults"]


def main():
    frames = []
    for f in sorted(RESULTS.glob("*.csv")):
        df = pd.read_csv(f)
        if not {"budget_defaults", "draw", "auc"} <= set(df.columns):
            continue
        # files written before the features and labels columns existed
        df["features"] = df.get("features", "baselines")
        df["labels"] = df.get("labels", "true")
        frames.append(df)
    if not frames:
        raise SystemExit("No results yet. Run src/02_run_baselines.py first.")
    df = pd.concat(frames, ignore_index=True)
    out = df.groupby(KEYS).agg(
        draws=("draw", "size"), auc=("auc", "mean"), auc_sd=("auc", "std"),
        ap=("ap", "mean"), brier=("brier", "mean"), ece=("ece", "mean"),
        mean_pred_over_rate=("mean_pred_over_rate", "mean")).round(4)
    pd.set_option("display.width", 200)
    print(out.to_string())
    out.to_csv(RESULTS / "grid_summary.csv")
    print("wrote", RESULTS / "grid_summary.csv")


if __name__ == "__main__":
    main()
