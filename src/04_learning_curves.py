"""Read the baseline learning curves: plot, paired model gaps, saturation fit.

Inputs are results/baselines_<split>.csv. Outputs, all in results/:
  learning_curves.png   AUC, AP and mean predicted over observed rate by budget
  baselines_paired.csv  LightGBM minus logistic regression on the same labelled
                        draw, per split and budget (spread is across draws only;
                        test-set sampling error is not included, as test
                        predictions are not saved)
  ceiling_fit.csv       fit of AUC = a - b * budget^-c to the budget means;
                        a is the fitted ceiling, a rough extrapolation

    python src/04_learning_curves.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS

SPLITS = {"random": "random split", "time": "ID-order split"}
MODELS = {"lgbm": ("LightGBM", "#1f5fa8"), "logreg": ("logistic regression", "#c2571a")}
PANELS = [("auc", "AUC"), ("ap", "average precision"),
          ("mean_pred_over_rate", "mean predicted / observed rate")]


def load():
    df = pd.concat([pd.read_csv(RESULTS / f"baselines_{s}.csv") for s in SPLITS],
                   ignore_index=True)
    return df[df.model.isin(MODELS)]       # the step 2 curves cover these two models


def plot(df):
    fig, axes = plt.subplots(len(SPLITS), len(PANELS), figsize=(13, 7.5), sharex=True)
    for r, (split, split_name) in enumerate(SPLITS.items()):
        for c, (metric, label) in enumerate(PANELS):
            ax = axes[r, c]
            for model, (name, colour) in MODELS.items():
                d = df[(df.split == split) & (df.model == model)]
                g = d.groupby("budget_defaults")[metric]
                m, s = g.mean(), g.std().fillna(0)
                ax.scatter(d.budget_defaults, d[metric], s=6, color=colour, alpha=0.25)
                ax.plot(m.index, m.values, "-o", ms=3, color=colour, label=name)
                ax.fill_between(m.index, m - s, m + s, color=colour, alpha=0.12)
            if metric == "mean_pred_over_rate":
                ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_title(f"{label}, {split_name}", fontsize=10)
            if r == len(SPLITS) - 1:
                ax.set_xlabel("labelled defaults")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Baseline learning curves (dots: draws; line: mean; band: one sd across draws)",
                 fontsize=11)
    fig.tight_layout()
    out = RESULTS / "learning_curves.png"
    fig.savefig(out, dpi=130)
    return out


def paired(df):
    key = ["split", "budget_defaults", "draw"]
    w = df.pivot_table(index=key, columns="model", values=["auc", "ap", "brier"]).reset_index()
    rows = []
    for (split, b), g in w.groupby(["split", "budget_defaults"]):
        row = {"split": split, "budget_defaults": b, "draws": len(g)}
        for m in ("auc", "ap", "brier"):
            d = g[(m, "lgbm")] - g[(m, "logreg")]
            row[f"{m}_diff"] = d.mean()
            row[f"{m}_diff_sd"] = d.std() if len(d) > 1 else np.nan
        row["lgbm_auc_wins"] = int((g[("auc", "lgbm")] > g[("auc", "logreg")]).sum())
        rows.append(row)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / "baselines_paired.csv", index=False)
    return out


def fit_ceiling(n, y):
    """Least squares for y = a - b * n^-c over a grid of c."""
    best = None
    for c in np.linspace(0.05, 1.5, 291):
        A = np.column_stack([np.ones_like(n), -n ** -c])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        rmse = float(np.sqrt(np.mean((A @ [a, b] - y) ** 2)))
        if best is None or rmse < best[3]:
            best = (a, b, c, rmse)
    return best


def ceiling(df):
    rows = []
    for (split, model), d in df.groupby(["split", "model"]):
        m = d.groupby("budget_defaults").auc.mean()
        n, y = m.index.to_numpy(float), m.to_numpy()
        a, b, c, rmse = fit_ceiling(n, y)
        top = n.max()
        rows.append({"split": split, "model": model, "ceiling_a": a, "b": b, "c": c,
                     "fit_rmse": rmse, "auc_top_budget": y[-1],
                     "fit_gain_to_ceiling": a - (a - b * top ** -c),
                     "fit_gain_next_doubling": b * (top ** -c - (2 * top) ** -c),
                     "observed_gain_last_step": y[-1] - y[-2]})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / "ceiling_fit.csv", index=False)
    return out


def main():
    df = load()
    pd.set_option("display.width", 200)
    print("wrote", plot(df))
    print(paired(df).to_string(index=False))
    print(ceiling(df).to_string(index=False))


if __name__ == "__main__":
    main()
