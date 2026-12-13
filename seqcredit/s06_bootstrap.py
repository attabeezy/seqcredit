"""Step 8 of the plan: paired borrower bootstrap on locked test predictions.

1,000 resamples of test borrowers, seed 42, the same draws for every model (contract
evaluation.uncertainty); draws with a single class are skipped and counted. For models fit with
several seeds, each draw's metric is the mean over seeds. "Gap closed" is the share of the
distance from the base-rate predictor to the observable Bayes ceiling that a model covers:
  AUC: (AUC - 0.5) / (AUC_ceiling - 0.5)
  AP:  (AP - prevalence) / (AP_ceiling - prevalence)
  log loss: (LL_base - LL) / (LL_base - LL_ceiling), LL_base from the training default rate.
Writes metrics_main.csv and metrics_grid.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from common import CACHE, OUT, ev, load_main

B, SEED = 1000, 42


def point(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.array([average_precision_score(y, p), roc_auc_score(y, p), brier_score_loss(y, p),
                     log_loss(y, p, labels=[0, 1])])


def gaps(m, ceil, base_ll, prev):
    return np.array([(m[1] - .5) / (ceil[1] - .5), (m[0] - prev) / (ceil[0] - prev),
                     (base_ll - m[3]) / (base_ll - ceil[3])])


def boot_table(y, models: dict, train_rate: float, label: str):
    """models: name -> list of prediction arrays on the test set (one per seed)."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    keys = ["ap", "auc", "brier", "log_loss", "gap_auc", "gap_ap", "gap_log_loss"]
    draws = {k: [] for k in models}
    skipped = 0
    for _ in range(B + 1):  # draw 0 is the observed sample
        idx = np.arange(n) if not draws[next(iter(models))] else rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        prev = yb.mean()
        base_ll = log_loss(yb, np.full(len(yb), train_rate), labels=[0, 1])
        ceil = point(yb, models["ceiling"][0][idx])
        for k, ps in models.items():
            m = np.mean([point(yb, p[idx]) for p in ps], axis=0)
            draws[k].append(np.r_[m, gaps(m, ceil, base_ll, prev)])
    rows = []
    for k, arr in draws.items():
        arr = np.array(arr)
        obs, bs = arr[0], arr[1:]
        row = dict(setting=label, model=k, seeds=len(models[k]))
        for j, key in enumerate(keys):
            row[key] = obs[j]
            row[key + "_lo"], row[key + "_hi"] = np.quantile(bs[:, j], [.025, .975])
        rows.append(row)
    boot_table.last_draws = {k: np.array(v) for k, v in draws.items()}
    return rows, skipped


CONTRASTS = [("lr_aug", "lr_base"), ("lgb_aug", "lgb_base"), ("gru", "lgb_base"), ("gru", "lgb_aug"),
             ("gru", "lr_aug"), ("ceiling", "gru"), ("ceiling", "lgb_aug"), ("gru", "gru_ordershuffle")]


def contrast_rows(draws, label):
    keys = ["ap", "auc", "brier", "log_loss"]
    out = []
    for a, b in CONTRASTS:
        if a not in draws or b not in draws:
            continue
        d = draws[a][:, :4] - draws[b][:, :4]
        row = dict(setting=label, contrast=f"{a} - {b}")
        for j, k in enumerate(keys):
            row[k] = d[0, j]
            row[k + "_lo"], row[k + "_hi"] = np.quantile(d[1:, j], [.025, .975])
            row[k + "_share_draws_above_0"] = float((d[1:, j] > 0).mean())
        out.append(row)
    return out


def main_table():
    d = load_main()
    y = (d["labels"] == 2).astype(int)
    split = ev.partitions(d["ids"], d["labels"])
    t = split["test"]
    ce = np.load(CACHE / "ceilings_main.npz")
    P = CACHE / "preds_main"
    load = lambda name: np.load(P / f"{name}.npy")[t]
    seeds = lambda stem: [load(f"{stem}_s{s}") for s in range(5) if (P / f"{stem}_s{s}.npy").exists()]
    models = {"oracle": [ce["p_oracle"][t]], "ceiling": [ce["p_ceiling"][t]],
              "lr_base": [load("lr_base_unweighted")], "lr_aug": [load("lr_aug_unweighted")],
              "lgb_base": seeds("lgb_base_unweighted"), "lgb_aug": seeds("lgb_aug_unweighted"),
              "gru": seeds("gru_unweighted"),
              "lr_base_balanced": [load("lr_base_balanced")], "lr_aug_balanced": [load("lr_aug_balanced")],
              "lgb_base_balanced": [load("lgb_base_balanced_s0")], "lgb_aug_balanced": [load("lgb_aug_balanced_s0")],
              "lr_base_permuted": [load("lr_base_permuted")], "lgb_base_permuted": [load("lgb_base_permuted_s0")]}
    for extra in ["gru_balanced_s0", "gru_ordershuffle_s0", "gru_permuted_s0"]:
        if (P / f"{extra}.npy").exists():
            models[extra.replace("_s0", "")] = [load(extra)]
    models = {k: v for k, v in models.items() if v}
    rows, skipped = boot_table(y[t], models, y[split["train"]].mean(), "main")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics_main.csv", index=False)
    con = pd.DataFrame(contrast_rows(boot_table.last_draws, "main"))
    con.to_csv(OUT / "contrasts_main.csv", index=False)
    print(con[["contrast", "auc", "auc_lo", "auc_hi", "ap", "ap_lo", "ap_hi"]].round(4).to_string(index=False))
    print("main: skipped single-class draws", skipped)
    print(df[["model", "seeds", "ap", "auc", "auc_lo", "auc_hi", "gap_auc", "gap_ap", "brier", "log_loss"]]
          .round(4).to_string(index=False))


def grid_table():
    reg = json.loads((OUT / "metrics_grid_raw.json").read_text())
    rows = []
    for name, info in reg.items():
        f = np.load(CACHE / "preds_grid" / name / "preds.npz")
        y, t = f["y"], f["test"]
        split_train = np.setdiff1d(np.arange(len(y)), t)  # train rate proxy: non-test borrowers
        models = {k: [f[k][t]] for k in f.files if k not in ("y", "test")}
        r, skipped = boot_table(y[t], models, y[split_train].mean(), name)
        for row in r:
            row.update(beta=info["beta"], sigma=info["sigma"], prevalence=info["prevalence"],
                       skipped_draws=skipped)
        rows += r
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics_grid.csv", index=False)
    print(df.pivot_table(index=["beta", "sigma", "prevalence"], columns="model", values="auc").round(3).to_string())


if __name__ == "__main__":
    import sys
    {"main": main_table, "grid": grid_table}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
