"""Step 3: fit logistic regression, LightGBM and GRU on the main dataset, with controls.

Usage: python s03_models.py static   (logistic + LightGBM, base and augmented features)
       python s03_models.py gru      (GRU seeds 0-4, balanced, order-shuffle and label-permutation controls)
Predictions for validation and test borrowers go to .cache/preds_main/<run>.npy (NaN elsewhere);
fitted models to .cache/models_main/. Point metrics land in metrics_main_raw.json; intervals come in step 8.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import json
import sys
import time

import numpy as np
import torch

from common import CACHE, OUT, contract, ev, load_main, metrics, save_json, static_names
from models import (augmented_static, fit_gru, fit_lightgbm, fit_logistic, predict_gru, scale,
                    shuffle_within_borrower)

PRED = CACHE / "preds_main"
MOD = CACHE / "models_main"
PRED.mkdir(exist_ok=True)
MOD.mkdir(exist_ok=True)
SEEDS = range(5)


def setup():
    c = contract()
    d = load_main()
    y = (d["labels"] == 2).astype(int)
    split = ev.partitions(d["ids"], d["labels"])
    return c, d, y, split


def store(name, p_all, y, split, info, registry):
    np.save(PRED / f"{name}.npy", p_all)
    t = split["test"]
    registry[name] = dict(test=metrics(y[t], p_all[t]), **info)
    print(name, {k: round(v, 4) for k, v in registry[name]["test"].items()}, flush=True)


def registry_load():
    f = OUT / "metrics_main_raw.json"
    return json.loads(f.read_text()) if f.exists() else {}


def run_static():
    c, d, y, split = setup()
    reg = registry_load()
    sets = {"base": d["static"], "aug": augmented_static(d["static"], d["sequences"])}
    names = {"base": static_names(c), "aug": static_names(c) + ["ols_level", "ols_slope"]}
    save_json(names, OUT / "static_feature_names.json")
    rng = np.random.default_rng(42)
    y_perm = y.copy()
    y_perm[split["train"]] = rng.permutation(y[split["train"]])
    for fs, raw in sets.items():
        X = scale(raw, split["fit"])
        np.save(CACHE / f"X_{fs}.npy", X)
        for weighted in (False, True):
            m, info = fit_logistic(X, y, split, weighted)
            tag = f"lr_{fs}_{'balanced' if weighted else 'unweighted'}"
            store(tag, m.predict_proba(X)[:, 1], y, split, info, reg)
            if not weighted:
                np.save(MOD / f"{tag}_coef.npy", m.coef_.ravel())
        for seed in SEEDS:
            m, info = fit_lightgbm(X, y, split, seed)
            tag = f"lgb_{fs}_unweighted_s{seed}"
            m.booster_.save_model(str(MOD / f"{tag}.txt"))
            store(tag, m.predict_proba(X)[:, 1], y, split, info, reg)
        m, info = fit_lightgbm(X, y, split, 0, weighted=True)
        store(f"lgb_{fs}_balanced_s0", m.predict_proba(X)[:, 1], y, split, info, reg)
        # control: labels permuted within training borrowers
        m, info = fit_logistic(X, y_perm, split)
        store(f"lr_{fs}_permuted", m.predict_proba(X)[:, 1], y, split, info, reg)
        m, info = fit_lightgbm(X, y_perm, split, 0)
        store(f"lgb_{fs}_permuted_s0", m.predict_proba(X)[:, 1], y, split, info, reg)
    save_json(reg, OUT / "metrics_main_raw.json")


def run_gru(which: str):
    c, d, y, split = setup()
    tr = ev.preprocess(d, split)
    cfg = c["execution"]
    rng = np.random.default_rng(42)
    y_perm = y.copy()
    y_perm[split["train"]] = rng.permutation(y[split["train"]])
    eval_idx = np.r_[split["validation"], split["test"]]
    jobs = {
        "seeds": [(f"gru_unweighted_s{s}", dict(seed=s), tr, y) for s in SEEDS],
        "controls": [("gru_balanced_s0", dict(seed=0, weighted=True), tr, y),
                     ("gru_ordershuffle_s0", dict(seed=0), shuffle_within_borrower(tr, 0), y),
                     ("gru_permuted_s0", dict(seed=0), tr, y_perm)],
    }[which]
    for tag, kw, data, labels in jobs:
        reg = registry_load()
        if tag in reg:
            print("skip (done)", tag)
            continue
        t0 = time.time()
        model, info = fit_gru(data, labels, split, cfg=cfg, **kw)
        torch.save(model.state_dict(), MOD / f"{tag}.pt")
        p = np.full(len(y), np.nan)
        p[eval_idx] = predict_gru(model, data, eval_idx)
        info["seconds"] = time.time() - t0
        store(tag, p, y, split, info, reg)
        save_json(reg, OUT / "metrics_main_raw.json")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "static"
    if part == "static":
        run_static()
    else:
        run_gru(part)
