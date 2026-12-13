"""Step 7 of the plan: regenerate the sensitivity grid with the repo's own generate() and refit.

Settings: risk_beta in {0.5, 1.0, 1.5} x amount log_sigma in {0.5, 1.0, 1.5} at the archived
4.12% prevalence, plus 2% and 8% prevalence at beta 1.0, sigma 1.0 (contract sensitivity lists).
Seed 42 throughout, so z and the outcome uniforms are shared across settings (a paired design).
The beta 1.0 / sigma 1.0 / 4.12% cell is the main dataset; it is regenerated here too and checked.
Per setting: ceilings, logistic and LightGBM (seed 0) on base and augmented static features.
GRU (seed 0): only at beta 0.5 and 1.5 with sigma 1.0 and 4.12%.
Usage: python s05_grid.py [static|gru]. Writes metrics_grid_raw.json and .cache/preds_grid/.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import copy
import json
import sys
import time

import numpy as np

from common import (CACHE, OUT, contract, ev, expected_sigmoid, intercept_for, metrics, posterior_z,
                    save_json, suff_stats)
from models import augmented_static, fit_gru, fit_lightgbm, fit_logistic, predict_gru, scale

GRID = CACHE / "preds_grid"
GRID.mkdir(exist_ok=True)


def settings():
    base = contract()
    den = base["outcome"]["reference_denominator"]
    out = []
    for beta in [0.5, 1.0, 1.5]:
        for sigma in [0.5, 1.0, 1.5]:
            out.append(dict(beta=beta, sigma=sigma, prevalence=None))
    for prev in [0.02, 0.08]:
        out.append(dict(beta=1.0, sigma=1.0, prevalence=prev))
    for s in out:
        c = copy.deepcopy(base)
        c["history_process"]["risk_beta"] = s["beta"]
        c["background_events"]["amount_distribution"]["log_sigma"] = s["sigma"]
        if s["prevalence"] is not None:
            c["outcome"]["reference_counts"]["no_repayment"] = s["prevalence"] * den
        s["contract"] = c
        p = c["outcome"]["reference_counts"]["no_repayment"] / den
        s["name"] = f"beta{s['beta']}_sigma{s['sigma']}_prev{p:.4f}"
    return out


def generated(s):
    f = GRID / s["name"] / "data.npz"
    if f.exists():
        d = dict(np.load(f))
        d["sequences"] = [d["seq"][a:b] for a, b in zip(d["offsets"][:-1], d["offsets"][1:])]
        return d
    (GRID / s["name"]).mkdir(exist_ok=True)
    t0 = time.time()
    g = ev.generate(s["contract"], seed=42)
    lengths = np.array([len(q) for q in g["sequences"]])
    d = dict(ids=np.asarray(g["ids"], dtype="U"), labels=g["labels"], static=g["static"],
             seq=np.concatenate(g["sequences"]), offsets=np.r_[0, np.cumsum(lengths)])
    np.savez_compressed(f, **d)
    d["sequences"] = g["sequences"]
    print(f"generated {s['name']} in {time.time() - t0:.0f} s", flush=True)
    return d


def registry():
    f = OUT / "metrics_grid_raw.json"
    return json.loads(f.read_text()) if f.exists() else {}


def run_static():
    z = None
    for s in settings():
        reg = registry()
        c = s["contract"]
        d = generated(s)
        y = (d["labels"] == 2).astype(int)
        split = ev.partitions(d["ids"], d["labels"])
        t = split["test"]
        if z is None:
            from common import regenerate_latent
            z = regenerate_latent(len(y))
        a0, beta = intercept_for(c), s["beta"]
        stats = np.stack([suff_stats(q, c["background_events"]["amount_distribution"]["median_units"])
                          for q in d["sequences"]])
        m, v = posterior_z(stats, c)
        preds = {"oracle": 1 / (1 + np.exp(-(a0 + beta * z))), "ceiling": expected_sigmoid(a0, beta, m, v)}
        X = {"base": scale(d["static"], split["fit"]),
             "aug": scale(augmented_static(d["static"], d["sequences"]), split["fit"])}
        for fs in X:
            lr, _ = fit_logistic(X[fs], y, split)
            preds[f"lr_{fs}"] = lr.predict_proba(X[fs])[:, 1]
            gb, _ = fit_lightgbm(X[fs], y, split, 0)
            preds[f"lgb_{fs}"] = gb.predict_proba(X[fs])[:, 1]
        np.savez_compressed(GRID / s["name"] / "preds.npz", y=y, test=t, **preds)
        reg[s["name"]] = dict(beta=s["beta"], sigma=s["sigma"], prevalence=float(y.mean()),
                              test_defaults=int(y[t].sum()),
                              **{k: metrics(y[t], p[t]) for k, p in preds.items()})
        save_json(reg, OUT / "metrics_grid_raw.json")
        print(s["name"], {k: round(reg[s["name"]][k]["auc"], 3) for k in preds}, flush=True)


def run_gru():
    for s in settings():
        if not (s["sigma"] == 1.0 and s["prevalence"] is None and s["beta"] in (0.5, 1.5)):
            continue
        reg = registry()
        if "gru" in reg.get(s["name"], {}):
            continue
        d = generated(s)
        y = (d["labels"] == 2).astype(int)
        split = ev.partitions(d["ids"], d["labels"])
        tr = ev.preprocess(d, split)
        model, _ = fit_gru(tr, y, split, seed=0, cfg=s["contract"]["execution"])
        p = np.full(len(y), np.nan)
        p[split["test"]] = predict_gru(model, tr, split["test"])
        f = GRID / s["name"] / "preds.npz"
        old = dict(np.load(f))
        np.savez_compressed(f, **old, gru=p)
        reg[s["name"]]["gru"] = metrics(y[split["test"]], p[split["test"]])
        save_json(reg, OUT / "metrics_grid_raw.json")
        print(s["name"], "gru auc", round(reg[s["name"]]["gru"]["auc"], 3), flush=True)


if __name__ == "__main__":
    {"static": run_static, "gru": run_gru}[sys.argv[1] if len(sys.argv) > 1 else "static"]()
