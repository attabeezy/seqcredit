"""Step 6 of the plan: score explanations against the generator's known signal and nulls.

Methods on the test set:
  logistic: |standardized coefficient|; permutation importance (AP drop, 20 repeats)
  LightGBM: mean |TreeSHAP| (booster pred_contrib); permutation importance (AP drop, 20 repeats); seeds 0-4
  GRU: integrated gradients per input channel (zero baseline in scaled space, 32 steps) on all test
       defaults plus 790 other test borrowers; channel mean-ablation (AP drop); seeds 0-4
Each value is turned into a share of that model's total attribution, and each feature is tagged
amount_signal, precision_proxy or pure_null (common.feature_group).
Usage: python s04_explain.py static | gru     Writes attribution_<part>.csv; s06 joins them.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from common import CACHE, OUT, contract, ev, feature_group, load_main
from models import GRU, predict_gru

MOD = CACHE / "models_main"
SEQ_NAMES = None


def perm_importance(predict, X, y, rng, repeats=20):
    base = average_precision_score(y, predict(X))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - average_precision_score(y, predict(Xp)))
        out[j] = np.mean(drops)
    return out


def rows(model, fs, seed, method, names, values):
    v = np.asarray(values, dtype=float)
    pos = np.clip(v, 0, None)  # a negative AP drop means the feature did not help
    share = pos / pos.sum() if pos.sum() > 0 else np.zeros_like(pos)
    return [dict(model=model, features=fs, seed=seed, method=method, feature=n, group=feature_group(n),
                 value=float(x), share=float(s)) for n, x, s in zip(names, v, share)]


def run_static():
    import json
    c = contract()
    d = load_main()
    y = (d["labels"] == 2).astype(int)
    split = ev.partitions(d["ids"], d["labels"])
    t = split["test"]
    names = json.loads((OUT / "static_feature_names.json").read_text())
    out = []
    for fs in ["base", "aug"]:
        X = np.load(CACHE / f"X_{fs}.npy")
        coef = np.load(MOD / f"lr_{fs}_unweighted_coef.npy")
        out += rows("logistic", fs, 0, "abs_coefficient", names[fs], np.abs(coef))
        from models import fit_logistic
        m, _ = fit_logistic(X, y, split)
        rng = np.random.default_rng(42)
        out += rows("logistic", fs, 0, "permutation_ap", names[fs],
                    perm_importance(lambda Z: m.predict_proba(Z)[:, 1], X[t], y[t], rng))
        for seed in range(5):
            b = lgb.Booster(model_file=str(MOD / f"lgb_{fs}_unweighted_s{seed}.txt"))
            contrib = b.predict(X[t], pred_contrib=True)[:, :-1]
            out += rows("lightgbm", fs, seed, "tree_shap", names[fs], np.abs(contrib).mean(axis=0))
            rng = np.random.default_rng(42 + seed)
            out += rows("lightgbm", fs, seed, "permutation_ap", names[fs],
                        perm_importance(lambda Z: b.predict(Z), X[t], y[t], rng))
            print(fs, "lightgbm seed", seed, "done", flush=True)
        # Reference: the same methods on models fit to permuted labels, where every
        # attribution is spurious; shows the share a method gives nulls with no signal at all.
        from models import fit_lightgbm
        rng = np.random.default_rng(42)
        y_perm = y.copy()
        y_perm[split["train"]] = rng.permutation(y[split["train"]])
        m, _ = fit_logistic(X, y_perm, split)
        out += rows("logistic_permuted_labels", fs, 0, "abs_coefficient", names[fs], np.abs(m.coef_.ravel()))
        gb, _ = fit_lightgbm(X, y_perm, split, 0)
        contrib = gb.booster_.predict(X[t], pred_contrib=True)[:, :-1]
        out += rows("lightgbm_permuted_labels", fs, 0, "tree_shap", names[fs], np.abs(contrib).mean(axis=0))
    pd.DataFrame(out).to_csv(OUT / "attribution_static.csv", index=False)


def integrated_gradients(model, x, lengths, steps=32):
    model.train()  # cuDNN-free CPU GRU needs train mode for backward through packed sequences
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xs = (x * k / steps).requires_grad_(True)
        out = model(xs, lengths).sum()
        g, = torch.autograd.grad(out, xs)
        total += g
    mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).float()[..., None]
    return (x * total / steps * mask)  # (batch, time, channel)


def run_gru():
    c = contract()
    names = c["features"]["sequence"]
    d = load_main()
    y = (d["labels"] == 2).astype(int)
    split = ev.partitions(d["ids"], d["labels"])
    tr = ev.preprocess(d, split)
    t = split["test"]
    rng = np.random.default_rng(42)
    pos, neg = t[y[t] == 1], t[y[t] == 0]
    sub = np.r_[pos, rng.choice(neg, 790, replace=False)]
    out = []
    for seed in range(5):
        model = GRU(len(names), c["execution"]["gru_units"])
        model.load_state_dict(torch.load(MOD / f"gru_unweighted_s{seed}.pt"))
        ig = np.zeros(len(names))
        for k in range(0, len(sub), 64):
            b = sub[k:k + 64]
            sb = ev.sequence_batch(tr, b)
            a = integrated_gradients(model, torch.from_numpy(sb["sequence"]), torch.from_numpy(tr["lengths"][b]))
            ig += a.abs().sum(dim=1).sum(dim=0).detach().numpy()
        out += rows("gru", "sequence", seed, "integrated_gradients", names, ig / len(sub))
        base = average_precision_score(y[t], predict_gru(model, tr, t))
        drops = []
        for j in range(len(names)):
            ab = {**tr, "sequence": tr["sequence"].copy()}
            fit_rows = np.concatenate([np.arange(tr["offsets"][i], tr["offsets"][i + 1]) for i in split["fit"]])
            ab["sequence"][:, j] = tr["sequence"][fit_rows, j].mean()
            drops.append(base - average_precision_score(y[t], predict_gru(model, ab, t)))
        out += rows("gru", "sequence", seed, "mean_ablation_ap", names, drops)
        print("gru seed", seed, "done", flush=True)
    pd.DataFrame(out).to_csv(OUT / "attribution_gru.csv", index=False)


if __name__ == "__main__":
    {"static": run_static, "gru": run_gru}[sys.argv[1] if len(sys.argv) > 1 else "static"]()
