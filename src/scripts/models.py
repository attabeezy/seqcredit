"""Model fitting shared by the main study and the sensitivity grid.

All fits use the repo's frozen partitions: 'fit' to train, 'early_stop' for early
stopping, 'validation' for the one tuned setting (logistic C), 'test' untouched.
Primary fits are unweighted; 'balanced' reproduces the contract's class-weight policy.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file

import time

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler

from common import ev, ols_level_slope

torch.set_num_threads(2)


def augmented_static(static: np.ndarray, sequences: list[np.ndarray]) -> np.ndarray:
    extra = np.array([ols_level_slope(q) for q in sequences])
    return np.column_stack([static, extra])


def scale(static: np.ndarray, fit: np.ndarray) -> np.ndarray:
    return StandardScaler().fit(static[fit]).transform(static)


def fit_logistic(X, y, split, weighted=False):
    best = None
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced" if weighted else None)
        m.fit(X[split["train"]], y[split["train"]])
        ap = average_precision_score(y[split["validation"]], m.predict_proba(X[split["validation"]])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, C, m)
    return best[2], dict(C=best[1], validation_ap=best[0])


LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_estimators=3000, verbose=-1, n_jobs=2)


def fit_lightgbm(X, y, split, seed=0, weighted=False):
    m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed, class_weight="balanced" if weighted else None)
    m.fit(X[split["fit"]], y[split["fit"]], eval_X=(X[split["early_stop"]],), eval_y=(y[split["early_stop"]],),
          eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, dict(best_iteration=int(m.best_iteration_))


class GRU(torch.nn.Module):
    def __init__(self, width: int, units: int = 64, base_rate: float = 0.04):
        super().__init__()
        self.gru = torch.nn.GRU(width, units, batch_first=True)
        self.out = torch.nn.Linear(units, 1)
        torch.nn.init.constant_(self.out.bias, float(np.log(base_rate / (1 - base_rate))))

    def forward(self, x, lengths):
        packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.out(h[-1]).squeeze(-1)


def _batches(transformed, idx, batch, rng=None):
    idx = np.asarray(idx)
    if rng is not None:
        idx = rng.permutation(idx)
        # bucket by length inside chunks of 20 batches to cut padding
        chunks = [idx[k:k + batch * 20] for k in range(0, len(idx), batch * 20)]
        idx = np.concatenate([c[np.argsort(transformed["lengths"][c])] for c in chunks])
        starts = rng.permutation(np.arange(0, len(idx), batch))
    else:
        idx = idx[np.argsort(transformed["lengths"][idx])]
        starts = np.arange(0, len(idx), batch)
    for s in starts:
        b = idx[s:s + batch]
        sb = ev.sequence_batch(transformed, b)
        yield b, torch.from_numpy(sb["sequence"]), torch.from_numpy(transformed["lengths"][b])


def predict_gru(model, transformed, idx, batch=256):
    model.eval()
    out = np.empty(len(idx))
    pos = {int(j): k for k, j in enumerate(idx)}
    with torch.no_grad():
        for b, x, L in _batches(transformed, idx, batch):
            p = torch.sigmoid(model(x, L)).numpy()
            for j, v in zip(b, p):
                out[pos[int(j)]] = v
    return out


def fit_gru(transformed, y, split, seed=0, weighted=False, cfg=None, log=print):
    cfg = cfg or {}
    units, lr, batch = cfg.get("gru_units", 64), cfg.get("gru_learning_rate", 5e-4), cfg.get("batch_size", 64)
    cap, patience, min_delta = cfg.get("epoch_cap", 20), 5, 1e-4
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit, stop = split["fit"], split["early_stop"]
    base = float(y[fit].mean())
    model = GRU(transformed["sequence"].shape[1], units, base)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_w = torch.tensor((1 - base) / base) if weighted else None
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    yt = torch.from_numpy(y.astype(np.float32))
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(cap):
        t0 = time.time()
        model.train()
        for b, x, L in _batches(transformed, fit, batch, rng):
            opt.zero_grad()
            loss = lossf(model(x, L), yt[b])
            loss.backward()
            opt.step()
        p = predict_gru(model, transformed, stop)
        val = log_loss(y[stop], np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])
        history.append(dict(epoch=epoch + 1, early_stop_log_loss=val, seconds=time.time() - t0))
        log(f"  GRU seed {seed} epoch {epoch + 1}: early-stop log loss {val:.5f} ({time.time() - t0:.0f} s)")
        if val < best - min_delta:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(history=history, best_early_stop_log_loss=best)


def shuffle_within_borrower(transformed: dict, seed: int = 0) -> dict:
    """Contract control: permute event order within each borrower (rows keep their values)."""
    rng = np.random.default_rng(seed)
    seq = transformed["sequence"].copy()
    o = transformed["offsets"]
    for a, b in zip(o[:-1], o[1:]):
        seq[a:b] = seq[a:b][rng.permutation(b - a)]
    return {**transformed, "sequence": seq}
