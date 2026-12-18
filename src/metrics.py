"""Evaluation metrics: ranking, probability quality and calibration."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ece_equal_mass(y, p, bins=10):
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    y, p = y[order], p[order]
    total = 0.0
    for chunk in np.array_split(np.arange(len(p)), bins):
        if len(chunk):
            total += len(chunk) * abs(y[chunk].mean() - p[chunk].mean())
    return total / len(p)


def evaluate(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "logloss": log_loss(y, p),
        "ece": ece_equal_mass(y, p),
        # calibration in the large: mean predicted risk over observed rate (1.0 is ideal)
        "mean_pred_over_rate": float(p.mean() / y.mean()),
    }


def paired_bootstrap_auc_diff(y, p_a, p_b, n_boot=1000, seed=0):
    """Bootstrap the AUC difference (a minus b) on the same test rows."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    d = np.array(diffs)
    return float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
