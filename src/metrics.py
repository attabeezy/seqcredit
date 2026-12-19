"""Evaluation metrics: ranking, probability quality and calibration."""
import numpy as np
from scipy import sparse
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


def weighted_auc_brier(y, p, WT):
    """AUC and Brier score of one prediction vector under many row weightings.

    WT is (rows, replicates) float32, e.g. Poisson(1) bootstrap counts; a
    column of ones gives the ordinary AUC (ties count one half) and Brier
    score. Negative weights are summed, by one sparse product, only between
    the cut points set by the positive scores, so a thousand replicates on
    200,000 rows take well under a second.
    """
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=np.float64)
    neg = np.flatnonzero(~y)
    neg = neg[np.argsort(p[neg], kind="stable")]
    pos = np.flatnonzero(y)
    lo = np.searchsorted(p[neg], p[pos], "left")     # negatives scored below
    hi = np.searchsorted(p[neg], p[pos], "right")    # ... below or tied
    cuts = np.unique(np.r_[0, lo, hi, len(neg)])     # cum row k = weight below cuts[k]
    seg = np.searchsorted(cuts, np.arange(len(neg)), "right") - 1
    S = sparse.csr_matrix((np.ones(len(neg), np.float32), (seg, neg)), shape=(len(cuts), len(y)))
    cum = np.vstack([np.zeros((1, WT.shape[1])), np.cumsum(S @ WT, axis=0, dtype=np.float64)])
    below, upto = cum[np.searchsorted(cuts, lo)], cum[np.searchsorted(cuts, hi)]
    wp = WT[pos].astype(np.float64)
    auc = (wp * (below + 0.5 * (upto - below))).sum(0) / (wp.sum(0) * cum[-1])
    brier = (((p - y) ** 2).astype(np.float32) @ WT) / WT.sum(0, dtype=np.float64)
    return auc, brier
