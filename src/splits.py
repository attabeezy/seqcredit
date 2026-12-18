"""Train/validation/test splits and label-budget subsampling."""
import numpy as np
from sklearn.model_selection import train_test_split

from config import SEED, SPLIT_FRACTIONS


def make_splits(app_id, flag, product, mode="random", seed=SEED):
    """Return {'train','val','test'} arrays of row positions.

    random : stratified on (flag, product), 60/20/20.
    time   : sort by app_id and cut 60/20/20 (train low IDs, test high IDs).
             Application ID order is used as a proxy for time. This has not
             been confirmed to be calendar time, so call it ID order in text.
    """
    n = len(app_id)
    tr, va, te = SPLIT_FRACTIONS
    idx = np.arange(n)
    if mode == "random":
        key = flag.astype(int) * 10 + product.astype(int)
        train, rest = train_test_split(idx, train_size=tr, stratify=key, random_state=seed)
        val, test = train_test_split(rest, test_size=te / (va + te), stratify=key[rest],
                                     random_state=seed)
    elif mode == "time":
        order = np.argsort(app_id, kind="stable")
        a, b = int(round(n * tr)), int(round(n * (tr + va)))
        train, val, test = order[:a], order[a:b], order[b:]
    else:
        raise ValueError(mode)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def draw_labelled(flag, train_idx, k_defaults, rng):
    """Subsample a labelled set with k_defaults defaults and non-defaults at the
    natural ratio of the training pool. Returns row positions."""
    y = flag[train_idx]
    pos, neg = train_idx[y == 1], train_idx[y == 0]
    k = min(k_defaults, len(pos))
    p = len(pos) / len(train_idx)
    n_neg = min(int(round(k * (1 - p) / p)), len(neg))
    chosen = np.concatenate([rng.choice(pos, k, replace=False),
                             rng.choice(neg, n_neg, replace=False)])
    rng.shuffle(chosen)
    return chosen
