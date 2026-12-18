"""Per-history features for the strong conventional baseline.

The features are meant to be a serious attempt at the tabular side of the
comparison: counts and amount summaries, category mixes, diversity, time gaps,
and recency windows with trend ratios. Telecel taught us that a single trend
feature can beat crude aggregates by a wide margin, so recency and trend are
included on purpose. Extend this file rather than weakening it.

Values in the data are 1-indexed categorical codes. days_before counts days
back from the application date (1 = most recent), so small values are recent.
"""
import json

import numpy as np
import pandas as pd

from config import CI, CONFIG

# (column, how many of the most frequent codes get their own share feature)
SHARE_SPEC = [
    ("currency", 4), ("operation_kind", 7), ("operation_type_group", 3),
    ("ecommerce_flag", 3), ("payment_system", 6), ("income_flag", 3),
    ("operation_type", 8), ("mcc_category", 12), ("mcc", 12), ("country", 5),
    ("day_of_week", 7),
]
UNIQUE_COLS = ["mcc", "mcc_category", "country", "city", "card_type", "operation_type"]
ENTROPY_COLS = ["mcc", "mcc_category"]
WINDOWS = [(1, 30), (31, 90), (91, 180), (181, 360)]   # in days_before


def load_spec():
    return json.loads((CONFIG / "columns.json").read_text())


def _seg_sum(x, hist, n):
    return np.bincount(hist, weights=x, minlength=n)


def build_features(meta, X, counts, spec):
    n = len(counts)
    hist = np.repeat(np.arange(n), counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    cnt = counts.astype(np.float64)
    f = {}

    f["n_txn"] = cnt
    f["log_n_txn"] = np.log(cnt)

    amnt = X[:, CI["amnt"]]
    s = np.add.reduceat(amnt, starts)
    s2 = np.add.reduceat(amnt * amnt, starts)
    mean = s / cnt
    f["amnt_sum"] = s
    f["amnt_mean"] = mean
    f["amnt_std"] = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0))
    f["amnt_min"] = np.minimum.reduceat(amnt, starts)
    f["amnt_max"] = np.maximum.reduceat(amnt, starts)

    days = X[:, CI["days_before"]]
    f["days_since_last"] = np.minimum.reduceat(days, starts)
    f["days_since_first"] = np.maximum.reduceat(days, starts)
    f["span_days"] = f["days_since_first"] - f["days_since_last"]
    f["txn_per_day"] = cnt / np.maximum(f["span_days"] + 1, 1)

    # Recency windows: counts, amount sums and amount means per window.
    wc = []
    for lo, hi in WINDOWS:
        m = (days >= lo) & (days <= hi)
        c = _seg_sum(m.astype(np.float64), hist, n)
        a = _seg_sum(amnt * m, hist, n)
        tag = f"w{lo}_{hi}"
        f[f"cnt_{tag}"] = c
        f[f"amnt_sum_{tag}"] = a
        f[f"amnt_mean_{tag}"] = np.where(c > 0, a / np.maximum(c, 1), np.nan)
        f[f"share_cnt_{tag}"] = c / cnt
        wc.append(c)
    # Trend: recent daily rate against the previous period's daily rate.
    f["trend_30_vs_60"] = np.log1p(wc[0] / 30) - np.log1p(wc[1] / 60)
    f["trend_90_vs_180"] = np.log1p((wc[0] + wc[1]) / 90) - np.log1p((wc[2] + wc[3]) / 270)
    f["trend_amnt_30_vs_rest"] = f["amnt_mean_w1_30"] - mean

    # Gaps between transactions (hour_diff is -1 for the first transaction).
    hd = X[:, CI["hour_diff"]]
    valid = hd >= 0
    nv = np.maximum(_seg_sum(valid.astype(np.float64), hist, n), 1)
    f["gap_mean_h"] = _seg_sum(np.where(valid, hd, 0), hist, n) / nv
    f["gap_mean_log_h"] = _seg_sum(np.where(valid, np.log1p(np.maximum(hd, 0)), 0), hist, n) / nv
    f["gap_share_le1h"] = _seg_sum((valid & (hd <= 1)).astype(np.float64), hist, n) / nv
    f["gap_share_ge168h"] = _seg_sum((valid & (hd >= 168)).astype(np.float64), hist, n) / nv
    gm = f["gap_mean_h"]
    g2 = _seg_sum(np.where(valid, hd ** 2, 0), hist, n) / nv
    f["gap_std_h"] = np.sqrt(np.maximum(g2 - gm ** 2, 0))

    # Hour of day buckets.
    hour = X[:, CI["hour"]]
    for name, lo, hi in [("night", 0, 5), ("morning", 6, 11), ("afternoon", 12, 17), ("evening", 18, 23)]:
        f[f"share_hour_{name}"] = _seg_sum(((hour >= lo) & (hour <= hi)).astype(np.float64), hist, n) / cnt

    # Category shares for the most frequent codes (fixed list from columns.json).
    for col, k in SHARE_SPEC:
        v = X[:, CI[col]]
        for code, _ in spec["categorical"][col]["top"][:k]:
            f[f"share_{col}_{code}"] = _seg_sum((v == code).astype(np.float64), hist, n) / cnt

    # Diversity: unique counts, entropy and top share.
    for col in UNIQUE_COLS:
        v = X[:, CI[col]].astype(np.int64)
        M = int(v.max()) + 1
        u = np.unique(hist * M + v)
        f[f"n_unique_{col}"] = np.bincount(u // M, minlength=n).astype(np.float64)
    for col in ENTROPY_COLS:
        v = X[:, CI[col]].astype(np.int64)
        M = int(v.max()) + 1
        u, c = np.unique(hist * M + v, return_counts=True)
        h = u // M
        p = c / cnt[h]
        f[f"entropy_{col}"] = -np.bincount(h, weights=p * np.log(p), minlength=n)
        gstarts = np.searchsorted(h, np.arange(n))
        f[f"top_share_{col}"] = np.maximum.reduceat(p, gstarts)

    df = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})
    df.insert(0, "product", meta["product"].astype(np.int8))
    df.insert(0, "flag", meta["flag"].astype(np.int8))
    df.insert(0, "app_id", meta["app_id"].astype(np.int64))
    return df
