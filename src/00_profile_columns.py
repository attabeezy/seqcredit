"""Download shard 0, check the column order, and record category frequencies.

Writes config/columns.json, which the feature builder uses so that every shard
produces the same feature columns. Run once.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from config import CI, CONFIG, COLS
from shards import download_shard, iter_chunks, list_shards

CATEGORICAL = ["currency", "operation_kind", "card_type", "operation_type",
               "operation_type_group", "ecommerce_flag", "payment_system",
               "income_flag", "mcc", "country", "city", "mcc_category",
               "day_of_week", "weekofyear"]
N_BATCHES = 3


def main():
    first = list_shards()[0]
    path = download_shard(first)
    xs, counts_all, app_ids = [], [], []
    for i, (meta, X, counts) in enumerate(iter_chunks(path)):
        xs.append(X); counts_all.append(counts); app_ids.append(meta["app_id"])
        if i + 1 >= N_BATCHES:
            break
    X = np.vstack(xs); counts = np.concatenate(counts_all); app_ids = np.concatenate(app_ids)
    hist = np.repeat(np.arange(len(counts)), counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    print(f"profiled {len(counts)} histories, {len(X)} transactions from {first}")

    checks = {}
    checks["app_id column matches history id"] = bool(
        (X[:, CI["app_id"]] == app_ids[hist]).all())
    checks["hour in 0..23"] = bool(((X[:, CI["hour"]] >= 0) & (X[:, CI["hour"]] <= 23)).all())
    dow = X[:, CI["day_of_week"]]
    checks["day_of_week has 7 distinct values within 0..7"] = bool(
        len(np.unique(dow)) == 7 and dow.min() >= 0 and dow.max() <= 7)
    woy = X[:, CI["weekofyear"]]
    checks["weekofyear within 0..53"] = bool(woy.min() >= 0 and woy.max() <= 53)
    tn = X[:, CI["transaction_number"]]
    checks["transaction_number starts at 1"] = bool((tn[starts] == 1).all())
    same = hist[1:] == hist[:-1]
    checks["transaction_number counts up by 1"] = bool((np.diff(tn)[same] == 1).all())
    checks["hour_diff is -1 on first transaction"] = bool(
        (X[starts, CI["hour_diff"]] == -1).all())
    d = X[:, CI["days_before"]]
    checks["days_before non-increasing within history"] = bool((np.diff(d)[same] <= 0).all())
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    if not all(checks.values()):
        print("Column order does not match the card. Do not trust features until this is resolved.")
        sys.exit(1)

    prof = {"source_shard": first, "n_histories": int(len(counts)), "columns": COLS,
            "categorical": {}, "numeric": {}}
    for name in CATEGORICAL:
        vals = X[:, CI[name]].astype(np.int64)
        c = Counter(vals.tolist())
        top = c.most_common(15)
        prof["categorical"][name] = {
            "n_unique": len(c), "min": int(vals.min()), "max": int(vals.max()),
            "top": [[int(v), int(n)] for v, n in top]}
        print(f"{name:22s} unique={len(c):5d} min={vals.min()} max={vals.max()} "
              f"top3={top[:3]}")
    for name in ["amnt", "days_before", "hour_diff"]:
        v = X[:, CI[name]]
        q = np.quantile(v, [0, .01, .5, .99, 1]).tolist()
        prof["numeric"][name] = {"quantiles_0_1_50_99_100": q}
        print(f"{name:22s} quantiles(0,1,50,99,100%)={np.round(q, 3).tolist()}")

    CONFIG.mkdir(parents=True, exist_ok=True)
    (CONFIG / "columns.json").write_text(json.dumps(prof, indent=1))
    print("wrote", CONFIG / "columns.json")


if __name__ == "__main__":
    main()
