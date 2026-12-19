"""Download every shard and save compact transaction sequences for the encoder.

Each history keeps its most recent MAX_LEN transactions (the tail of the list;
the log reports how often days_before falls along the list, which is what
"most recent last" assumes). Per shard this writes data/sequences/<shard>.npz:

    app_id, product, flag : one value per history, in shard order (the same
                            order as data/features, so splits line up)
    lengths               : transactions kept per history
    cats                  : int16 (total, len(SEQ_CAT)), codes >= 1, 0 = padding
    nums                  : float16 (total, len(SEQ_NUM)), raw values

Resumable: shards whose output exists are skipped.

    python src/05_build_sequences.py                # all shards
    python src/05_build_sequences.py --max-shards 1 # quick test
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from config import CI, SEQUENCES
from shards import download_shard, iter_chunks, list_shards

MAX_LEN = 512
SEQ_CAT = ["currency", "operation_kind", "card_type", "operation_type",
           "operation_type_group", "ecommerce_flag", "payment_system", "income_flag",
           "mcc", "country", "city", "mcc_category", "day_of_week", "weekofyear", "hour"]
SEQ_NUM = ["amnt", "days_before", "hour_diff"]
SHIFT = {"hour": 1}          # hour starts at 0; shift so 0 stays free for padding


def truncate(X, counts, max_len):
    """Keep the last max_len rows of every history in the stacked array X."""
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    pos = np.arange(len(X)) - np.repeat(starts, counts)
    keep = pos >= np.repeat(np.maximum(counts - max_len, 0), counts)
    return X[keep], np.minimum(counts, max_len)


def encode(X):
    cats = np.empty((len(X), len(SEQ_CAT)), dtype=np.int16)
    for j, name in enumerate(SEQ_CAT):
        v = X[:, CI[name]] + SHIFT.get(name, 0)
        if v.min() < 1 or v.max() > np.iinfo(np.int16).max or not np.all(v == np.round(v)):
            raise ValueError(f"{name}: codes outside 1..int16 or not integer")
        cats[:, j] = v
    nums = np.clip(X[:, [CI[n] for n in SEQ_NUM]], -6e4, 6e4).astype(np.float16)
    return cats, nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--keep-raw", action="store_true", help="keep downloaded shards")
    args = ap.parse_args()

    SEQUENCES.mkdir(parents=True, exist_ok=True)
    shards = list_shards()[: args.max_shards]
    t0 = time.time()
    for i, name in enumerate(shards):
        out = SEQUENCES / name.replace(".parquet", ".npz")
        if out.exists():
            continue
        path = download_shard(name)
        parts = {k: [] for k in ("app_id", "product", "flag", "lengths", "cats", "nums")}
        n_hist = n_recent_last = n_cut = 0
        for meta, X, counts in iter_chunks(path):
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            days = X[:, CI["days_before"]]
            n_recent_last += int((days[starts + counts - 1] <= days[starts]).sum())
            n_hist += len(counts)
            n_cut += int((counts > args.max_len).sum())
            Xt, lengths = truncate(X, counts, args.max_len)
            cats, nums = encode(Xt)
            for k, v in (("app_id", meta["app_id"]), ("product", meta["product"]),
                         ("flag", meta["flag"]), ("lengths", lengths),
                         ("cats", cats), ("nums", nums)):
                parts[k].append(v)
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        arrays["lengths"] = arrays["lengths"].astype(np.int32)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.rename(out)
        if not args.keep_raw:
            path.unlink()
        print(f"[{i + 1}/{len(shards)}] {name}: {n_hist} histories, {len(arrays['cats'])} "
              f"transactions kept, {n_cut} truncated, last no older than first in "
              f"{n_recent_last / n_hist:.4f}, {time.time() - t0:.0f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
