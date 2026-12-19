"""Listing, downloading and streaming the Alfa parquet shards."""
import json
import os
import shutil
import urllib.request

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from config import HF_BASE, HF_TREE, RAW_CACHE, COLS

NCOL = len(COLS)


def _open(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    return urllib.request.urlopen(req, timeout=timeout)


def list_shards():
    if os.environ.get("SEQCREDIT_LOCAL_SHARDS"):   # tests: use shards already in RAW_CACHE
        return sorted(p.name for p in RAW_CACHE.glob("*.parquet"))
    with _open(HF_TREE, timeout=120) as r:
        tree = json.loads(r.read())
    return sorted(e["path"] for e in tree if e["path"].endswith(".parquet"))


def download_shard(name):
    RAW_CACHE.mkdir(parents=True, exist_ok=True)
    path = RAW_CACHE / name
    if path.exists():
        return path
    tmp = path.with_suffix(".part")
    with _open(HF_BASE + name) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(path)
    return path


def iter_chunks(path, batch_size=4000):
    """Yield (meta, X, counts) per batch of histories.

    meta   : dict with numpy arrays app_id, product, flag (length n)
    X      : float64 array (total_transactions, 20), histories stacked in order
    counts : int array (n,), number of transactions per history
    """
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size,
                                 columns=["app_id", "transactions", "product", "flag"]):
        tx = batch.column("transactions")
        counts = pc.list_value_length(tx).to_numpy(zero_copy_only=False).astype(np.int64)
        inner = pc.list_flatten(tx)
        widths = pc.list_value_length(inner).to_numpy(zero_copy_only=False)
        if len(widths) and not (widths == NCOL).all():
            raise ValueError(f"unexpected transaction width in {path}")
        flat = pc.list_flatten(inner).to_numpy(zero_copy_only=False)
        X = flat.reshape(-1, NCOL)
        meta = {
            "app_id": batch.column("app_id").to_numpy(zero_copy_only=False),
            "product": batch.column("product").to_numpy(zero_copy_only=False),
            "flag": batch.column("flag").to_numpy(zero_copy_only=False),
        }
        yield meta, X, counts
