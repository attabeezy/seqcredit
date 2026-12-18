"""Download every shard, build per-history features, delete the raw shard.

Resumable: shards whose feature file already exists are skipped. Expect roughly
10 to 20 minutes for all 50 shards on 2 CPU cores, plus the download time of
about 8.3 GB in total.

    python src/01_build_features.py                # all shards
    python src/01_build_features.py --max-shards 1 # quick test
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from config import FEATURES
from features import build_features, load_spec
from shards import download_shard, iter_chunks, list_shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--keep-raw", action="store_true", help="keep downloaded shards")
    args = ap.parse_args()

    spec = load_spec()
    FEATURES.mkdir(parents=True, exist_ok=True)
    shards = list_shards()
    if args.max_shards:
        shards = shards[: args.max_shards]
    t0 = time.time()
    for i, name in enumerate(shards):
        out = FEATURES / name
        if out.exists():
            continue
        path = download_shard(name)
        parts = []
        for meta, X, counts in iter_chunks(path):
            parts.append(build_features(meta, X, counts, spec))
        df = pd.concat(parts, ignore_index=True)
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.rename(out)
        if not args.keep_raw:
            path.unlink()
        print(f"[{i + 1}/{len(shards)}] {name}: {len(df)} histories, "
              f"{df.shape[1] - 3} features, {time.time() - t0:.0f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
