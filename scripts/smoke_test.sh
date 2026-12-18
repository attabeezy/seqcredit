#!/usr/bin/env bash
# Quick end-to-end check on one shard (about 1 to 2 minutes, downloads about 165 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
python src/00_profile_columns.py
python src/01_build_features.py --max-shards 1
python src/02_run_baselines.py --split random --budgets 50,200 --draws 2 --trials 3 --max-rounds 200
python src/03_summarize_baselines.py
echo "smoke test passed. Delete results/ and data/features/ before the real run."
