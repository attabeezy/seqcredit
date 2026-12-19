"""Shared constants for the Alfa label-efficiency project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_CACHE = DATA / "raw_cache"      # shards live here only while being processed
FEATURES = DATA / "features"        # one parquet of per-history features per shard
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"  # per-row test predictions, kept out of git
CONFIG = ROOT / "config"

HF_REPO = "mllab/alfa_ct"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"

# Order of the 20 values in every transaction, from the dataset card
# (confirmed by the sanity checks in 00_profile_columns.py before use).
COLS = [
    "app_id", "amnt", "currency", "operation_kind", "card_type",
    "operation_type", "operation_type_group", "ecommerce_flag",
    "payment_system", "income_flag", "mcc", "country", "city",
    "mcc_category", "day_of_week", "hour", "days_before", "weekofyear",
    "hour_diff", "transaction_number",
]
CI = {name: i for i, name in enumerate(COLS)}

SEED = 42
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)   # train / validation / test
