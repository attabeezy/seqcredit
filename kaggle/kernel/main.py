import json
import shutil
import sys
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

FLAT = Path("/kaggle/input/seqcredit-code-flat")
WORK = Path("/kaggle/working")
ROOT = WORK / "seqcredit"
if ROOT.exists():
    shutil.rmtree(ROOT)
(ROOT / "src" / "scripts").mkdir(parents=True)
(ROOT / "src" / "configs").mkdir(parents=True)
(ROOT / "docs" / "calibration").mkdir(parents=True)

for src in FLAT.iterdir():
    if not src.is_file():
        continue
    name = src.name
    if name.endswith(".py"):
        shutil.copy(src, ROOT / "src" / "scripts" / name)
    elif name in ("experiment_design.json", "frozen_inputs.json"):
        shutil.copy(src, ROOT / "src" / "configs" / name)
    elif name in ("ledger.json", "category_mapping.json"):
        shutil.copy(src, ROOT / "docs" / "calibration" / name)
    else:
        shutil.copy(src, ROOT / name)

sys.path.insert(0, str(ROOT / "src" / "scripts"))

import dataset_io
import experiment_v2
import input_freeze
from features import consolidated_sequence, consolidated_static
import competition
from validation import validate
from bootstrap_predictions import bootstrap


def consolidated_features(events, categories):
    return consolidated_static(events, categories), consolidated_sequence(events, categories)


for _mod in (dataset_io, experiment_v2, input_freeze, competition):
    _mod.ROOT = ROOT
dataset_io.DATA_FILE = Path("/kaggle/input/seqcredit-data/yara_telecel_dump.csv.gz")

dataset_io.features = consolidated_features
experiment_v2.features = consolidated_features
input_freeze.verify = lambda: json.loads((ROOT / "src" / "configs" / "frozen_inputs.json").read_text(encoding="utf-8"))
dataset_io.verify = input_freeze.verify
input_freeze.generator_hashes = lambda: {}

contract = json.loads((ROOT / "src" / "configs" / "experiment_design.json").read_text(encoding="utf-8"))
contract = deepcopy(contract)
categories = contract["features"]["categories"]
contract["background_events"]["mapping"] = "docs/calibration/category_mapping.json"
contract["features"]["static"] = [
    "event_count",
    "total_amount",
    "mean_amount",
    "std_amount",
    "min_amount",
    "max_amount",
    "mean_gap_hours",
    "gap_std_hours",
    "unique_counterparties",
    "incoming_share",
    "net_flow",
    "recency_days",
    "amount_velocity",
] + ["share_" + name for name in categories]

import subprocess
subprocess.run(["git", "init"], cwd=ROOT, check=True, capture_output=True)
subprocess.run(["git", "add", "."], cwd=ROOT, check=True, capture_output=True)
subprocess.run(["git", "-c", "user.name=seqcredit", "-c", "user.email=execution@localhost", "commit", "-m", "snapshot"], cwd=ROOT, check=True, capture_output=True)

experimental_data = WORK / "consolidated_input.csv.gz"
experimental_data.unlink(missing_ok=True)
dataset_io.build(contract, experimental_data)

destination = WORK / "artifacts" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
destination.mkdir(parents=True, exist_ok=True)
print(f"Results: {destination}", flush=True)

results = competition.run(
    destination,
    contract=contract,
    data_path=experimental_data,
    feature_schema_expected=contract["features"]["static"],
    control="order_shuffle",
    include_expanded=True,
    include_classic=True,
)

validation = validate(destination)
(destination / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
bootstrap_result = bootstrap(destination, draws=1000, seed=42)
(destination / "bootstrap_ci.json").write_text(json.dumps(bootstrap_result, indent=2) + "\n", encoding="utf-8")

calibrated = json.loads((destination / "calibration/metrics.json").read_text())
print("\nHeld-out test results (validation-calibrated probabilities):")
print(f"{'Model':24} {'ROC-AUC':>9} {'Avg precision':>14} {'Brier':>9} {'Log loss':>9} {'ECE':>9}")
for name in sorted(calibrated["models"], key=lambda item: calibrated["models"][item]["test"]["calibrated"]["average_precision"], reverse=True):
    values = calibrated["models"][name]["test"]["calibrated"]
    print(f"{name:24} {values['roc_auc']:9.3f} {values['average_precision']:14.3f} "
          f"{values['brier']:9.4f} {values['log_loss']:9.4f} {values['ece']:9.4f}")
print(f"\nSaved: {destination}")
print("RESULT_DIR=" + str(destination))
