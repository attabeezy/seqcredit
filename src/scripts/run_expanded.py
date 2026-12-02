"""Experimental expanded-model run using consolidated features."""

from __future__ import annotations

import json
import sys
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/scripts"))

import dataset_io
import experiment_v2
from features import consolidated_sequence, consolidated_static
import competition
from validation import validate
from bootstrap_predictions import bootstrap


def consolidated_features(events, categories):
    return consolidated_static(events, categories), consolidated_sequence(events, categories)


dataset_io.features = consolidated_features
experiment_v2.features = consolidated_features

contract = json.loads((ROOT / "src/configs/experiment_design.json").read_text(encoding="utf-8"))
contract = deepcopy(contract)
categories = contract["features"]["categories"]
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

experimental_data = ROOT / "artifacts" / "expanded_input.csv.gz"
experimental_data.unlink(missing_ok=True)
dataset_io.build(contract, experimental_data)

destination = ROOT / "artifacts" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
destination.mkdir(parents=True, exist_ok=True)
print(f"Results: {destination}", flush=True)

results = competition.run(
    destination,
    contract=contract,
    data_path=experimental_data,
    feature_schema_expected=contract["features"]["static"],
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
for name in sorted(results["test"], key=lambda item: calibrated["models"][item]["test"]["calibrated"]["average_precision"], reverse=True):
    values = calibrated["models"][name]["test"]["calibrated"]
    print(f"{name:24} {values['roc_auc']:9.3f} {values['average_precision']:14.3f} "
          f"{values['brier']:9.4f} {values['log_loss']:9.4f} {values['ece']:9.4f}")
print(f"\nSaved: {destination}")
