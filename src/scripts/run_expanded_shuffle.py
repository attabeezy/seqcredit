import json, sys, uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/scripts"))

import dataset_io, experiment_v2
from features import consolidated_sequence, consolidated_static
import competition

def cf(e,c): return consolidated_static(e,c), consolidated_sequence(e,c)
dataset_io.features = cf
experiment_v2.features = cf

contract = json.loads((Path(__file__).resolve().parents[2]/"src/configs/experiment_design.json").read_text())
contract = deepcopy(contract)
cats = contract["features"]["categories"]
contract["features"]["static"] = ["event_count","total_amount","mean_amount","std_amount","min_amount","max_amount","mean_gap_hours","gap_std_hours","unique_counterparties","incoming_share","net_flow","recency_days","amount_velocity"] + ["share_"+n for n in cats]
contract["background_events"]["mapping"] = "docs/calibration/category_mapping.json"

ROOT = Path(__file__).resolve().parents[2]
data_path = ROOT/"artifacts"/"expanded_shuffle_input.csv.gz"
data_path.unlink(missing_ok=True)
dataset_io.build(contract, data_path)

dest = ROOT/"artifacts"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:8])
dest.mkdir(parents=True, exist_ok=True)
print(f"Results: {dest}", flush=True)

results = competition.run(dest, contract=contract, data_path=data_path, feature_schema_expected=contract["features"]["static"], control="order_shuffle", include_expanded=True, include_classic=True)
print(json.dumps({k: {m: v['average_precision'] for m,v in val.items()} for k,val in results.items()}, indent=2))
print("Saved:", dest)
