"""Step 1: rebuild latent z and amounts from the seeded streams; verify against the file.

Also recovers the category mapping order and shares from the uniforms that
Generator.choice consumed, so the sensitivity grid can be regenerated with the
same category mix even without docs/calibration/category_mapping.json.
Writes .cache/main_inputs.npz and mapping_reconstructed.json.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import json
import time

import numpy as np

from common import (CACHE, OUT, contract, events_by_borrower, ev, intercept_for, labels_from_events,
                    load_events, regenerate_amounts, save_json, suff_stats)


def main():
    t0 = time.time()
    c = contract()
    cats = c["features"]["categories"]
    df = load_events()
    ids = df.borrower_id.unique()
    n = len(ids)
    assert n == c["dataset"]["borrowers"]
    labels = labels_from_events(df)

    static, seqs, z, stats = [], [], np.empty(n), []
    amount_mismatch = count_mismatch = incoming_mismatch = 0
    max_abs_diff = 0.0
    u_by_type = {}
    for i, (uid, events) in enumerate(events_by_borrower(df)):
        assert uid == f"SIM_{i:06d}"
        s, q = ev.features(events, cats)          # the repo's own feature code
        static.append(s)
        seqs.append(q)
        bg = sorted([e for e in events if e["phase"] == "background"], key=lambda e: e["event_id"])
        r = regenerate_amounts(c, i)
        z[i] = r["z"]
        if r["count"] != len(bg):
            count_mismatch += 1
            continue
        file_amt = np.array([e["amount"] for e in bg])
        d = np.abs(file_amt - r["values"])
        max_abs_diff = max(max_abs_diff, float(d.max()))
        amount_mismatch += int((d > 1e-9).any())
        for e, u in zip(bg, r["choice_u"]):
            u_by_type.setdefault((e["category"], e["raw_type"]), []).append(u)
        probs = c["background_events"]["direction_and_counterparties"]["incoming_probability"]
        inc = (r["incoming_u"] < np.array([probs[e["category"]] for e in bg])).astype(int)
        incoming_mismatch += int((inc != np.array([e["is_incoming"] for e in bg])).any())
        stats.append(suff_stats(q, c["background_events"]["amount_distribution"]["median_units"]))
        if i % 5000 == 0:
            print(f"{i:,} borrowers checked, {time.time() - t0:.0f} s", flush=True)

    # Mapping: each raw type owns one interval of the choice uniform; order by interval.
    rows = []
    for (cat, raw), us in u_by_type.items():
        us = np.array(us)
        rows.append(dict(category=cat, raw_type=raw, u_min=float(us.min()), u_max=float(us.max()), n=len(us)))
    rows.sort(key=lambda r: r["u_min"])
    overlaps = sum(rows[k]["u_max"] > rows[k + 1]["u_min"] for k in range(len(rows) - 1))
    edges = [0.0] + [(rows[k]["u_max"] + rows[k + 1]["u_min"]) / 2 for k in range(len(rows) - 1)] + [1.0]
    shares = np.diff(edges)
    mapping = {"note": "Reconstructed from the choice uniforms of seed-42 background streams; "
                       "order exact, shares accurate to the gap between adjacent draws.",
               "mapping": [dict(role="background_candidate", category=r["category"], raw_type=r["raw_type"],
                                scenario_reference_share=float(s)) for r, s in zip(rows, shares)]}
    save_json(mapping, CACHE / "mapping_reconstructed.json")
    save_json(mapping, OUT / "mapping_reconstructed.json")

    lengths = np.array([len(q) for q in seqs])
    np.savez_compressed(CACHE / "main_inputs.npz", ids=np.asarray(ids, dtype="U"), labels=labels, z=z,
                        static=np.stack(static), seq=np.concatenate(seqs),
                        offsets=np.r_[0, np.cumsum(lengths)], stats=np.stack(stats))
    report = dict(borrowers=n, events=int(len(df)), count_mismatches=count_mismatch,
                  amount_mismatch_borrowers=amount_mismatch, max_abs_amount_diff=max_abs_diff,
                  incoming_mismatch_borrowers=incoming_mismatch, raw_types=len(rows),
                  mapping_interval_overlaps=int(overlaps), max_gap_between_types=float(max(
                      rows[k + 1]["u_min"] - rows[k]["u_max"] for k in range(len(rows) - 1))),
                  label_counts={int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
                  intercept=intercept_for(c), seconds=round(time.time() - t0, 1))
    save_json(report, OUT / "reproduction_check.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
