"""Step 2: oracle and observable Bayes ceilings, with checks of the posterior.

Oracle: P(default | z) = sigmoid(intercept + beta z), the generator's own probability.
Observable ceiling: E[sigmoid(intercept + beta z) | observed log amounts], from the exact
Gaussian posterior of z (common.posterior_z). No model trained on the history can beat it
in expectation, because z reaches the history only through amounts.
Writes ceilings.json and .cache/ceilings_main.npz.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # find common.py / models.py beside this file
import json

import numpy as np

from common import (CACHE, OUT, contract, ev, expected_sigmoid, intercept_for, load_main, metrics,
                    posterior_z, save_json)


def main():
    c = contract()
    d = load_main()
    y = (d["labels"] == 2).astype(int)
    split = ev.partitions(d["ids"], d["labels"])
    test = split["test"]
    a0, beta = intercept_for(c), c["history_process"]["risk_beta"]

    p_oracle = 1 / (1 + np.exp(-(a0 + beta * d["z"])))
    m, v = posterior_z(d["stats"], c)
    p_ceiling = expected_sigmoid(a0, beta, m, v)

    # Posterior checks against the true z (all borrowers).
    zscore = (d["z"] - m) / np.sqrt(v)
    slope = float(np.polyfit(m, d["z"], 1)[0])
    n = d["stats"][:, 0]
    bins = np.quantile(n, [0, .25, .5, .75, 1])
    by_n = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (n >= lo) & (n <= hi)
        by_n.append(dict(events_from=int(lo), events_to=int(hi), zscore_var=float(zscore[k].var()),
                         mean_post_sd=float(np.sqrt(v[k]).mean())))
    dec = np.quantile(p_ceiling, np.linspace(0, 1, 11))
    calib = []
    for lo, hi in zip(dec[:-1], dec[1:]):
        k = (p_ceiling >= lo) & (p_ceiling <= hi)
        calib.append(dict(mean_pred=float(p_ceiling[k].mean()), observed=float(y[k].mean()), n=int(k.sum())))

    out = dict(intercept=a0, beta=beta,
               test_n=int(len(test)), test_defaults=int(y[test].sum()),
               oracle_test=metrics(y[test], p_oracle[test]),
               ceiling_test=metrics(y[test], p_ceiling[test]),
               base_rate_test=metrics(y[test], np.full(len(test), y[split["train"]].mean())),
               posterior_check=dict(regression_slope_z_on_mean=slope, zscore_mean=float(zscore.mean()),
                                    zscore_var=float(zscore.var()), corr_mean_z=float(np.corrcoef(m, d["z"])[0, 1]),
                                    by_event_count=by_n),
               ceiling_calibration_deciles_all=calib,
               mean_pred_vs_rate_all=dict(oracle=float(p_oracle.mean()), ceiling=float(p_ceiling.mean()),
                                          observed=float(y.mean())))
    np.savez_compressed(CACHE / "ceilings_main.npz", p_oracle=p_oracle, p_ceiling=p_ceiling, post_mean=m, post_var=v)
    save_json(out, OUT / "ceilings.json")
    print(json.dumps({k: out[k] for k in ["oracle_test", "ceiling_test", "base_rate_test", "posterior_check",
                                          "mean_pred_vs_rate_all", "test_defaults"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
