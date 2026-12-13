"""Shared helpers for the seqcredit recovery study.

Imports the frozen generator and preprocessing (src/generator/experiment_v2.py) unchanged.
Defaults: SEQCREDIT_REPO is the repository root (the folder holding src/ and data/),
SEQCREDIT_OUT is results/ and SEQCREDIT_CACHE is .cache/ under the repository root.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("SEQCREDIT_REPO", HERE.parents[1])).resolve()
sys.path.insert(0, str(REPO / "src/generator"))

import experiment_v2 as ev  # noqa: E402  (the repo's own module)
from contract_checks import fingerprint  # noqa: E402

DATA = REPO / "data/yara_telecel_dump.csv.gz"
OUT = Path(os.environ.get("SEQCREDIT_OUT", REPO / "results")).resolve()
CACHE = Path(os.environ.get("SEQCREDIT_CACHE", REPO / ".cache")).resolve()
CACHE.mkdir(parents=True, exist_ok=True)

STATIC_NAMES = None  # filled from the contract


# The frozen contract and acceptance record name the calibration files and generator
# sources under their original folders; they now live here with unchanged bytes.
MOVES = {"docs/calibration/": "src/calibration/", "src/scripts/": "src/generator/"}


def relocate(rel: str) -> str:
    """Map a repo-relative path from the frozen records to its current location."""
    for old, new in MOVES.items():
        if rel.startswith(old):
            return new + rel[len(old):]
    return rel


def contract() -> dict:
    c = ev.load_contract()
    c["background_events"]["mapping"] = relocate(c["background_events"]["mapping"])
    return c


def static_names(c: dict | None = None) -> list[str]:
    return list((c or contract())["features"]["static"])


# Signal features: those whose values depend on transaction amounts, the only
# channel through which the generator's latent risk z enters the history.
# Null features: count, timing, counterparties, direction and category mix,
# all drawn from streams independent of z (experiment_v2.generate).
SIGNAL_STATIC = {"total_amount", "mean_amount", "std_amount", "min_amount", "max_amount",
                 "net_flow", "ols_level", "ols_slope"}
SIGNAL_SEQUENCE = {"log1p_amount"}
# Precision proxies: independent of z, but they set how much evidence about z the
# amounts carry (more events, tighter posterior), so a Bayes-optimal rule may use them.
PRECISION_STATIC = {"event_count", "mean_gap_hours", "unique_counterparties"}
PRECISION_SEQUENCE = {"gap_hours", "relative_day"}


def feature_group(name: str) -> str:
    if name in SIGNAL_STATIC or name in SIGNAL_SEQUENCE:
        return "amount_signal"
    if name in PRECISION_STATIC or name in PRECISION_SEQUENCE:
        return "precision_proxy"
    return "pure_null"  # direction and category mix: independent of z and of amounts


def intercept_for(c: dict) -> float:
    counts = c["outcome"]["reference_counts"]
    prev = counts["no_repayment"] / c["outcome"]["reference_denominator"]
    return ev.prevalence_intercept(prev, c["history_process"]["risk_beta"])[0]


def regenerate_latent(n: int, seed: int = 42) -> np.ndarray:
    """z_i exactly as experiment_v2.generate draws it (stream 'latent')."""
    return np.array([float(ev.stream(seed, "latent", i).normal()) for i in range(n)])


def regenerate_amounts(c: dict, i: int, seed: int = 42) -> dict:
    """Re-draw borrower i's background amounts, level and trend as generate() does."""
    bg = c["background_events"]
    amounts = bg["amount_distribution"]
    process = c["history_process"]
    background, latent = ev.stream(seed, "background", i), ev.stream(seed, "latent", i)
    z = float(latent.normal())
    count = ev.sample_event_count(bg, seed, i)
    days = np.sort(background.uniform(-90, 0, count))
    raw = background.lognormal(np.log(amounts["median_units"]), amounts["log_sigma"], count)
    choice_u = background.random(count)       # what Generator.choice(p=...) consumes
    incoming_u = background.random(count)
    history_rng = ev.stream(seed, "history_process", i)
    level = process["amount_log_scale"] * z + history_rng.normal(0, process["borrower_level_noise"])
    trend = process["trend_log_scale"] * z + history_rng.normal(0, process["borrower_trend_noise"])
    time = (days + 45.) / 45.
    values = np.round(np.clip(raw * np.exp(level + trend * time),
                              amounts["minimum_units"], amounts["maximum_units"]), 2)
    return dict(z=z, count=count, days=days, values=values, choice_u=choice_u,
                incoming_u=incoming_u, level=level, trend=trend)


def load_events(path: Path = DATA) -> pd.DataFrame:
    cols = ["borrower_id", "event_id", "day", "phase", "amount", "loan_id", "category",
            "raw_type", "is_incoming", "counterparty"]
    return pd.read_csv(path, compression="gzip", usecols=cols, low_memory=False)


def labels_from_events(df: pd.DataFrame) -> np.ndarray:
    """Three-class label, same rule as contract_checks.derive_label."""
    fut = df[(df.phase != "background") & (df.day > 0) & (df.day <= 60)]
    ids = df.borrower_id.unique()
    repaid = set(fut.loc[fut.phase.isin(["principal_repayment", "interest_repayment"]) & (fut.amount > 0), "borrower_id"])
    pen = set(fut.loc[fut.phase == "penalty", "borrower_id"])
    return np.array([0 if (b in repaid and b not in pen) else 1 if b in repaid else 2 for b in ids], dtype=np.int32)


def events_by_borrower(df: pd.DataFrame):
    """Yield (borrower_id, list-of-dict events) in file order, for the repo's features()."""
    cols = ["borrower_id", "event_id", "day", "phase", "amount", "loan_id", "category",
            "raw_type", "is_incoming", "counterparty"]
    sub = df[cols]
    starts = np.r_[0, np.flatnonzero(sub.borrower_id.values[1:] != sub.borrower_id.values[:-1]) + 1, len(sub)]
    recs = sub.to_dict("records")
    for a, b in zip(starts[:-1], starts[1:]):
        yield recs[a]["borrower_id"], recs[a:b]


def ols_level_slope(sequence: np.ndarray) -> tuple[float, float]:
    """Least-squares intercept and slope of log amount on scaled time t=(day+45)/45.

    Uses the repo's sequence columns: 0 = log1p(amount), 3 = relative day.
    log(amount) is recovered exactly as expm1 then log.
    """
    y = np.log(np.expm1(sequence[:, 0].astype(np.float64)))
    t = (sequence[:, 3].astype(np.float64) + 45.) / 45.
    if len(t) < 2 or np.ptp(t) == 0:
        return float(y.mean()), 0.0
    slope, level = np.polyfit(t, y, 1)
    return float(level), float(slope)


def suff_stats(sequence: np.ndarray, median_units: float) -> np.ndarray:
    """n, sum t, sum t^2, sum r, sum t r with r = log(amount) - log(median)."""
    y = np.log(np.expm1(sequence[:, 0].astype(np.float64))) - np.log(median_units)
    t = (sequence[:, 3].astype(np.float64) + 45.) / 45.
    return np.array([len(t), t.sum(), (t * t).sum(), y.sum(), (t * y).sum()])


def posterior_z(stats: np.ndarray, c: dict, log_sigma: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gaussian posterior of z given log amounts (ignoring clip/rounding).

    Model: r_j = L + T t_j + e_j, e_j ~ N(0, s^2); L = a z + u, T = b z + w,
    u ~ N(0, sl^2), w ~ N(0, st^2), z ~ N(0, 1). Uses Woodbury on the
    two-dimensional (L, T) block, so only per-borrower sums are needed.
    """
    p = c["history_process"]
    s2 = (log_sigma if log_sigma is not None else c["background_events"]["amount_distribution"]["log_sigma"]) ** 2
    a, b = p["amount_log_scale"], p["trend_log_scale"]
    D = np.diag([p["borrower_level_noise"] ** 2, p["borrower_trend_noise"] ** 2])
    cvec = np.array([a, b])
    means, variances = np.empty(len(stats)), np.empty(len(stats))
    for k, (n, st, stt, sr, str_) in enumerate(stats):
        UtU = np.array([[n, st], [st, stt]]) / s2
        Utr = np.array([sr, str_]) / s2
        M = np.linalg.inv(np.linalg.inv(D) + UtU)
        hSh = cvec @ UtU @ cvec - cvec @ UtU @ M @ UtU @ cvec
        hSr = cvec @ Utr - cvec @ UtU @ M @ Utr
        prec = 1.0 + hSh
        means[k], variances[k] = hSr / prec, 1.0 / prec
    return means, variances


def expected_sigmoid(intercept: float, beta: float, mean: np.ndarray, var: np.ndarray, nodes: int = 64) -> np.ndarray:
    """E[sigmoid(intercept + beta z)] for z ~ N(mean, var), by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    z = mean[:, None] + np.sqrt(var)[:, None] * x[None, :]
    return (expit(intercept + beta * z) * w[None, :]).sum(axis=1)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return dict(ap=average_precision_score(y, p), auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]))


def load_main() -> dict:
    d = dict(np.load(CACHE / "main_inputs.npz"))
    d["sequences"] = [d["seq"][a:b] for a, b in zip(d["offsets"][:-1], d["offsets"][1:])]
    return d


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
