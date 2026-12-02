"""Experimental consolidated feature helpers.

These helpers are deliberately outside the frozen generator sources and the
accepted dataset identity. They provide a literature-grounded, non-redundant
static representation for exploratory comparison without changing the frozen
three-model headline inputs.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _history(events: Sequence[dict], categories: Sequence[str]) -> tuple[list[dict], np.ndarray]:
    history = sorted(
        [row for row in events if row["phase"] == "background" and -90 <= row["day"] < 0],
        key=lambda row: (row["day"], row["event_id"]),
    )
    if not history:
        raise ValueError("Missing eligible history")
    if any(row["category"] not in categories for row in history):
        raise ValueError("Unknown category")
    return history, np.asarray(categories)


def consolidated_static(events: Sequence[dict], categories: Sequence[str]) -> np.ndarray:
    """Return a consolidated static feature vector from pre-index events only."""
    history, category_names = _history(events, categories)
    amount = np.asarray([row["amount"] for row in history], dtype=np.float64)
    day = np.asarray([row["day"] for row in history], dtype=np.float64)
    incoming = np.asarray([row["is_incoming"] for row in history], dtype=np.float64)
    gaps = np.diff(day) * 24.0
    early_cutoff = np.quantile(day, 0.5) if len(day) > 1 else day[0]
    early = amount[day <= early_cutoff]
    late = amount[day > early_cutoff]
    early_mean = float(early.mean()) if len(early) else 0.0
    late_mean = float(late.mean()) if len(late) else early_mean
    velocity = (late_mean - early_mean) / max(abs(early_mean), 1e-12)
    shares = np.asarray([float(sum(row["category"] == name for row in history) / len(history))
                         for name in category_names], dtype=np.float64)
    recency_days = float(0.0 - day[-1])
    features = np.array([
        float(len(history)),
        float(amount.sum()),
        float(amount.mean()),
        float(amount.std(ddof=0)),
        float(amount.min()),
        float(amount.max()),
        float(gaps.mean()) if len(gaps) else 0.0,
        float(gaps.std(ddof=0)) if len(gaps) else 0.0,
        float(len({row["counterparty"] for row in history})),
        float(incoming.mean()),
        float(np.sum(amount * (2.0 * incoming - 1.0))),
        recency_days,
        float(velocity),
        *shares.tolist(),
    ], dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite consolidated feature")
    return features


def consolidated_sequence(events: Sequence[dict], categories: Sequence[str]) -> np.ndarray:
    """Return the existing event-level sequence; static consolidation does not change it."""
    history, category_names = _history(events, categories)
    amount = np.asarray([row["amount"] for row in history], dtype=np.float64)
    day = np.asarray([row["day"] for row in history], dtype=np.float64)
    incoming = np.asarray([row["is_incoming"] for row in history], dtype=np.float64)
    gaps = np.diff(day) * 24.0
    gap_column = np.r_[0.0, gaps]
    onehot = np.asarray([[float(row["category"] == name) for name in category_names]
                         for row in history], dtype=np.float32)
    sequence = np.column_stack([
        np.log1p(amount),
        incoming,
        gap_column,
        day,
        onehot,
    ]).astype(np.float32)
    if not np.isfinite(sequence).all():
        raise ValueError("Nonfinite sequence feature")
    return sequence
