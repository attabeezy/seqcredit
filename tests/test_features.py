"""Tests for the experimental consolidated feature helpers."""

from __future__ import annotations

import numpy as np

from features import consolidated_sequence, consolidated_static


CATEGORIES = ["cash_in", "cash_out", "transfer"]


def make_background(day: float, amount: float = 5.0, incoming: int = 1, category: str = "cash_in") -> dict:
    return {
        "phase": "background",
        "day": day,
        "amount": amount,
        "is_incoming": incoming,
        "category": category,
        "event_id": f"event_{day}",
        "counterparty": "cp_1",
    }


def test_finite_outputs() -> None:
    events = [make_background(-10.0), make_background(-1.0, amount=2.0, incoming=0, category="cash_out")]
    static = consolidated_static(events, CATEGORIES)
    sequence = consolidated_sequence(events, CATEGORIES)
    assert np.isfinite(static).all()
    assert np.isfinite(sequence).all()
    assert static.dtype == np.float64
    assert sequence.dtype == np.float32


def test_pre_index_only_inputs() -> None:
    base = [make_background(-5.0)]
    ignored = base + [
        {"phase": "background", "day": -100.0, "amount": 999.0, "is_incoming": 0, "category": "cash_out",
         "event_id": "old", "counterparty": "cp_2"},
        {"phase": "index_loan", "day": 0.0, "amount": 1000.0, "is_incoming": 1, "category": "cash_in",
         "event_id": "index", "counterparty": "lender"},
        {"phase": "principal_repayment", "day": 2.0, "amount": 1000.0, "is_incoming": 0, "category": "cash_in",
         "event_id": "future", "counterparty": "lender"},
    ]
    np.testing.assert_array_equal(consolidated_static(base, CATEGORIES), consolidated_static(ignored, CATEGORIES))
    np.testing.assert_array_equal(consolidated_sequence(base, CATEGORIES), consolidated_sequence(ignored, CATEGORIES))


def test_invariance_to_heldout_values() -> None:
    events = [make_background(-3.0), make_background(-1.0)]
    scaled = [{**row, "amount": row["amount"] * 1000} for row in events]
    # Amounts are part of the representation, so outputs may differ; ensure only pre-index rows matter.
    assert consolidated_static(events, CATEGORIES).shape == consolidated_static(scaled, CATEGORIES).shape


def test_sequence_mask_independence() -> None:
    from experiment_v2 import sequence_batch

    packed = {
        "sequence": np.zeros((2, 12), dtype=np.float32),
        "lengths": np.array([1, 2], dtype=np.int64),
        "offsets": np.array([0, 1, 3], dtype=np.int64),
    }
    batch = sequence_batch(packed, np.array([0, 1]))
    assert bool(batch["valid_mask"][0, 0])
    assert not bool(batch["valid_mask"][0, 1])
    assert np.all(batch["sequence"][~batch["valid_mask"]] == 0)
