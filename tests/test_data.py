"""Tests for deterministic, leakage-free rotation splits."""

import pandas as pd
import pytest

from src.data.coil100 import TEST_ANGLES, VAL_ANGLES, split_by_angle


def test_split_counts_and_disjoint_angles():
    rows = [
        {"object_id": obj, "angle": angle, "path": f"{obj}-{angle}"}
        for obj in range(1, 101)
        for angle in range(0, 360, 5)
    ]
    train, val, test = split_by_angle(pd.DataFrame(rows))
    assert (len(train), len(val), len(test)) == (4800, 1200, 1200)
    assert not set(train.path) & set(val.path)
    assert not set(train.path) & set(test.path)
    assert not set(val.path) & set(test.path)
    assert set(test.angle.unique()) == set(TEST_ANGLES)
    assert set(val.angle.unique()) == set(VAL_ANGLES)


def test_rejects_overlapping_test_and_validation_angles():
    frame = pd.DataFrame([{"object_id": 1, "angle": 0, "path": "x"}])
    with pytest.raises(ValueError):
        split_by_angle(frame, [0], [0])
