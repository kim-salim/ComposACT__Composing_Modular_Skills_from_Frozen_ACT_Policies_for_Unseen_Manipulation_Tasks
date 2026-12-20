from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("pyarrow")

from scripts.prepare_a0509_zyz_canonical_dataset import (
    canonicalize_pose_matrix,
    canonicalize_positive_b_zyz,
)
from quest_a0509_teleop.doosan_orientation import (
    doosan_zyz_deg_to_quaternion,
    quaternion_angle_deg,
)


def _physical_error_deg(left, right):
    return quaternion_angle_deg(
        doosan_zyz_deg_to_quaternion(left),
        doosan_zyz_deg_to_quaternion(right),
    )


@pytest.mark.parametrize(
    "orientation",
    (
        (0.1, 151.8, 0.1),
        (178.147, -151.852, 177.864),
        (179.8, -149.9, -178.1),
    ),
)
def test_positive_b_canonicalization_preserves_physical_orientation(orientation):
    canonical = canonicalize_positive_b_zyz(orientation)

    assert 0.0 <= canonical[1] <= 180.0
    assert _physical_error_deg(orientation, canonical) <= 1.0e-6


def test_alternate_t9_branch_maps_next_to_primary_branch():
    canonical = canonicalize_positive_b_zyz((178.147, -151.852, 177.864))

    assert canonical == pytest.approx((-1.853, 151.852, -2.136), abs=1.0e-6)


def test_pose_matrix_changes_only_orientation_slice():
    source = np.asarray(
        [
            [1.0, 2.0, 3.0, 0.1, 150.0, 0.2, 0.0],
            [4.0, 5.0, 6.0, 179.0, -151.0, 178.0, 1.0],
        ],
        dtype=np.float32,
    )

    output, metrics = canonicalize_pose_matrix(source, slice(3, 6))

    np.testing.assert_array_equal(output[:, :3], source[:, :3])
    np.testing.assert_array_equal(output[:, 6:], source[:, 6:])
    assert output[:, 4].tolist() == pytest.approx([150.0, 151.0])
    assert metrics["negative_b_rows_before"] == 1
    assert metrics["max_quaternion_error_deg"] <= 1.0e-3


def test_canonicalization_removes_invalid_component_mean_between_equivalent_families():
    primary = np.asarray([0.0, 150.0, 0.0], dtype=np.float32)
    alternate = np.asarray([180.0, -150.0, 180.0], dtype=np.float32)
    mixed = np.stack([primary] * 7 + [alternate] * 3)
    source = np.concatenate(
        (np.zeros((10, 3), dtype=np.float32), mixed, np.zeros((10, 1), dtype=np.float32)),
        axis=1,
    )

    output, _metrics = canonicalize_pose_matrix(source, slice(3, 6))

    assert mixed.mean(axis=0).tolist() == pytest.approx([54.0, 60.0, 54.0])
    assert output[:, 3:6].mean(axis=0).tolist() == pytest.approx([0.0, 150.0, 0.0], abs=1.0e-5)
