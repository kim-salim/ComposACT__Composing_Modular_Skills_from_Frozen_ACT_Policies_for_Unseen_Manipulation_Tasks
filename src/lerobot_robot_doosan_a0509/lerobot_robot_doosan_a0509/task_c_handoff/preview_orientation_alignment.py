"""Pure command-space planner for v19/v20 orientation alignment.

The planner performs no inference, ROS I/O, or robot output. It replaces only
future Doosan ZYZ orientation samples and validates both adjacent commands and
the complete bounded-ACK span before a coordinator may emit them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from quest_a0509_teleop.doosan_orientation import (
    doosan_zyz_deg_to_quaternion,
    quaternion_angle_deg,
    quaternion_normalized,
    quaternion_slerp,
    quaternion_to_doosan_zyz_deg,
)

from .soft_handoff import quintic_smoothstep


class PreviewOrientationAlignmentError(ValueError):
    """Raised when a proposed online orientation overlay is not admissible."""

    def __init__(self, reasons: list[str] | tuple[str, ...]) -> None:
        self.reasons = tuple(dict.fromkeys(str(reason) for reason in reasons))
        super().__init__(
            "Bridge preview orientation alignment rejected: "
            + ",".join(self.reasons)
        )


@dataclass(frozen=True)
class PreviewOrientationAlignmentPlan:
    orientations_zyz_deg: np.ndarray
    target_quaternion_xyzw: np.ndarray
    total_rotation_delta_deg: float
    maximum_rotation_step_deg: float
    acknowledged_command_span_steps: int
    maximum_acknowledged_rotation_span_deg: float

    def __post_init__(self) -> None:
        orientations = np.asarray(self.orientations_zyz_deg, dtype=np.float64)
        target = np.asarray(self.target_quaternion_xyzw, dtype=np.float64)
        if (
            orientations.ndim != 2
            or orientations.shape[1] != 3
            or len(orientations) < 1
            or not np.all(np.isfinite(orientations))
        ):
            raise ValueError("alignment orientations must be finite [N, 3]")
        if target.shape != (4,) or not np.all(np.isfinite(target)):
            raise ValueError("alignment target quaternion must be finite [4]")
        if self.acknowledged_command_span_steps not in {1, 2}:
            raise ValueError("alignment ACK span must be one or two steps")
        metrics = (
            self.total_rotation_delta_deg,
            self.maximum_rotation_step_deg,
            self.maximum_acknowledged_rotation_span_deg,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in metrics):
            raise ValueError("alignment metrics must be finite and non-negative")
        object.__setattr__(self, "orientations_zyz_deg", orientations.copy())
        object.__setattr__(self, "target_quaternion_xyzw", target.copy())

    def record(self) -> dict[str, Any]:
        return {
            "planned_steps": len(self.orientations_zyz_deg),
            "target_quaternion_xyzw": self.target_quaternion_xyzw.tolist(),
            "total_rotation_delta_deg": self.total_rotation_delta_deg,
            "maximum_rotation_step_deg": self.maximum_rotation_step_deg,
            "acknowledged_command_span_steps": (
                self.acknowledged_command_span_steps
            ),
            "maximum_acknowledged_rotation_span_deg": (
                self.maximum_acknowledged_rotation_span_deg
            ),
        }


def _positive_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return parsed


def _orientation_distance(a: np.ndarray, b: np.ndarray) -> float:
    return quaternion_angle_deg(
        doosan_zyz_deg_to_quaternion(a),
        doosan_zyz_deg_to_quaternion(b),
    )


def build_preview_orientation_alignment(
    command_history_mm_deg: np.ndarray,
    target_quaternion_xyzw: np.ndarray,
    *,
    steps: int,
    maximum_total_rotation_deg: float,
    maximum_rotation_step_deg: float,
    acknowledged_command_span_steps: int,
    maximum_acknowledged_rotation_span_deg: float,
) -> PreviewOrientationAlignmentPlan:
    """Build a C2 orientation overlay anchored to acknowledged commands."""

    history = np.asarray(command_history_mm_deg, dtype=np.float64)
    if (
        history.ndim != 2
        or history.shape[1] != 6
        or not np.all(np.isfinite(history))
    ):
        raise ValueError("command history must be finite [N, 6]")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("alignment steps must be a positive integer")
    if (
        not isinstance(acknowledged_command_span_steps, int)
        or isinstance(acknowledged_command_span_steps, bool)
        or acknowledged_command_span_steps not in {1, 2}
    ):
        raise ValueError("acknowledged command span must be one or two steps")
    if len(history) < acknowledged_command_span_steps:
        raise ValueError("command history is shorter than the ACK span")

    total_limit = _positive_finite(
        maximum_total_rotation_deg,
        "maximum_total_rotation_deg",
    )
    step_limit = _positive_finite(
        maximum_rotation_step_deg,
        "maximum_rotation_step_deg",
    )
    ack_limit = _positive_finite(
        maximum_acknowledged_rotation_span_deg,
        "maximum_acknowledged_rotation_span_deg",
    )
    if total_limit > 180.0:
        raise ValueError("maximum_total_rotation_deg cannot exceed 180")

    target = np.asarray(
        quaternion_normalized(target_quaternion_xyzw),
        dtype=np.float64,
    )
    start_zyz = history[-1, 3:6].copy()
    start_quaternion = doosan_zyz_deg_to_quaternion(start_zyz)
    total_delta = quaternion_angle_deg(start_quaternion, target)
    reasons: list[str] = []
    if total_delta > total_limit + 1.0e-9:
        reasons.append("preview_total_rotation_limit")

    fractions = np.arange(1, steps + 1, dtype=np.float64) / float(steps)
    orientations = np.empty((steps, 3), dtype=np.float64)
    reference = start_zyz.tolist()
    for index, fraction in enumerate(fractions):
        quaternion = quaternion_slerp(
            start_quaternion,
            target,
            quintic_smoothstep(float(fraction)),
        )
        reference = quaternion_to_doosan_zyz_deg(quaternion, reference)
        orientations[index] = reference

    history_tail = history[-acknowledged_command_span_steps:, 3:6]
    combined = np.concatenate((history_tail, orientations), axis=0)
    maximum_step = max(
        _orientation_distance(combined[index - 1], combined[index])
        for index in range(1, len(combined))
    )
    maximum_ack_span = max(
        _orientation_distance(
            combined[index - acknowledged_command_span_steps],
            combined[index],
        )
        for index in range(
            acknowledged_command_span_steps,
            len(combined),
        )
    )
    if maximum_step > step_limit + 1.0e-9:
        reasons.append("preview_rotation_step_limit")
    if maximum_ack_span > ack_limit + 1.0e-9:
        reasons.append("preview_acknowledged_rotation_span_limit")
    if reasons:
        raise PreviewOrientationAlignmentError(reasons)

    return PreviewOrientationAlignmentPlan(
        orientations_zyz_deg=orientations,
        target_quaternion_xyzw=target,
        total_rotation_delta_deg=float(total_delta),
        maximum_rotation_step_deg=float(maximum_step),
        acknowledged_command_span_steps=acknowledged_command_span_steps,
        maximum_acknowledged_rotation_span_deg=float(maximum_ack_span),
    )



def build_shortest_preview_orientation_alignment(
    command_history_mm_deg: np.ndarray,
    target_quaternion_xyzw: np.ndarray,
    *,
    maximum_steps: int,
    maximum_total_rotation_deg: float,
    maximum_rotation_step_deg: float,
    acknowledged_command_span_steps: int,
    maximum_acknowledged_rotation_span_deg: float,
) -> PreviewOrientationAlignmentPlan:
    """Build the shortest conservatively seeded admissible alignment plan.

    The quintic profile has a bounded peak slope. A four-times angular seed
    accounts conservatively for that peak and the two-command ACK span, then
    a small bounded exact search uses the authoritative validator.
    """

    if (
        not isinstance(maximum_steps, int)
        or isinstance(maximum_steps, bool)
        or maximum_steps < 1
    ):
        raise ValueError("maximum_steps must be a positive integer")
    history = np.asarray(command_history_mm_deg, dtype=np.float64)
    if (
        history.ndim != 2
        or history.shape[1] != 6
        or len(history) < acknowledged_command_span_steps
        or not np.all(np.isfinite(history))
    ):
        raise ValueError("command history is unavailable for shortest alignment")
    target = np.asarray(
        quaternion_normalized(target_quaternion_xyzw),
        dtype=np.float64,
    )
    total_delta = quaternion_angle_deg(
        doosan_zyz_deg_to_quaternion(history[-1, 3:6]),
        target,
    )
    limiting_step = min(
        _positive_finite(
            maximum_rotation_step_deg,
            "maximum_rotation_step_deg",
        ),
        _positive_finite(
            maximum_acknowledged_rotation_span_deg,
            "maximum_acknowledged_rotation_span_deg",
        ),
    )
    seeded_steps = max(1, int(np.ceil(4.0 * total_delta / limiting_step)))
    attempts = list(
        range(
            min(seeded_steps, maximum_steps),
            min(maximum_steps, seeded_steps + 8) + 1,
        )
    )
    if maximum_steps not in attempts:
        attempts.append(maximum_steps)
    last_reasons: tuple[str, ...] = ()
    for steps in dict.fromkeys(attempts):
        try:
            return build_preview_orientation_alignment(
                history,
                target,
                steps=steps,
                maximum_total_rotation_deg=maximum_total_rotation_deg,
                maximum_rotation_step_deg=maximum_rotation_step_deg,
                acknowledged_command_span_steps=acknowledged_command_span_steps,
                maximum_acknowledged_rotation_span_deg=(
                    maximum_acknowledged_rotation_span_deg
                ),
            )
        except PreviewOrientationAlignmentError as exc:
            last_reasons = exc.reasons
            if "preview_total_rotation_limit" in last_reasons:
                raise
    raise PreviewOrientationAlignmentError(
        (*last_reasons, "preview_alignment_duration_limit")
    )
