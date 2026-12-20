"""Generic non-blocking endpoint fallback for multi-stage Task-C V2.

The moving handoff window remains the primary path.  If it expires, this
coordinator keeps returning the prevalidated Bridge endpoint while a *fresh*
successor request is prepared asynchronously.  A successor can take over only
after the same prefix/crossfade admission used by the moving V2 path passes.

This module owns no ROS objects and performs no blocking waits.  The caller is
responsible for sending every returned 7D action through the existing
LeRobot -> MUX -> safety -> ServoL path and for supplying acknowledged state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from offline_tools.task_c_bridge_v0.live_transition import pose_delta_metrics
from offline_tools.task_c_bridge_v0.runtime_policy import PolicyChunk
from quest_a0509_teleop.doosan_orientation import (
    doosan_zyz_deg_to_quaternion,
    quaternion_angle_deg,
)

from .async_successor import AsyncSuccessorController, SuccessorResult
from .compatibility import HandoffCompatibilityEvaluator, PrefixAdmission
from .models import EpisodeHandoffManifest
from .preview_orientation_alignment import (
    PreviewOrientationAlignmentError,
    PreviewOrientationAlignmentPlan,
    build_shortest_preview_orientation_alignment,
)
from .soft_handoff import SoftHandoffPlan, build_soft_handoff


class EndpointFallbackState(str, Enum):
    HOLDING_ENDPOINT = "HOLDING_ENDPOINT"
    ENDPOINT_SETTLED = "ENDPOINT_SETTLED"
    B_SHADOW_PENDING = "B_SHADOW_PENDING"
    B_PREFIX_ADMISSION = "B_PREFIX_ADMISSION"
    ORIENTATION_ALIGN = "ORIENTATION_ALIGN"
    SOFT_HANDOFF = "SOFT_HANDOFF"
    RUN_B = "RUN_B"
    FAILED_HOLD = "FAILED_HOLD"


@dataclass(frozen=True)
class EndpointFallbackConfig:
    control_hz: float
    settle_position_tolerance_mm: float
    settle_velocity_tolerance_mm_s: float
    settle_min_hold_s: float
    settle_timeout_s: float
    total_timeout_s: float
    request_retry_interval_steps: int
    crossfade_steps: int
    enable_preview_orientation_realign: bool = False
    preview_window_results: int = 4
    preview_required_inliers: int = 3
    preview_orientation_stability_deg: float = 2.0
    preview_max_total_rotation_deg: float = 45.0
    preview_max_realignments: int = 2
    preview_max_alignment_duration_s: float = 6.0
    settle_orientation_tolerance_deg: float = 1.25

    def __post_init__(self) -> None:
        positive = (
            self.control_hz,
            self.settle_position_tolerance_mm,
            self.settle_velocity_tolerance_mm_s,
            self.settle_min_hold_s,
            self.settle_timeout_s,
            self.total_timeout_s,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("endpoint fallback timing/limits must be positive")
        if self.settle_timeout_s > self.total_timeout_s:
            raise ValueError("settle_timeout_s cannot exceed total_timeout_s")
        for name in (
            "request_retry_interval_steps",
            "crossfade_steps",
            "preview_window_results",
            "preview_required_inliers",
            "preview_max_realignments",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.enable_preview_orientation_realign, bool):
            raise ValueError("preview orientation realign flag must be boolean")
        if self.preview_required_inliers > self.preview_window_results:
            raise ValueError("preview inliers cannot exceed the result window")
        for name, value in (
            (
                "preview_orientation_stability_deg",
                self.preview_orientation_stability_deg,
            ),
            (
                "preview_max_total_rotation_deg",
                self.preview_max_total_rotation_deg,
            ),
            (
                "preview_max_alignment_duration_s",
                self.preview_max_alignment_duration_s,
            ),
            (
                "settle_orientation_tolerance_deg",
                self.settle_orientation_tolerance_deg,
            ),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.preview_orientation_stability_deg > 180.0:
            raise ValueError("preview orientation stability cannot exceed 180")
        if self.preview_max_total_rotation_deg > 180.0:
            raise ValueError("preview total rotation cannot exceed 180")
        if (
            self.preview_orientation_stability_deg
            > self.preview_max_total_rotation_deg
        ):
            raise ValueError(
                "preview stability cannot exceed total rotation limit"
            )


@dataclass(frozen=True)
class EndpointFallbackEvent:
    timestamp_s: float
    state: str
    event: str
    details: dict[str, Any]


@dataclass(frozen=True)
class EndpointFallbackCommand:
    action: np.ndarray | None
    source: str
    state: EndpointFallbackState
    crossfade_weight: float | None = None
    successor_generation: int | None = None
    transition_to_b_after_commit: bool = False
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.action is None:
            return
        action = np.asarray(self.action, dtype=np.float64)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError("endpoint fallback command must be finite 7D")
        object.__setattr__(self, "action", action.copy())


@dataclass(frozen=True)
class _EndpointPrefixCandidate:
    selection_score: float
    splice_index: int
    soft_plan: SoftHandoffPlan
    admission: PrefixAdmission


@dataclass(frozen=True)
class _EndpointOrientationCandidate:
    generation: int
    splice_index: int
    target_quaternion_xyzw: np.ndarray
    total_rotation_delta_deg: float
    admission: PrefixAdmission

    def __post_init__(self) -> None:
        target = np.asarray(self.target_quaternion_xyzw, dtype=np.float64)
        if target.shape != (4,) or not np.all(np.isfinite(target)):
            raise ValueError("endpoint orientation target must be finite [4]")
        object.__setattr__(self, "target_quaternion_xyzw", target.copy())


_ORIENTATION_ONLY_FAILURES = frozenset(
    {
        "first_rotation_delta",
        "crossfade_rotation_step",
        "crossfade_acknowledged_rotation_span",
    }
)


class MultiEndpointFallbackCoordinator:
    """Hold a Bridge endpoint while preparing a fresh successor non-blockingly."""

    def __init__(
        self,
        *,
        endpoint_action: np.ndarray,
        manifest: EpisodeHandoffManifest,
        config: EndpointFallbackConfig,
        successor: AsyncSuccessorController,
        evaluator: HandoffCompatibilityEvaluator,
        started_s: float,
        moving_failure_reason: str,
        event_callback: Callable[[EndpointFallbackEvent], None] | None = None,
    ) -> None:
        endpoint = np.asarray(endpoint_action, dtype=np.float64)
        if endpoint.shape != (7,) or not np.all(np.isfinite(endpoint)):
            raise ValueError("endpoint_action must be finite shape (7,)")
        endpoint = endpoint.copy()
        endpoint[6] = 1.0 if endpoint[6] >= 0.5 else 0.0
        if successor.inflight_generation is not None:
            raise ValueError("moving-window successor generation was not invalidated")
        self.endpoint_action = endpoint
        self.manifest = manifest
        self.config = config
        self.successor = successor
        self.evaluator = evaluator
        self.started_s = float(started_s)
        self.moving_failure_reason = str(moving_failure_reason)
        self.event_callback = event_callback
        self.state = EndpointFallbackState.HOLDING_ENDPOINT
        self.events: list[EndpointFallbackEvent] = []
        self._settled_since_s: float | None = None
        self._tick_index = 0
        self._last_request_tick: int | None = None
        self._request_count = 0
        self._rejection_count = 0
        self._last_admission: PrefixAdmission | None = None
        self._ready_chunk: PolicyChunk | None = None
        self._soft_plan: SoftHandoffPlan | None = None
        self._soft_index = 0
        self._failure_reason: str | None = None
        self._takeover_timestamp_s: float | None = None
        self._last_settle_metrics: dict[str, Any] = {}
        self._settle_phase_started_s = self.started_s
        self._orientation_samples: deque[
            _EndpointOrientationCandidate | None
        ] = deque(maxlen=self.config.preview_window_results)
        self._orientation_alignment_plan: (
            PreviewOrientationAlignmentPlan | None
        ) = None
        self._orientation_alignment_index = 0
        self._orientation_alignment_generation: int | None = None
        self._orientation_alignment_splice_index: int | None = None
        self._orientation_realignments = 0
        self._orientation_cumulative_rotation_deg = 0.0
        self._ready_splice_index = 0
        self._event(
            self.started_s,
            "endpoint_hold_started",
            endpoint_action=self.endpoint_action.tolist(),
            moving_failure_reason=self.moving_failure_reason,
            stale_moving_generation_invalidated=True,
            preview_orientation_realign={
                "enabled": self.config.enable_preview_orientation_realign,
                "window_results": self.config.preview_window_results,
                "required_inliers": self.config.preview_required_inliers,
                "stability_deg": self.config.preview_orientation_stability_deg,
                "max_total_rotation_deg": (
                    self.config.preview_max_total_rotation_deg
                ),
            },
        )

    @property
    def last_admission(self) -> PrefixAdmission | None:
        return self._last_admission

    @property
    def failure_reason(self) -> str | None:
        return self._failure_reason

    def _event(self, timestamp_s: float, event: str, **details: Any) -> None:
        value = EndpointFallbackEvent(
            timestamp_s=float(timestamp_s),
            state=self.state.value,
            event=event,
            details=details,
        )
        self.events.append(value)
        if self.event_callback is not None:
            self.event_callback(value)

    def _set_state(
        self,
        state: EndpointFallbackState,
        timestamp_s: float,
        *,
        reason: str,
    ) -> None:
        previous = self.state
        self.state = state
        self._event(
            timestamp_s,
            "state_transition",
            previous=previous.value,
            current=state.value,
            reason=reason,
        )

    def _hold_command(self) -> EndpointFallbackCommand:
        return EndpointFallbackCommand(
            self.endpoint_action,
            "ENDPOINT_HOLD_V2",
            self.state,
            successor_generation=self.successor.inflight_generation,
        )

    def _fail(self, timestamp_s: float, reason: str) -> EndpointFallbackCommand:
        self.successor.invalidate()
        self._failure_reason = str(reason)
        self._set_state(
            EndpointFallbackState.FAILED_HOLD,
            timestamp_s,
            reason=reason,
        )
        self._event(
            timestamp_s,
            "endpoint_fallback_fail_closed",
            failure_reason=reason,
            settle_metrics=dict(self._last_settle_metrics),
        )
        return EndpointFallbackCommand(
            None,
            "FAIL_CLOSED_HOLD_REQUIRED",
            self.state,
            failure_reason=reason,
        )

    def _settle_metrics(
        self,
        *,
        actual_pose_mm_deg: np.ndarray,
        acknowledged_pose_mm_deg: np.ndarray,
        actual_velocity_mm_s: np.ndarray,
    ) -> dict[str, Any]:
        actual = np.asarray(actual_pose_mm_deg, dtype=np.float64)
        acknowledged = np.asarray(acknowledged_pose_mm_deg, dtype=np.float64)
        velocity = np.asarray(actual_velocity_mm_s, dtype=np.float64)
        if actual.shape != (6,) or not np.all(np.isfinite(actual)):
            raise ValueError("actual endpoint pose must be finite 6D")
        if acknowledged.shape != (6,) or not np.all(np.isfinite(acknowledged)):
            raise ValueError("acknowledged endpoint pose must be finite 6D")
        if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
            raise ValueError("actual endpoint velocity must be finite XYZ")
        actual_position, actual_rotation = pose_delta_metrics(
            actual,
            self.endpoint_action[:6],
        )
        acknowledged_position, acknowledged_rotation = pose_delta_metrics(
            acknowledged,
            self.endpoint_action[:6],
        )
        speed = float(np.linalg.norm(velocity))
        orientation_within = bool(
            not self.config.enable_preview_orientation_realign
            or (
                actual_rotation
                <= self.config.settle_orientation_tolerance_deg
                and acknowledged_rotation
                <= self.config.settle_orientation_tolerance_deg
            )
        )
        within = bool(
            actual_position <= self.config.settle_position_tolerance_mm
            and acknowledged_position <= self.config.settle_position_tolerance_mm
            and speed <= self.config.settle_velocity_tolerance_mm_s
            and orientation_within
        )
        return {
            "actual_position_error_mm": float(actual_position),
            "actual_rotation_error_deg": float(actual_rotation),
            "acknowledged_position_error_mm": float(acknowledged_position),
            "acknowledged_rotation_error_deg": float(acknowledged_rotation),
            "actual_speed_mm_s": speed,
            "orientation_within_settle_limit": orientation_within,
            "within_settle_limits": within,
        }

    def _v20_prefix_candidates(
        self,
        chunk: PolicyChunk,
        *,
        history: np.ndarray,
        timestamp_s: float,
    ) -> tuple[
        _EndpointPrefixCandidate | None,
        _EndpointOrientationCandidate | None,
    ]:
        valid_candidates: list[_EndpointPrefixCandidate] = []
        orientation_candidates: list[_EndpointOrientationCandidate] = []
        rejected: list[PrefixAdmission] = []
        indices = self.evaluator.splice_selector.candidate_indices(
            chunk,
            prefix_steps=max(
                self.evaluator.prefix_steps,
                self.config.crossfade_steps + 1,
            ),
        )
        remaining_rotation = max(
            0.0,
            self.config.preview_max_total_rotation_deg
            - self._orientation_cumulative_rotation_deg,
        )
        endpoint_quaternion = doosan_zyz_deg_to_quaternion(
            self.endpoint_action[3:6]
        )
        for splice_index in indices:
            successor_actions = chunk.actions[splice_index:]
            if len(successor_actions) < self.config.crossfade_steps:
                continue
            bridge_actions = np.repeat(
                self.endpoint_action[None, :],
                self.config.crossfade_steps,
                axis=0,
            )
            plan = build_soft_handoff(
                bridge_actions,
                successor_actions,
                steps=self.config.crossfade_steps,
                held_gripper_target=float(self.endpoint_action[6]),
            )
            continuation_index = splice_index + self.config.crossfade_steps
            post_crossfade_action = (
                chunk.actions[continuation_index]
                if len(chunk.actions) > continuation_index
                else None
            )
            admission = self.evaluator.evaluate_prefix(
                chunk,
                bridge_reference_action=self.endpoint_action,
                bridge_velocity_mm_s=np.zeros(3, dtype=np.float64),
                expected_semantic=self.manifest.successor.semantic,
                soft_handoff_plan=plan,
                command_history_mm_deg=history,
                post_crossfade_action=post_crossfade_action,
                splice_index=splice_index,
            )
            score = (
                admission.dynamics.first_xyz_delta_mm
                + admission.dynamics.first_rotation_delta_deg
                + 0.01
                * admission.dynamics.bridge_prefix_velocity_mismatch_mm_s
            )
            target_quaternion = np.asarray(
                doosan_zyz_deg_to_quaternion(
                    chunk.actions[splice_index, 3:6]
                ),
                dtype=np.float64,
            )
            rotation_delta = quaternion_angle_deg(
                endpoint_quaternion,
                target_quaternion,
            )
            reasons = frozenset(admission.failure_reasons)
            orientation_only = bool(
                not admission.valid
                and admission.gripper_compatible
                and reasons
                and reasons.issubset(_ORIENTATION_ONLY_FAILURES)
                and rotation_delta > 1.0e-3
                and rotation_delta <= remaining_rotation + 1.0e-9
            )
            self._event(
                timestamp_s,
                "endpoint_act_b_splice_candidate",
                generation=chunk.generation,
                splice_index=splice_index,
                compatibility="PASS" if admission.valid else "FAIL",
                selection_score=score if admission.valid else None,
                orientation_realign_eligible=orientation_only,
                total_rotation_delta_deg=rotation_delta,
                remaining_rotation_budget_deg=remaining_rotation,
                admission=admission.record(),
            )
            if admission.valid:
                valid_candidates.append(
                    _EndpointPrefixCandidate(
                        selection_score=float(score),
                        splice_index=splice_index,
                        soft_plan=plan,
                        admission=admission,
                    )
                )
                continue
            rejected.append(admission)
            if orientation_only:
                orientation_candidates.append(
                    _EndpointOrientationCandidate(
                        generation=chunk.generation,
                        splice_index=splice_index,
                        target_quaternion_xyzw=target_quaternion,
                        total_rotation_delta_deg=float(rotation_delta),
                        admission=admission,
                    )
                )

        direct = (
            min(
                valid_candidates,
                key=lambda value: (
                    value.selection_score,
                    value.splice_index,
                ),
            )
            if valid_candidates
            else None
        )
        orientation = (
            min(
                orientation_candidates,
                key=lambda value: (
                    value.total_rotation_delta_deg,
                    value.splice_index,
                ),
            )
            if orientation_candidates
            else None
        )
        selected_admission = (
            direct.admission
            if direct is not None
            else (
                orientation.admission
                if orientation is not None
                else (rejected[0] if rejected else None)
            )
        )
        self._last_admission = selected_admission
        self._event(
            timestamp_s,
            "endpoint_act_b_prefix_admission",
            generation=chunk.generation,
            splice_candidates=list(indices),
            selected_splice_index=(
                None if direct is None else direct.splice_index
            ),
            orientation_candidate_splice_index=(
                None if orientation is None else orientation.splice_index
            ),
            compatibility=(
                "PASS"
                if selected_admission is not None
                and selected_admission.valid
                else "FAIL"
            ),
            admission=(
                None
                if selected_admission is None
                else selected_admission.record()
            ),
        )
        return direct, orientation

    def _orientation_consensus(
        self,
        candidate: _EndpointOrientationCandidate | None,
        *,
        timestamp_s: float,
    ) -> _EndpointOrientationCandidate | None:
        self._orientation_samples.append(candidate)
        window = tuple(self._orientation_samples)
        best: tuple[
            int,
            float,
            int,
            _EndpointOrientationCandidate,
            tuple[_EndpointOrientationCandidate, ...],
        ] | None = None
        if len(window) >= self.config.preview_window_results:
            samples = tuple(item for item in window if item is not None)
            for center in samples:
                inliers = tuple(
                    item
                    for item in samples
                    if item.splice_index == center.splice_index
                    and quaternion_angle_deg(
                        center.target_quaternion_xyzw,
                        item.target_quaternion_xyzw,
                    )
                    <= self.config.preview_orientation_stability_deg
                    + 1.0e-9
                )
                if len(inliers) < self.config.preview_required_inliers:
                    continue
                dispersion = max(
                    quaternion_angle_deg(
                        center.target_quaternion_xyzw,
                        item.target_quaternion_xyzw,
                    )
                    for item in inliers
                )
                rank = (
                    -len(inliers),
                    float(dispersion),
                    -center.generation,
                    center,
                    inliers,
                )
                if best is None or rank[:3] < best[:3]:
                    best = rank

        chosen = None if best is None else best[3]
        inliers = () if best is None else best[4]
        self._event(
            timestamp_s,
            "endpoint_preview_orientation_consensus",
            window_size=len(window),
            required_window_size=self.config.preview_window_results,
            valid_sample_count=sum(item is not None for item in window),
            required_inliers=self.config.preview_required_inliers,
            stability_limit_deg=self.config.preview_orientation_stability_deg,
            sample_generations=[
                None if item is None else item.generation for item in window
            ],
            sample_splice_indices=[
                None if item is None else item.splice_index for item in window
            ],
            consensus_ready=chosen is not None,
            consensus_generation=(
                None if chosen is None else chosen.generation
            ),
            consensus_splice_index=(
                None if chosen is None else chosen.splice_index
            ),
            inlier_generations=[item.generation for item in inliers],
            consensus_quaternion_xyzw=(
                None
                if chosen is None
                else chosen.target_quaternion_xyzw.tolist()
            ),
        )
        return chosen

    def _start_orientation_alignment(
        self,
        candidate: _EndpointOrientationCandidate,
        *,
        history: np.ndarray,
        timestamp_s: float,
    ) -> bool:
        if self._orientation_realignments >= self.config.preview_max_realignments:
            self._event(
                timestamp_s,
                "endpoint_preview_orientation_alignment_rejected",
                generation=candidate.generation,
                splice_index=candidate.splice_index,
                reasons=["preview_realign_count_limit"],
            )
            self._orientation_samples.clear()
            return False

        compatibility = self.evaluator.config
        compatibility.require_live_thresholds()
        assert compatibility.max_crossfade_rotation_step_deg is not None
        assert compatibility.max_acknowledged_rotation_span_deg is not None
        elapsed_s = timestamp_s - self.started_s
        reserve_s = (
            self.config.crossfade_steps / self.config.control_hz + 0.75
        )
        remaining_s = self.config.total_timeout_s - elapsed_s - reserve_s
        configured_steps = int(
            np.floor(
                self.config.preview_max_alignment_duration_s
                * self.config.control_hz
            )
        )
        available_steps = int(np.floor(max(0.0, remaining_s) * self.config.control_hz))
        maximum_steps = min(configured_steps, available_steps)
        remaining_rotation = (
            self.config.preview_max_total_rotation_deg
            - self._orientation_cumulative_rotation_deg
        )
        if maximum_steps < 1 or remaining_rotation <= 0.0:
            self._event(
                timestamp_s,
                "endpoint_preview_orientation_alignment_rejected",
                generation=candidate.generation,
                splice_index=candidate.splice_index,
                reasons=["preview_alignment_time_or_rotation_budget"],
                maximum_steps=maximum_steps,
                remaining_rotation_budget_deg=remaining_rotation,
            )
            self._orientation_samples.clear()
            return False
        try:
            plan = build_shortest_preview_orientation_alignment(
                history,
                candidate.target_quaternion_xyzw,
                maximum_steps=maximum_steps,
                maximum_total_rotation_deg=remaining_rotation,
                maximum_rotation_step_deg=(
                    compatibility.max_crossfade_rotation_step_deg
                ),
                acknowledged_command_span_steps=(
                    compatibility.acknowledged_command_span_steps
                ),
                maximum_acknowledged_rotation_span_deg=(
                    compatibility.max_acknowledged_rotation_span_deg
                ),
            )
        except (PreviewOrientationAlignmentError, ValueError) as exc:
            reasons = (
                list(exc.reasons)
                if isinstance(exc, PreviewOrientationAlignmentError)
                else [f"{type(exc).__name__}: {exc}"]
            )
            self._event(
                timestamp_s,
                "endpoint_preview_orientation_alignment_rejected",
                generation=candidate.generation,
                splice_index=candidate.splice_index,
                reasons=reasons,
                maximum_steps=maximum_steps,
                remaining_rotation_budget_deg=remaining_rotation,
            )
            self._orientation_samples.clear()
            return False

        self.successor.reject_ready()
        self._orientation_alignment_plan = plan
        self._orientation_alignment_index = 0
        self._orientation_alignment_generation = candidate.generation
        self._orientation_alignment_splice_index = candidate.splice_index
        self._orientation_realignments += 1
        self._orientation_cumulative_rotation_deg += plan.total_rotation_delta_deg
        self._orientation_samples.clear()
        self._settled_since_s = None
        self._set_state(
            EndpointFallbackState.ORIENTATION_ALIGN,
            timestamp_s,
            reason="stable_endpoint_preview_orientation",
        )
        self._event(
            timestamp_s,
            "endpoint_preview_orientation_alignment_committed",
            generation=candidate.generation,
            splice_index=candidate.splice_index,
            realignment_index=self._orientation_realignments,
            cumulative_rotation_deg=self._orientation_cumulative_rotation_deg,
            **plan.record(),
        )
        return True

    def _tick_orientation_alignment(
        self,
        timestamp_s: float,
    ) -> EndpointFallbackCommand:
        plan = self._orientation_alignment_plan
        if plan is None:
            raise RuntimeError("endpoint orientation alignment plan is missing")
        index = self._orientation_alignment_index
        action = self.endpoint_action.copy()
        action[3:6] = plan.orientations_zyz_deg[index]
        generation = self._orientation_alignment_generation
        self._orientation_alignment_index += 1
        final = self._orientation_alignment_index >= len(
            plan.orientations_zyz_deg
        )
        if final:
            self.endpoint_action[3:6] = action[3:6]
            self._orientation_alignment_plan = None
            self._orientation_alignment_index = 0
            self._settled_since_s = None
            self._settle_phase_started_s = float(timestamp_s)
            self._last_request_tick = None
            self._set_state(
                EndpointFallbackState.HOLDING_ENDPOINT,
                timestamp_s,
                reason="endpoint_orientation_alignment_complete",
            )
            self._event(
                timestamp_s,
                "endpoint_preview_orientation_alignment_completed",
                generation=generation,
                splice_index=self._orientation_alignment_splice_index,
                endpoint_action=self.endpoint_action.tolist(),
                cumulative_rotation_deg=self._orientation_cumulative_rotation_deg,
            )
        return EndpointFallbackCommand(
            action,
            "ENDPOINT_ORIENTATION_ALIGN_V20",
            EndpointFallbackState.ORIENTATION_ALIGN,
            successor_generation=generation,
        )

    def _process_v20_chunk(
        self,
        chunk: PolicyChunk,
        *,
        history: np.ndarray,
        timestamp_s: float,
    ) -> EndpointFallbackCommand:
        direct, orientation = self._v20_prefix_candidates(
            chunk,
            history=history,
            timestamp_s=timestamp_s,
        )
        if direct is not None:
            self._ready_chunk = chunk
            self._ready_splice_index = direct.splice_index
            self._soft_plan = direct.soft_plan
            self._soft_index = 0
            self._orientation_samples.clear()
            self._set_state(
                EndpointFallbackState.SOFT_HANDOFF,
                timestamp_s,
                reason="fresh_endpoint_B_prefix_compatible",
            )
            self._event(
                timestamp_s,
                "endpoint_soft_handoff_started",
                generation=chunk.generation,
                splice_index=direct.splice_index,
                crossfade_steps=self.config.crossfade_steps,
            )
            return self._tick_soft_handoff(timestamp_s)

        self.successor.reject_ready()
        self._last_request_tick = self._tick_index
        self._rejection_count += 1
        consensus = self._orientation_consensus(
            orientation,
            timestamp_s=timestamp_s,
        )
        if consensus is not None and self._start_orientation_alignment(
            consensus,
            history=history,
            timestamp_s=timestamp_s,
        ):
            return self._tick_orientation_alignment(timestamp_s)
        self._set_state(
            EndpointFallbackState.ENDPOINT_SETTLED,
            timestamp_s,
            reason=(
                "endpoint_orientation_consensus_pending"
                if orientation is not None
                else "endpoint_prefix_incompatible_non_orientation"
            ),
        )
        return self._hold_command()

    def tick(
        self,
        *,
        timestamp_s: float,
        actual_pose_mm_deg: np.ndarray,
        acknowledged_pose_mm_deg: np.ndarray,
        actual_velocity_mm_s: np.ndarray,
        command_history_mm_deg: np.ndarray,
        actual_semantic: Any,
        policy_input: Any,
        observation_timestamp_s: float,
    ) -> EndpointFallbackCommand:
        """Advance one fixed-rate decision without waiting for inference."""

        now_s = float(timestamp_s)
        self._tick_index += 1
        if self.state is EndpointFallbackState.SOFT_HANDOFF:
            return self._tick_soft_handoff(now_s)
        if self.state is EndpointFallbackState.RUN_B:
            return EndpointFallbackCommand(None, "ACT-B-OWNED", self.state)
        if self.state is EndpointFallbackState.FAILED_HOLD:
            return EndpointFallbackCommand(
                None,
                "FAIL_CLOSED_HOLD_REQUIRED",
                self.state,
                failure_reason=self._failure_reason,
            )
        if now_s - self.started_s > self.config.total_timeout_s:
            return self._fail(now_s, "endpoint_fallback_total_timeout")
        if self.state is EndpointFallbackState.ORIENTATION_ALIGN:
            return self._tick_orientation_alignment(now_s)

        metrics = self._settle_metrics(
            actual_pose_mm_deg=actual_pose_mm_deg,
            acknowledged_pose_mm_deg=acknowledged_pose_mm_deg,
            actual_velocity_mm_s=actual_velocity_mm_s,
        )
        self._last_settle_metrics = metrics
        if not metrics["within_settle_limits"]:
            if self._settled_since_s is not None:
                invalidated = self.successor.invalidate()
                self._event(
                    now_s,
                    "endpoint_settle_lost",
                    invalidated_generation=invalidated,
                    **metrics,
                )
            self._settled_since_s = None
            if now_s - self._settle_phase_started_s > self.config.settle_timeout_s:
                return self._fail(now_s, "bridge_endpoint_settle_timeout")
            if self.state is not EndpointFallbackState.HOLDING_ENDPOINT:
                self._set_state(
                    EndpointFallbackState.HOLDING_ENDPOINT,
                    now_s,
                    reason="endpoint_not_settled",
                )
            return self._hold_command()

        if self._settled_since_s is None:
            self._settled_since_s = now_s
            self._event(now_s, "endpoint_settle_candidate", **metrics)
        settled_elapsed_s = now_s - self._settled_since_s
        if settled_elapsed_s < self.config.settle_min_hold_s:
            return self._hold_command()
        if self.state is EndpointFallbackState.HOLDING_ENDPOINT:
            self._set_state(
                EndpointFallbackState.ENDPOINT_SETTLED,
                now_s,
                reason="continuous_endpoint_settle_confirmed",
            )
            self._event(
                now_s,
                "endpoint_settled",
                continuous_hold_s=settled_elapsed_s,
                **metrics,
            )

        outer_ready, outer_reasons, outer_metrics = self.evaluator.outer_ready(
            manifest=self.manifest,
            actual_semantic=actual_semantic,
            current_pose_mm_deg=np.asarray(actual_pose_mm_deg, dtype=np.float64),
        )
        retry_ready = bool(
            self._last_request_tick is None
            or self._tick_index - self._last_request_tick
            >= self.config.request_retry_interval_steps
        )
        if (
            outer_ready
            and retry_ready
            and self.successor.inflight_generation is None
        ):
            generation = self.successor.request(
                policy_input,
                observation_timestamp_s=observation_timestamp_s,
            )
            if generation is not None:
                self._last_request_tick = self._tick_index
                self._request_count += 1
                self._set_state(
                    EndpointFallbackState.B_SHADOW_PENDING,
                    now_s,
                    reason="fresh_endpoint_observation_ready",
                )
                self._event(
                    now_s,
                    "endpoint_act_b_shadow_requested",
                    generation=generation,
                    request_count=self._request_count,
                    observation_timestamp_s=observation_timestamp_s,
                    **outer_metrics,
                )
        elif not outer_ready:
            self._event(
                now_s,
                "endpoint_outer_not_ready",
                failure_reasons=list(outer_reasons),
                **outer_metrics,
            )

        result = self.successor.poll(now_s=now_s)
        if result.status in {"idle", "pending"}:
            return self._hold_command()
        self._event_successor_result(now_s, result)
        if result.chunk is None:
            if self.config.enable_preview_orientation_realign:
                self._orientation_consensus(
                    None,
                    timestamp_s=now_s,
                )
            self._last_request_tick = self._tick_index
            if self.state is not EndpointFallbackState.ENDPOINT_SETTLED:
                self._set_state(
                    EndpointFallbackState.ENDPOINT_SETTLED,
                    now_s,
                    reason="fresh_successor_result_unavailable",
                )
            return self._hold_command()

        chunk = result.chunk
        history = np.asarray(command_history_mm_deg, dtype=np.float64)
        if history.shape != (2, 6) or not np.all(np.isfinite(history)):
            self.successor.reject_ready()
            self._last_request_tick = self._tick_index
            self._rejection_count += 1
            self._set_state(
                EndpointFallbackState.ENDPOINT_SETTLED,
                now_s,
                reason="acknowledged_command_history_unavailable",
            )
            self._event(
                now_s,
                "endpoint_command_history_unavailable",
                command_history_shape=list(history.shape),
            )
            return self._hold_command()

        self._set_state(
            EndpointFallbackState.B_PREFIX_ADMISSION,
            now_s,
            reason="fresh_endpoint_successor_chunk_ready",
        )
        if self.config.enable_preview_orientation_realign:
            return self._process_v20_chunk(
                chunk,
                history=history,
                timestamp_s=now_s,
            )
        bridge_actions = np.repeat(
            self.endpoint_action[None, :],
            self.config.crossfade_steps,
            axis=0,
        )
        plan = build_soft_handoff(
            bridge_actions,
            chunk.actions,
            steps=self.config.crossfade_steps,
            held_gripper_target=float(self.endpoint_action[6]),
        )
        continuation_index = self.config.crossfade_steps
        post_crossfade_action = (
            chunk.actions[continuation_index]
            if len(chunk.actions) > continuation_index
            else None
        )
        admission = self.evaluator.evaluate_prefix(
            chunk,
            bridge_reference_action=self.endpoint_action,
            bridge_velocity_mm_s=np.zeros(3, dtype=np.float64),
            expected_semantic=self.manifest.successor.semantic,
            soft_handoff_plan=plan,
            command_history_mm_deg=history,
            post_crossfade_action=post_crossfade_action,
        )
        self._last_admission = admission
        self._event(
            now_s,
            "endpoint_act_b_prefix_admission",
            generation=chunk.generation,
            compatibility="PASS" if admission.valid else "FAIL",
            admission=admission.record(),
        )
        if not admission.valid:
            self.successor.reject_ready()
            self._last_request_tick = self._tick_index
            self._rejection_count += 1
            self._set_state(
                EndpointFallbackState.ENDPOINT_SETTLED,
                now_s,
                reason="endpoint_prefix_incompatible",
            )
            return self._hold_command()

        self._ready_chunk = chunk
        self._ready_splice_index = 0
        self._soft_plan = plan
        self._soft_index = 0
        self._set_state(
            EndpointFallbackState.SOFT_HANDOFF,
            now_s,
            reason="fresh_endpoint_B_prefix_compatible",
        )
        self._event(
            now_s,
            "endpoint_soft_handoff_started",
            generation=chunk.generation,
            crossfade_steps=self.config.crossfade_steps,
        )
        return self._tick_soft_handoff(now_s)

    def _event_successor_result(
        self,
        timestamp_s: float,
        result: SuccessorResult,
    ) -> None:
        details: dict[str, Any] = {
            "status": result.status,
            "generation": result.generation,
            "stale": result.stale,
            "failure_reason": result.failure_reason,
        }
        if result.chunk is not None:
            chunk = result.chunk
            details.update(
                {
                    "request_timestamp_s": chunk.request_timestamp_s,
                    "observation_timestamp_s": chunk.observation_timestamp_s,
                    "completion_timestamp_s": chunk.completed_timestamp_s,
                    "total_preparation_latency_ms": (
                        chunk.request_to_completion_latency_s * 1000.0
                    ),
                }
            )
        if result.backend_timing is not None:
            details["backend_stage_timing"] = result.backend_timing.record_ms()
        self._event(timestamp_s, "endpoint_act_b_shadow_result", **details)

    def _tick_soft_handoff(self, timestamp_s: float) -> EndpointFallbackCommand:
        assert self._soft_plan is not None
        assert self._ready_chunk is not None
        index = self._soft_index
        action = self._soft_plan.actions[index]
        weight = float(self._soft_plan.weights[index])
        self._soft_index += 1
        final = self._soft_index >= len(self._soft_plan.actions)
        if final:
            self.successor.activate_ready(
                self._ready_chunk,
                skip_actions=(
                    self._ready_splice_index
                    + self._soft_plan.b_actions_consumed
                ),
            )
            self._takeover_timestamp_s = float(timestamp_s)
            self._set_state(
                EndpointFallbackState.RUN_B,
                timestamp_s,
                reason="endpoint_crossfade_complete",
            )
            self._event(
                timestamp_s,
                "endpoint_act_b_full_takeover",
                generation=self._ready_chunk.generation,
                crossfade_steps=self._soft_plan.b_actions_consumed,
            )
        return EndpointFallbackCommand(
            action,
            "ENDPOINT_SOFT_HANDOFF_V2",
            EndpointFallbackState.SOFT_HANDOFF,
            crossfade_weight=weight,
            successor_generation=self._ready_chunk.generation,
            transition_to_b_after_commit=final,
        )

    def record(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "moving_failure_reason": self.moving_failure_reason,
            "endpoint_action": self.endpoint_action.tolist(),
            "started_s": self.started_s,
            "takeover_timestamp_s": self._takeover_timestamp_s,
            "request_count": self._request_count,
            "rejection_count": self._rejection_count,
            "failure_reason": self._failure_reason,
            "orientation_realign": {
                "enabled": self.config.enable_preview_orientation_realign,
                "realignment_count": self._orientation_realignments,
                "cumulative_rotation_deg": (
                    self._orientation_cumulative_rotation_deg
                ),
                "alignment_active": (
                    self._orientation_alignment_plan is not None
                ),
                "consensus_window_fill": len(self._orientation_samples),
            },
            "settle_metrics": dict(self._last_settle_metrics),
            "last_admission": (
                None
                if self._last_admission is None
                else self._last_admission.record()
            ),
            "config": asdict(self.config),
        }
