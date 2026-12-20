#!/usr/bin/env python3
"""Loopback-only planner and guarded Multi-V2 control server.

The static browser planner remains useful for visualization, but it is never
trusted for execution.  Every POST /api/plan request is reconstructed as the
project's immutable WorldState and rerun through the authoritative Python
Level-2 UCS implementation.  Robot motion is opt-in at server startup and is
delegated to the existing external MUX/Live gate; this server never publishes
30 Hz robot commands.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse


GUI_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(
    os.environ.get(
        "A0509_PROJECT_ROOT",
        str(GUI_ROOT.parent),
    )
).expanduser().resolve()
PACKAGE_ROOT = PROJECT_ROOT / "src/lerobot_robot_doosan_a0509"
QUEST_PACKAGE_ROOT = PROJECT_ROOT / "src/quest_a0509_teleop"
for value in (str(PROJECT_ROOT), str(PACKAGE_ROOT), str(QUEST_PACKAGE_ROOT)):
    if value not in sys.path:
        sys.path.insert(0, value)

from lerobot_robot_doosan_a0509.interior_policy.catalog import (  # noqa: E402
    LoadedOperatorCatalog,
    load_operator_catalog,
)
from lerobot_robot_doosan_a0509.interior_policy.episode_control import (  # noqa: E402
    EpisodePlanDecision,
    EpisodePlanRequest,
    compile_episode_decision,
    decision_fingerprint,
    plan_level2_episode,
)
from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import (  # noqa: E402
    EdgeRuntimeRegistry,
)
from lerobot_robot_doosan_a0509.interior_policy.web_runtime_manifest import (  # noqa: E402
    build_web_runtime_support_manifest,
)
from lerobot_robot_doosan_a0509.task_c_handoff.multi_stage import (  # noqa: E402
    MultiStagePlan,
)
from lerobot_robot_doosan_a0509.task_c_handoff.models import (  # noqa: E402
    SUPPORTED_BRIDGE_TRANSITION_PROFILE_IDS,
    V18_FIXED_BRIDGE_TRANSITION_PROFILE_ID,
    V19_PREVIEW_ORIENTATION_TRANSITION_PROFILE_ID,
    V20_ENDPOINT_CONSENSUS_TRANSITION_PROFILE_ID,
)
from lerobot_robot_doosan_a0509.task_c_handoff.runtime_command_profile import (  # noqa: E402
    LEGACY_RUNTIME_COMMAND_PROFILE_ID,
    RuntimeCommandProfile,
    get_runtime_command_profile,
)


CATALOG_PATH = Path(
    os.environ.get(
        "A0509_OPERATOR_CATALOG",
        str(
            PROJECT_ROOT
            / "config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json"
        ),
    )
).expanduser().resolve()
REGISTRY_PATH = Path(
    os.environ.get(
        "A0509_EDGE_REGISTRY",
        str(
            PROJECT_ROOT
            / "docs/artifacts/"
            "t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14/"
            "edge_registry_level2_spatial_v29.json"
        ),
    )
).expanduser().resolve()
RUNTIME_TEMPLATE_PATH = (
    PROJECT_ROOT
    / "docs/artifacts/task_c_t2_t3_floor_to_floor_v2_2026-08-25/"
    "v2_fail_closed_support_runtime_manifest_t2_t3.json"
)
RUNS_ROOT = Path(
    os.environ.get("A0509_WEB_RUNS_ROOT", str(PROJECT_ROOT / "outputs/web_runs"))
).expanduser().resolve()

MOTION_AUTHORIZATION = "I_ACKNOWLEDGE_A0509_REAL_ROBOT_MOTION"
PREP_AUTHORIZATION = "I_CONFIRM_A0509_WORKSPACE_CLEAR_FOR_PREP"
MAX_REQUEST_BYTES = 1024 * 1024
PREFLIGHT_VALID_S = 120.0
PREP_VALID_S = 600.0
MIN_RUNTIME_DURATION_S = 30
MAX_RUNTIME_DURATION_S = 3600
MAX_WHOLE_POLICY_DURATION_EXTENSION_S = 300.0

WHOLE_POLICY_IDS = ("T1", "T2", "T3", "T4", "T7", "T8", "T9")
WHOLE_POLICY_PROCESS_DURATION_S = 900
WHOLE_POLICY_INITIAL_SETUP = {
    "T1": "blue block=black_table, white container=closed, gripper=open, common prep pose",
    "T2": "blue block=left_floor, gripper=open, common prep pose; preserve the compared task's drawer/container state",
    "T3": "blue block=black_table at the T2 destination region, gripper=open, common prep pose",
    "T4": "blue block=black_table, drawer=closed, gripper=open, common prep pose",
    "T7": "blue block=drawer_top, gripper=open, common prep pose; preserve white container=closed for Task D",
    "T8": "two blue blocks assembled on black_table; moving target is the top block; gripper=open, common prep pose",
    "T9": "moving blue block=black_table at the T8 destination region; support block remains on black_table for Task B; gripper=open, common prep pose",
}
WHOLE_POLICY_BAG_TOPICS = (
    "/rt_topic/actual_tcp_position",
    "/vr/live_robot_output_enabled",
    "/control/source",
    "/control/selected_command_valid",
    "/control/lerobot/target_posx",
    "/control/lerobot/policy_queue_ready",
    "/control/lerobot/gripper_target",
    "/control/lerobot/diffusion_gripper_raw",
    "/vr/safe_posx",
    "/vr/commanded_posx",
    "/jrt_gripper/cmd",
    "/jrt_gripper/commanded_state",
    "/jrt_gripper/completed_command",
    "/jrt_gripper/driver_busy",
    "/jrt_gripper/last_command_ok",
    "/rosout",
)


def _json_file(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _tail(path: Path | None, limit: int = 160) -> list[str]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        return list(deque((line.rstrip("\n") for line in stream), maxlen=limit))


def _bounded_int(value: Any, *, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if str(value).strip() != str(parsed) and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return parsed


def _bounded_float(
    value: Any,
    *,
    name: str,
    minimum_exclusive: float,
    maximum: float,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not minimum_exclusive < parsed <= maximum:
        raise ValueError(
            f"{name} must be in ({minimum_exclusive}, {maximum}]"
        )
    return parsed


def _whole_policy_duration_extension_s() -> float:
    name = "A0509_WHOLE_POLICY_DURATION_EXTENSION_S"
    raw = os.environ.get(name, "0")
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not 0.0 <= parsed <= MAX_WHOLE_POLICY_DURATION_EXTENSION_S:
        raise ValueError(
            f"{name} must be in [0, "
            f"{MAX_WHOLE_POLICY_DURATION_EXTENSION_S}]"
        )
    return parsed


def _bridge_transition_profile_from_environment() -> dict[str, Any]:
    profile_id = os.environ.get(
        "A0509_BRIDGE_TRANSITION_PROFILE_ID",
        V18_FIXED_BRIDGE_TRANSITION_PROFILE_ID,
    ).strip()
    if profile_id not in SUPPORTED_BRIDGE_TRANSITION_PROFILE_IDS:
        supported = ", ".join(sorted(SUPPORTED_BRIDGE_TRANSITION_PROFILE_IDS))
        raise ValueError(
            f"unsupported A0509_BRIDGE_TRANSITION_PROFILE_ID={profile_id!r}; "
            f"expected one of: {supported}"
        )
    preview_consistent_default = (
        "3"
        if profile_id == V20_ENDPOINT_CONSENSUS_TRANSITION_PROFILE_ID
        else "2"
    )
    preview_stability_default = (
        "2.0"
        if profile_id == V20_ENDPOINT_CONSENSUS_TRANSITION_PROFILE_ID
        else "5.0"
    )
    preview_window_steps = _bounded_int(
        os.environ.get("A0509_BRIDGE_PREVIEW_WINDOW_STEPS", "120"),
        name="A0509_BRIDGE_PREVIEW_WINDOW_STEPS",
        minimum=1,
        maximum=10000,
    )
    consistent_results = _bounded_int(
        os.environ.get(
            "A0509_BRIDGE_PREVIEW_CONSISTENT_RESULTS",
            preview_consistent_default,
        ),
        name="A0509_BRIDGE_PREVIEW_CONSISTENT_RESULTS",
        minimum=1,
        maximum=100,
    )
    stability_deg = _bounded_float(
        os.environ.get(
            "A0509_BRIDGE_PREVIEW_ORIENTATION_STABILITY_DEG",
            preview_stability_default,
        ),
        name="A0509_BRIDGE_PREVIEW_ORIENTATION_STABILITY_DEG",
        minimum_exclusive=0.0,
        maximum=180.0,
    )
    max_total_rotation_deg = _bounded_float(
        os.environ.get(
            "A0509_BRIDGE_PREVIEW_MAX_TOTAL_ROTATION_DEG", "45.0"
        ),
        name="A0509_BRIDGE_PREVIEW_MAX_TOTAL_ROTATION_DEG",
        minimum_exclusive=0.0,
        maximum=180.0,
    )
    if stability_deg > max_total_rotation_deg:
        raise ValueError(
            "A0509_BRIDGE_PREVIEW_ORIENTATION_STABILITY_DEG must not exceed "
            "A0509_BRIDGE_PREVIEW_MAX_TOTAL_ROTATION_DEG"
        )
    result = {
        "profile_id": profile_id,
        "preview_orientation_enabled": (
            profile_id
            in {
                V19_PREVIEW_ORIENTATION_TRANSITION_PROFILE_ID,
                V20_ENDPOINT_CONSENSUS_TRANSITION_PROFILE_ID,
            }
        ),
        "preview_window_steps": preview_window_steps,
        "consistent_results": consistent_results,
        "orientation_stability_deg": stability_deg,
        "max_total_rotation_deg": max_total_rotation_deg,
        "rollback_profile_id": V18_FIXED_BRIDGE_TRANSITION_PROFILE_ID,
    }
    if profile_id == V20_ENDPOINT_CONSENSUS_TRANSITION_PROFILE_ID:
        endpoint_window = _bounded_int(
            os.environ.get("A0509_ENDPOINT_PREVIEW_WINDOW_RESULTS", "4"),
            name="A0509_ENDPOINT_PREVIEW_WINDOW_RESULTS",
            minimum=1,
            maximum=100,
        )
        endpoint_inliers = _bounded_int(
            os.environ.get("A0509_ENDPOINT_PREVIEW_REQUIRED_INLIERS", "3"),
            name="A0509_ENDPOINT_PREVIEW_REQUIRED_INLIERS",
            minimum=1,
            maximum=100,
        )
        if endpoint_inliers > endpoint_window:
            raise ValueError(
                "A0509_ENDPOINT_PREVIEW_REQUIRED_INLIERS must not exceed "
                "A0509_ENDPOINT_PREVIEW_WINDOW_RESULTS"
            )
        endpoint_stability = _bounded_float(
            os.environ.get(
                "A0509_ENDPOINT_PREVIEW_ORIENTATION_STABILITY_DEG", "2.0"
            ),
            name="A0509_ENDPOINT_PREVIEW_ORIENTATION_STABILITY_DEG",
            minimum_exclusive=0.0,
            maximum=180.0,
        )
        endpoint_max_total = _bounded_float(
            os.environ.get(
                "A0509_ENDPOINT_PREVIEW_MAX_TOTAL_ROTATION_DEG", "45.0"
            ),
            name="A0509_ENDPOINT_PREVIEW_MAX_TOTAL_ROTATION_DEG",
            minimum_exclusive=0.0,
            maximum=180.0,
        )
        if endpoint_stability > endpoint_max_total:
            raise ValueError(
                "endpoint preview stability must not exceed total rotation"
            )
        result.update(
            {
                "endpoint_preview_realign_enabled": True,
                "endpoint_window_results": endpoint_window,
                "endpoint_required_inliers": endpoint_inliers,
                "endpoint_orientation_stability_deg": endpoint_stability,
                "endpoint_max_total_rotation_deg": endpoint_max_total,
                "endpoint_max_realignments": _bounded_int(
                    os.environ.get(
                        "A0509_ENDPOINT_PREVIEW_MAX_REALIGNMENTS", "2"
                    ),
                    name="A0509_ENDPOINT_PREVIEW_MAX_REALIGNMENTS",
                    minimum=1,
                    maximum=10,
                ),
                "endpoint_max_alignment_duration_s": _bounded_float(
                    os.environ.get(
                        "A0509_ENDPOINT_PREVIEW_MAX_ALIGNMENT_DURATION_S",
                        "6.0",
                    ),
                    name="A0509_ENDPOINT_PREVIEW_MAX_ALIGNMENT_DURATION_S",
                    minimum_exclusive=0.0,
                    maximum=10.0,
                ),
            }
        )
    return result


def _terminate_group(process: subprocess.Popen[Any] | None, timeout_s: float = 5.0) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=timeout_s)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass


@dataclass
class PlanBundle:
    plan_id: str
    fingerprint: str
    run_dir: Path
    request: EpisodePlanRequest
    decision: EpisodePlanDecision
    result_path: Path
    multi_stage_plan_path: Path | None
    runtime_manifest_path: Path | None

    def public_record(self) -> dict[str, Any]:
        value = self.decision.to_record()
        value.update(
            {
                "plan_id": self.plan_id,
                "fingerprint": self.fingerprint,
                "run_dir": str(self.run_dir),
                "result_path": str(self.result_path),
                "multi_stage_plan_path": (
                    None
                    if self.multi_stage_plan_path is None
                    else str(self.multi_stage_plan_path)
                ),
                "runtime_manifest_path": (
                    None
                    if self.runtime_manifest_path is None
                    else str(self.runtime_manifest_path)
                ),
            }
        )
        return value


@dataclass(frozen=True)
class WholePolicySpec:
    policy_id: str
    checkpoint: str
    task_description: str
    dataset_root: str
    full_horizon_steps: int
    nominal_duration_s: float
    duration_extension_s: float
    execution_window_steps: int
    duration_s: float
    full_operator_ids: tuple[str, ...]
    initial_setup: str
    requires_two_blue_blocks: bool

    def to_record(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "checkpoint": self.checkpoint,
            "task_description": self.task_description,
            "dataset_root": self.dataset_root,
            "full_horizon_steps": self.full_horizon_steps,
            "nominal_duration_s": self.nominal_duration_s,
            "duration_extension_s": self.duration_extension_s,
            "execution_window_steps": self.execution_window_steps,
            "duration_s": self.duration_s,
            "full_operator_ids": list(self.full_operator_ids),
            "initial_setup": self.initial_setup,
            "requires_two_blue_blocks": self.requires_two_blue_blocks,
            "execution_contract": {
                "whole_policy_start_to_end": True,
                "semantic_segment_cutting": False,
                "bridge": False,
                "connector": False,
                "handoff": False,
                "crossfade": False,
                "inter_policy_delay_s": 0.0,
                "runtime_tail_extension_s": self.duration_extension_s,
                "posthoc_evaluation_cutoff": "goal_stability_annotation",
            },
        }


@dataclass
class WholePolicyBundle:
    run_id: str
    run_dir: Path
    spec: WholePolicySpec
    catalog_id: str
    record_path: Path

    def public_record(self) -> dict[str, Any]:
        return {
            "schema_version": "a0509.w_whole_policy_run.v1",
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "catalog_id": self.catalog_id,
            "policy": self.spec.to_record(),
            "record_path": str(self.record_path),
            "rosbag_path": str(self.run_dir / "whole_policy_rosbag"),
            "physical_validation_performed": False,
        }


def _build_whole_policy_specs(
    catalog: LoadedOperatorCatalog,
) -> dict[str, WholePolicySpec]:
    specs: dict[str, WholePolicySpec] = {}
    duration_extension_s = _whole_policy_duration_extension_s()
    for policy_id in WHOLE_POLICY_IDS:
        audit = catalog.audit.tasks.get(policy_id)
        if audit is None:
            raise ValueError(f"active catalog is missing {policy_id}")
        horizon_steps = int(round(audit.total_frames / audit.episode_count))
        nominal_duration_s = horizon_steps / audit.fps
        if nominal_duration_s < MIN_RUNTIME_DURATION_S:
            raise ValueError(f"{policy_id} whole-policy horizon is unexpectedly short")
        duration_s = nominal_duration_s + duration_extension_s
        execution_window_steps = horizon_steps + int(
            round(duration_extension_s * audit.fps)
        )
        operators = tuple(
            item.id
            for item in sorted(
                (
                    operator
                    for operator in catalog.operators
                    if operator.policy_id == policy_id
                ),
                key=lambda operator: operator.entry_order,
            )
        )
        if not operators:
            raise ValueError(f"active catalog has no operators for {policy_id}")
        specs[policy_id] = WholePolicySpec(
            policy_id=policy_id,
            checkpoint=audit.checkpoint,
            task_description=audit.dataset_task_description,
            dataset_root=audit.dataset_root,
            full_horizon_steps=horizon_steps,
            nominal_duration_s=nominal_duration_s,
            duration_extension_s=duration_extension_s,
            execution_window_steps=execution_window_steps,
            duration_s=duration_s,
            full_operator_ids=operators,
            initial_setup=WHOLE_POLICY_INITIAL_SETUP[policy_id],
            requires_two_blue_blocks=policy_id in {"T8", "T9"},
        )
    return specs


class RuntimeManager:
    """Own subprocesses and never place planning work in the 30 Hz loop."""

    def __init__(
        self,
        *,
        motion_enabled: bool,
        command_profile: RuntimeCommandProfile | None = None,
    ) -> None:
        self.motion_enabled = bool(motion_enabled)
        self.command_profile = command_profile or get_runtime_command_profile(
            LEGACY_RUNTIME_COMMAND_PROFILE_ID
        )
        # Bind once at GUI-server startup so the operator-visible status and
        # the spawned Multi-V2 process always use the same transition contract.
        self.bridge_transition_profile = (
            _bridge_transition_profile_from_environment()
        )
        self._lock = threading.RLock()
        self.state = "IDLE"
        self.detail = ""
        self.bundle: PlanBundle | None = None
        self.runtime_process: subprocess.Popen[Any] | None = None
        self.gate_process: subprocess.Popen[Any] | None = None
        self.runtime_log: Path | None = None
        self.gate_log: Path | None = None
        self.prep_log: Path | None = None
        self.safe_log: Path | None = None
        self.runtime_returncode: int | None = None
        self.gate_returncode: int | None = None
        self.prepared_at: float | None = None
        self.prepared_plan_id: str | None = None
        self.preflight_at: float | None = None
        self.preflight_plan_id: str | None = None

    def set_bundle(self, bundle: PlanBundle) -> None:
        with self._lock:
            if self.runtime_process is not None and self.runtime_process.poll() is None:
                raise RuntimeError("cannot replace the plan while a runtime is active")
            self.bundle = bundle
            self.state = (
                "PLAN_READY"
                if bundle.decision.runtime_compilable
                else "PLAN_NOT_EXECUTABLE"
            )
            self.detail = ",".join(bundle.decision.runtime_blockers)
            self.prepared_at = None
            self.prepared_plan_id = None
            self.preflight_at = None
            self.preflight_plan_id = None

    def _require_motion_server(self) -> None:
        if not self.motion_enabled:
            raise PermissionError(
                "server was started without --enable-motion; planning remains available"
            )

    def _require_bundle(self, plan_id: str) -> PlanBundle:
        bundle = self.bundle
        if bundle is None or bundle.plan_id != plan_id:
            raise RuntimeError("plan_id is not the current authoritative server plan")
        if not bundle.decision.runtime_compilable:
            raise RuntimeError(
                "current plan is not runtime-compilable: "
                + ",".join(bundle.decision.runtime_blockers)
            )
        assert bundle.multi_stage_plan_path is not None
        assert bundle.runtime_manifest_path is not None
        return bundle

    @staticmethod
    def _assert_bool(payload: Mapping[str, Any], name: str) -> None:
        if payload.get(name) is not True:
            raise PermissionError(f"required operator assertion is false: {name}")

    @staticmethod
    def _requires_two_blue_blocks(bundle: PlanBundle) -> bool:
        plan = bundle.decision.selected_plan
        if plan is None:
            return False
        return any(
            operator_id
            in {
                "T6.stack_on_support_block",
                "T8.acquire_top_block_from_stack",
            }
            for operator_id in plan.operator_ids
        )

    def _assert_physical_scene_requirements(
        self,
        bundle: PlanBundle,
        payload: Mapping[str, Any],
    ) -> None:
        if self._requires_two_blue_blocks(bundle):
            self._assert_bool(
                payload,
                "two_blue_blocks_in_required_configuration",
            )

    def _spawn(
        self,
        args: list[str],
        *,
        log_path: Path,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.Popen[Any]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(
                args,
                cwd=str(PROJECT_ROOT),
                env=None if env is None else dict(env),
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        finally:
            stream.close()
        return process

    def start_runtime(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        self._assert_bool(payload, "plan_reviewed")
        self._assert_bool(payload, "initial_state_matches_workcell")
        bundle = self._require_bundle(str(payload.get("plan_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        duration_s = _bounded_int(
            payload.get("duration_s", 1200),
            name="duration_s",
            minimum=MIN_RUNTIME_DURATION_S,
            maximum=MAX_RUNTIME_DURATION_S,
        )
        with self._lock:
            if self.runtime_process is not None and self.runtime_process.poll() is None:
                raise RuntimeError("Multi-V2 runtime is already active")
            if (
                self.prepared_at is None
                or self.prepared_plan_id != bundle.plan_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError(
                    "prepare the robot and verified open gripper before starting "
                    "the Multi-V2 runtime"
                )
            parsed = MultiStagePlan.load(bundle.multi_stage_plan_path)
            if (
                parsed.runtime_command_profile_id is not None
                and parsed.runtime_command_profile_id
                != self.command_profile.profile_id
            ):
                raise RuntimeError(
                    "runtime manager command profile differs from compiled plan"
                )
            runtime_output = bundle.run_dir / "runtime_output"
            if runtime_output.exists():
                raise RuntimeError("runtime output already exists; replan for a fresh run")
            self.runtime_log = bundle.run_dir / "runtime.log"
            env = dict(os.environ)
            env.update(
                {
                    "CHECKPOINT_A": str(parsed.initial_policy.checkpoint),
                    "RUNTIME_MANIFEST": str(bundle.runtime_manifest_path),
                    "MULTI_STAGE_PLAN": str(bundle.multi_stage_plan_path),
                    "OUTPUT_DIR": str(runtime_output),
                    "DURATION_S": str(duration_s),
                    "RECORD_TASK_C_DATASET": "false",
                    "BRIDGE_ADMISSION_MODE": (
                        bundle.request.bridge_admission_mode.value
                    ),
                    # v18 is the rollback/default path. v19 and v20 are opt-in
                    # at GUI startup. Explicit booleans below neutralize stale
                    # parent-shell feature flags for deterministic rollback.
                    "BRIDGE_TRANSITION_PROFILE_ID": str(
                        self.bridge_transition_profile["profile_id"]
                    ),
                    "BRIDGE_PREVIEW_WINDOW_STEPS": str(
                        self.bridge_transition_profile["preview_window_steps"]
                    ),
                    "BRIDGE_PREVIEW_CONSISTENT_RESULTS": str(
                        self.bridge_transition_profile["consistent_results"]
                    ),
                    "BRIDGE_PREVIEW_ORIENTATION_STABILITY_DEG": str(
                        self.bridge_transition_profile[
                            "orientation_stability_deg"
                        ]
                    ),
                    "BRIDGE_PREVIEW_MAX_TOTAL_ROTATION_DEG": str(
                        self.bridge_transition_profile[
                            "max_total_rotation_deg"
                        ]
                    ),
                    "ENABLE_BRIDGE_PREVIEW_ORIENTATION_ALIGNMENT": (
                        "true"
                        if self.bridge_transition_profile[
                            "preview_orientation_enabled"
                        ]
                        else "false"
                    ),
                    "ENABLE_ENDPOINT_PREVIEW_ORIENTATION_REALIGN": (
                        "true"
                        if self.bridge_transition_profile.get(
                            "endpoint_preview_realign_enabled", False
                        )
                        else "false"
                    ),
                    "RUNTIME_COMMAND_PROFILE_ID": (
                        self.command_profile.profile_id
                    ),
                    "DOWNSTREAM_LINEAR_RAMP_MM_PER_TICK": str(
                        self.command_profile.linear_ramp_mm_per_tick
                    ),
                    "DOWNSTREAM_CARTESIAN_RAMP_MM_PER_TICK": str(
                        self.command_profile.cartesian_ramp_mm_per_tick
                    ),
                    "DOWNSTREAM_ORIENTATION_RAMP_DEG_PER_TICK": str(
                        self.command_profile.orientation_ramp_deg_per_tick
                    ),
                    "BRIDGE_ACK_MODE": self.command_profile.bridge_ack_mode,
                    "BRIDGE_MAX_ACK_LAG_STEPS": str(
                        self.command_profile.max_ack_lag_steps
                    ),
                    "MAX_PREFIX_VELOCITY_MM_S": str(
                        self.command_profile.cartesian_velocity_limit_mm_s
                    ),
                    "COMMAND_ACCELERATION_LIMIT_MM_S2": str(
                        self.command_profile.acceleration_limit_mm_s2
                    ),
                    "BRIDGE_ACCELERATION_LIMIT_MM_S2": str(
                        self.command_profile.acceleration_limit_mm_s2
                    ),
                    "BRIDGE_JERK_LIMIT_MM_S3": str(
                        self.command_profile.jerk_limit_mm_s3
                    ),
                    "BRIDGE_INTEGRATED_SQUARED_JERK_LIMIT": str(
                        self.command_profile.integrated_squared_jerk_limit
                    ),
                    "MAX_CROSSFADE_COMMAND_ACCELERATION_MM_S2": str(
                        self.command_profile.acceleration_limit_mm_s2
                    ),
                }
            )
            if self.bridge_transition_profile.get(
                "endpoint_preview_realign_enabled",
                False,
            ):
                env.update(
                    {
                        "ENDPOINT_PREVIEW_WINDOW_RESULTS": str(
                            self.bridge_transition_profile[
                                "endpoint_window_results"
                            ]
                        ),
                        "ENDPOINT_PREVIEW_REQUIRED_INLIERS": str(
                            self.bridge_transition_profile[
                                "endpoint_required_inliers"
                            ]
                        ),
                        "ENDPOINT_PREVIEW_ORIENTATION_STABILITY_DEG": str(
                            self.bridge_transition_profile[
                                "endpoint_orientation_stability_deg"
                            ]
                        ),
                        "ENDPOINT_PREVIEW_MAX_TOTAL_ROTATION_DEG": str(
                            self.bridge_transition_profile[
                                "endpoint_max_total_rotation_deg"
                            ]
                        ),
                        "ENDPOINT_PREVIEW_MAX_REALIGNMENTS": str(
                            self.bridge_transition_profile[
                                "endpoint_max_realignments"
                            ]
                        ),
                        "ENDPOINT_PREVIEW_MAX_ALIGNMENT_DURATION_S": str(
                            self.bridge_transition_profile[
                                "endpoint_max_alignment_duration_s"
                            ]
                        ),
                    }
                )
            runner = PROJECT_ROOT / "scripts/run_task_c_multi_stage_v2_candidate.sh"
            self.runtime_process = self._spawn(
                [str(runner)],
                log_path=self.runtime_log,
                env=env,
            )
            self.runtime_returncode = None
            self.gate_returncode = None
            self.preflight_at = None
            self.preflight_plan_id = None
            self.state = "RUNTIME_STARTING"
            self.detail = "Live OFF / MUX DISABLED; loading resident policies"
            threading.Thread(
                target=self._watch_runtime,
                args=(self.runtime_process,),
                daemon=True,
            ).start()
        return self.status()

    def _watch_runtime(self, process: subprocess.Popen[Any]) -> None:
        returncode = process.wait()
        with self._lock:
            if process is not self.runtime_process:
                return
            self.runtime_returncode = returncode
            if self.state not in {"COMPLETED", "STOPPED", "EMERGENCY_STOPPED"}:
                self.state = "RUNTIME_EXITED" if returncode == 0 else "FAILED"
                self.detail = f"runtime exited with code {returncode}"

    def prepare_robot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        bundle = self._require_bundle(str(payload.get("plan_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        self._assert_bool(payload, "workspace_clear")
        self._assert_bool(payload, "emergency_stop_ready")
        self._assert_bool(payload, "initial_state_matches_workcell")
        if payload.get("authorization") != PREP_AUTHORIZATION:
            raise PermissionError("preparation authorization phrase mismatch")
        with self._lock:
            if self.runtime_process is not None and self.runtime_process.poll() is None:
                raise RuntimeError(
                    "prepare the robot before starting the Multi-V2 runtime"
                )
            if self.gate_process is not None and self.gate_process.poll() is None:
                raise RuntimeError("cannot prepare while the live gate is active")
            self.state = "PREPARING_ROBOT"
            self.detail = "forcing safe state and calling /vr/prepare_robot"
            self.prep_log = bundle.run_dir / "prepare_robot.log"
        env = dict(os.environ)
        env["A0509_PREP_AUTHORIZATION"] = PREP_AUTHORIZATION
        helper = PROJECT_ROOT / "scripts/a0509_web_prepare_robot.sh"
        completed = subprocess.run(
            [str(helper)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        assert self.prep_log is not None
        self.prep_log.write_text(completed.stdout, encoding="utf-8")
        with self._lock:
            if completed.returncode != 0:
                self.state = "FAILED"
                self.detail = f"prepare robot failed with code {completed.returncode}"
                raise RuntimeError(self.detail)
            self.prepared_at = time.monotonic()
            self.prepared_plan_id = bundle.plan_id
            self.preflight_at = None
            self.preflight_plan_id = None
            self.state = "PREPARED"
            self.detail = "prep pose and verified open gripper complete; Live remains OFF"
        return self.status()

    def _gate_args(self, bundle: PlanBundle, *, execute: bool) -> list[str]:
        parsed = MultiStagePlan.load(bundle.multi_stage_plan_path)
        report_name = "execute_gate_report.json" if execute else "preflight_gate_report.json"
        args = [
            str(PROJECT_ROOT / "scripts/run_a0509_multi_stage_web_gate.sh"),
            "--multi-stage-plan",
            str(bundle.multi_stage_plan_path),
            "--expected-composition-id",
            parsed.composition_id,
            "--report-json",
            str(bundle.run_dir / report_name),
            "--episode-timeout-sec",
            "1200",
        ]
        if execute:
            args.extend(
                [
                    "--execute",
                    "--motion-authorization",
                    MOTION_AUTHORIZATION,
                    "--supervisor-pid",
                    str(os.getpid()),
                ]
            )
        return args

    def preflight(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        bundle = self._require_bundle(str(payload.get("plan_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        self._assert_bool(payload, "plan_reviewed")
        self._assert_bool(payload, "initial_state_matches_workcell")
        with self._lock:
            if self.runtime_process is None or self.runtime_process.poll() is not None:
                raise RuntimeError("Multi-V2 runtime is not active")
            if (
                self.prepared_at is None
                or self.prepared_plan_id != bundle.plan_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError("robot preparation is missing or stale")
            if self.gate_process is not None and self.gate_process.poll() is None:
                raise RuntimeError("another gate is active")
            self.state = "PREFLIGHT_RUNNING"
            self.detail = "checking exact plan, ROS contract, fresh state, MUX disabled, Live off"
            self.gate_log = bundle.run_dir / "preflight_gate.log"
        completed = subprocess.run(
            self._gate_args(bundle, execute=False),
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        assert self.gate_log is not None
        self.gate_log.write_text(completed.stdout, encoding="utf-8")
        with self._lock:
            self.gate_returncode = completed.returncode
            if completed.returncode != 0:
                self.state = "FAILED"
                self.detail = f"preflight failed with code {completed.returncode}"
                raise RuntimeError(self.detail)
            self.preflight_at = time.monotonic()
            self.preflight_plan_id = bundle.plan_id
            self.state = "PREFLIGHT_PASSED"
            self.detail = "command-free gate passed; Live remains OFF"
        return self.status()

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        bundle = self._require_bundle(str(payload.get("plan_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        for assertion in (
            "plan_reviewed",
            "initial_state_matches_workcell",
            "workspace_clear",
            "emergency_stop_ready",
        ):
            self._assert_bool(payload, assertion)
        if payload.get("authorization") != MOTION_AUTHORIZATION:
            raise PermissionError("real-motion authorization phrase mismatch")
        with self._lock:
            if self.runtime_process is None or self.runtime_process.poll() is not None:
                raise RuntimeError("Multi-V2 runtime is not active")
            if (
                self.prepared_at is None
                or self.prepared_plan_id != bundle.plan_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError("robot preparation is missing or stale")
            if (
                self.preflight_at is None
                or self.preflight_plan_id != bundle.plan_id
                or time.monotonic() - self.preflight_at > PREFLIGHT_VALID_S
            ):
                raise RuntimeError("preflight is missing, stale, or belongs to another plan")
            if self.gate_process is not None and self.gate_process.poll() is None:
                raise RuntimeError("a gate process is already active")
            self.gate_log = bundle.run_dir / "execute_gate.log"
            self.gate_process = self._spawn(
                self._gate_args(bundle, execute=True),
                log_path=self.gate_log,
            )
            self.gate_returncode = None
            self.state = "RUNNING"
            self.detail = "external gate owns MUX/Live; Multi-V2 transitions are automatic"
            threading.Thread(
                target=self._watch_gate,
                args=(self.gate_process,),
                daemon=True,
            ).start()
        return self.status()

    def _watch_gate(self, process: subprocess.Popen[Any]) -> None:
        returncode = process.wait()
        with self._lock:
            if process is not self.gate_process:
                return
            self.gate_returncode = returncode
            if returncode == 0:
                self.state = "COMPLETED"
                self.detail = "gate observed Multi-V2 COMPLETE and forced final safe state"
            elif self.state not in {"STOPPED", "EMERGENCY_STOPPED"}:
                self.state = "FAILED"
                self.detail = f"live gate exited with code {returncode}; safe shutdown requested"

    def _force_safe(self, *, emergency: bool) -> int:
        bundle = self.bundle
        log_dir = RUNS_ROOT if bundle is None else bundle.run_dir
        self.safe_log = log_dir / (
            "emergency_stop.log" if emergency else "safe_stop.log"
        )
        args = [str(PROJECT_ROOT / "scripts/a0509_web_force_safe.sh")]
        if emergency:
            args.append("--emergency")
        completed = subprocess.run(
            args,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=20,
            check=False,
        )
        self.safe_log.parent.mkdir(parents=True, exist_ok=True)
        self.safe_log.write_text(completed.stdout, encoding="utf-8")
        return completed.returncode

    def stop(self, *, emergency: bool = False) -> dict[str, Any]:
        with self._lock:
            self.state = "STOPPING"
            self.detail = "terminating gate/runtime and forcing Live OFF + MUX DISABLED"
            gate = self.gate_process
            runtime = self.runtime_process
        _terminate_group(gate)
        safe_code = self._force_safe(emergency=emergency)
        _terminate_group(runtime)
        # Runner cleanup also requests Live OFF/MUX DISABLED. Repeat after it
        # exits so a delayed cleanup request cannot race the final state.
        safe_code_2 = self._force_safe(emergency=emergency)
        with self._lock:
            self.state = "EMERGENCY_STOPPED" if emergency else "STOPPED"
            self.detail = (
                "safe-state requests completed"
                if safe_code == 0 and safe_code_2 == 0
                else "safe-state requested; inspect safe_stop log for service errors"
            )
        return self.status()

    def is_active(self) -> bool:
        with self._lock:
            return any(
                process is not None and process.poll() is None
                for process in (self.gate_process, self.runtime_process)
            )

    def is_busy(self) -> bool:
        with self._lock:
            return self.is_active() or self.state in {
                "PREPARING_ROBOT",
                "PREFLIGHT_RUNNING",
                "STOPPING",
            }

    def shutdown(self) -> None:
        if self.is_active():
            try:
                self.stop(emergency=False)
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            return {
                "state": self.state,
                "detail": self.detail,
                "motion_enabled": self.motion_enabled,
                "runtime_command_profile": self.command_profile.to_record(),
                "bridge_transition_profile": dict(
                    self.bridge_transition_profile
                ),
                "plan_id": None if self.bundle is None else self.bundle.plan_id,
                "runtime_pid": (
                    None
                    if self.runtime_process is None or self.runtime_process.poll() is not None
                    else self.runtime_process.pid
                ),
                "gate_pid": (
                    None
                    if self.gate_process is None or self.gate_process.poll() is not None
                    else self.gate_process.pid
                ),
                "runtime_returncode": self.runtime_returncode,
                "gate_returncode": self.gate_returncode,
                "prepared_age_s": (
                    None if self.prepared_at is None else now - self.prepared_at
                ),
                "prepared_plan_id": self.prepared_plan_id,
                "preflight_age_s": (
                    None if self.preflight_at is None else now - self.preflight_at
                ),
                "preflight_valid_s": PREFLIGHT_VALID_S,
                "prep_valid_s": PREP_VALID_S,
                "logs": {
                    "runtime": str(self.runtime_log) if self.runtime_log else None,
                    "gate": str(self.gate_log) if self.gate_log else None,
                    "prepare": str(self.prep_log) if self.prep_log else None,
                    "safe": str(self.safe_log) if self.safe_log else None,
                },
            }

    def logs(self) -> dict[str, Any]:
        with self._lock:
            return {
                "runtime": _tail(self.runtime_log),
                "gate": _tail(self.gate_log),
                "prepare": _tail(self.prep_log),
                "safe": _tail(self.safe_log),
            }


class WholePolicyRuntimeManager:
    """Run one frozen ACT policy end-to-end with an automatic measurement bag.

    This path is intentionally separate from Multi-V2. It never compiles a
    semantic segment plan and never enables Bridge, connector, handoff, or
    crossfade logic. The external standalone Live gate remains the only code
    that selects LEROBOT and enables Live output.
    """

    def __init__(
        self,
        *,
        motion_enabled: bool,
        catalog_id: str,
        specs: Mapping[str, WholePolicySpec],
        other_runtime_active: Callable[[], bool] | None = None,
    ) -> None:
        self.motion_enabled = bool(motion_enabled)
        self.catalog_id = str(catalog_id)
        self.specs = dict(specs)
        self.other_runtime_active = other_runtime_active or (lambda: False)
        self._lock = threading.RLock()
        self.state = "IDLE"
        self.detail = ""
        self.bundle: WholePolicyBundle | None = None
        self.runtime_process: subprocess.Popen[Any] | None = None
        self.gate_process: subprocess.Popen[Any] | None = None
        self.bag_process: subprocess.Popen[Any] | None = None
        self.runtime_log: Path | None = None
        self.gate_log: Path | None = None
        self.prep_log: Path | None = None
        self.bag_log: Path | None = None
        self.safe_log: Path | None = None
        self.runtime_returncode: int | None = None
        self.gate_returncode: int | None = None
        self.bag_returncode: int | None = None
        self.prepared_at: float | None = None
        self.prepared_run_id: str | None = None
        self.preflight_at: float | None = None
        self.preflight_run_id: str | None = None
        self.events: list[dict[str, Any]] = []

    def _require_motion_server(self) -> None:
        if not self.motion_enabled:
            raise PermissionError(
                "server was started without --enable-motion; "
                "W policy selection remains available"
            )

    @staticmethod
    def _assert_bool(payload: Mapping[str, Any], name: str) -> None:
        if payload.get(name) is not True:
            raise PermissionError(f"required operator assertion is false: {name}")

    def _assert_other_runtime_idle(self) -> None:
        if self.other_runtime_active():
            raise RuntimeError(
                "the Multi-V2 runtime is active; stop it before using "
                "W whole-policy mode"
            )

    def _require_bundle(self, run_id: str) -> WholePolicyBundle:
        bundle = self.bundle
        if bundle is None or bundle.run_id != run_id:
            raise RuntimeError("run_id is not the current W whole-policy run")
        return bundle

    def _assert_physical_scene_requirements(
        self,
        bundle: WholePolicyBundle,
        payload: Mapping[str, Any],
    ) -> None:
        if bundle.spec.requires_two_blue_blocks:
            self._assert_bool(
                payload,
                "two_blue_blocks_in_required_configuration",
            )

    @staticmethod
    def _spawn(
        args: list[str],
        *,
        log_path: Path,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.Popen[Any]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(
                args,
                cwd=str(PROJECT_ROOT),
                env=None if env is None else dict(env),
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        finally:
            stream.close()
        return process

    def _append_event_locked(self, name: str, detail: str = "") -> None:
        self.events.append(
            {
                "event": name,
                "detail": detail,
                "wall_time": datetime.now().astimezone().isoformat(),
                "monotonic_s": time.monotonic(),
            }
        )

    def _set_state_locked(self, state: str, detail: str, event: str) -> None:
        self.state = state
        self.detail = detail
        self._append_event_locked(event, detail)
        self._write_record_locked()

    def _status_locked(self) -> dict[str, Any]:
        now = time.monotonic()
        bundle = self.bundle
        return {
            "state": self.state,
            "detail": self.detail,
            "motion_enabled": self.motion_enabled,
            "run_id": None if bundle is None else bundle.run_id,
            "run_dir": None if bundle is None else str(bundle.run_dir),
            "record_path": None if bundle is None else str(bundle.record_path),
            "rosbag_path": (
                None
                if bundle is None
                else str(bundle.run_dir / "whole_policy_rosbag")
            ),
            "policy": None if bundle is None else bundle.spec.to_record(),
            "runtime_pid": (
                None
                if self.runtime_process is None
                or self.runtime_process.poll() is not None
                else self.runtime_process.pid
            ),
            "gate_pid": (
                None
                if self.gate_process is None
                or self.gate_process.poll() is not None
                else self.gate_process.pid
            ),
            "rosbag_pid": (
                None
                if self.bag_process is None
                or self.bag_process.poll() is not None
                else self.bag_process.pid
            ),
            "runtime_returncode": self.runtime_returncode,
            "gate_returncode": self.gate_returncode,
            "rosbag_returncode": self.bag_returncode,
            "prepared_age_s": (
                None if self.prepared_at is None else now - self.prepared_at
            ),
            "prepared_run_id": self.prepared_run_id,
            "preflight_age_s": (
                None if self.preflight_at is None else now - self.preflight_at
            ),
            "preflight_run_id": self.preflight_run_id,
            "preflight_valid_s": PREFLIGHT_VALID_S,
            "prep_valid_s": PREP_VALID_S,
            "process_duration_s": WHOLE_POLICY_PROCESS_DURATION_S,
            "rosbag_topics": list(WHOLE_POLICY_BAG_TOPICS),
            "logs": {
                "runtime": str(self.runtime_log) if self.runtime_log else None,
                "gate": str(self.gate_log) if self.gate_log else None,
                "prepare": str(self.prep_log) if self.prep_log else None,
                "rosbag": str(self.bag_log) if self.bag_log else None,
                "safe": str(self.safe_log) if self.safe_log else None,
            },
        }

    def _write_record_locked(self) -> None:
        if self.bundle is None:
            return
        record = self.bundle.public_record()
        motion_attempted = any(
            item["event"] == "execute_requested" for item in self.events
        )
        record.update(
            {
                "physical_motion_authorized": motion_attempted,
                "physical_validation_performed": motion_attempted,
                "physical_task_success_confirmed": False,
                "rosbag_topics": list(WHOLE_POLICY_BAG_TOPICS),
                "status": self._status_locked(),
                "events": list(self.events),
                "measurement_note": (
                    "Use /vr/live_robot_output_enabled rising/falling edges "
                    "in the bag for the physical execution interval; server "
                    "request times are audit events."
                ),
            }
        )
        _json_file(self.bundle.record_path, record)

    def is_active(self) -> bool:
        with self._lock:
            return any(
                process is not None and process.poll() is None
                for process in (
                    self.gate_process,
                    self.runtime_process,
                    self.bag_process,
                )
            )

    def is_busy(self) -> bool:
        with self._lock:
            return self.is_active() or self.state in {
                "PREPARING_ROBOT",
                "PREFLIGHT_RUNNING",
                "STOPPING",
            }

    def select(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        policy_id = str(payload.get("policy_id", "")).strip().upper()
        if policy_id not in self.specs:
            raise ValueError(
                "policy_id must be one of: " + ", ".join(sorted(self.specs))
            )
        self._assert_other_runtime_idle()
        with self._lock:
            if self.is_active():
                raise RuntimeError(
                    "cannot select another W policy while a W process is active"
                )
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            run_id = f"{stamp}_whole_{policy_id.lower()}"
            run_dir = RUNS_ROOT / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            self.bundle = WholePolicyBundle(
                run_id=run_id,
                run_dir=run_dir,
                spec=self.specs[policy_id],
                catalog_id=self.catalog_id,
                record_path=run_dir / "whole_policy_run.json",
            )
            self.runtime_process = None
            self.gate_process = None
            self.bag_process = None
            self.runtime_log = None
            self.gate_log = None
            self.prep_log = None
            self.bag_log = None
            self.safe_log = None
            self.runtime_returncode = None
            self.gate_returncode = None
            self.bag_returncode = None
            self.prepared_at = None
            self.prepared_run_id = None
            self.preflight_at = None
            self.preflight_run_id = None
            self.events = []
            self._set_state_locked(
                "POLICY_SELECTED",
                f"{policy_id} whole-policy run selected; no process has started",
                "policy_selected",
            )
            return self._status_locked()

    def prepare_robot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        self._assert_other_runtime_idle()
        bundle = self._require_bundle(str(payload.get("run_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        for assertion in (
            "workspace_clear",
            "emergency_stop_ready",
            "initial_state_matches_workcell",
        ):
            self._assert_bool(payload, assertion)
        if payload.get("authorization") != PREP_AUTHORIZATION:
            raise PermissionError("preparation authorization phrase mismatch")
        with self._lock:
            if self.is_active():
                raise RuntimeError("prepare before starting the W policy runtime")
            if self.state == "PREPARING_ROBOT":
                raise RuntimeError("W policy robot preparation is already running")
            self.prep_log = bundle.run_dir / "prepare_robot.log"
            self._set_state_locked(
                "PREPARING_ROBOT",
                "forcing safe state and calling /vr/prepare_robot",
                "prepare_started",
            )
        env = dict(os.environ)
        env["A0509_PREP_AUTHORIZATION"] = PREP_AUTHORIZATION
        helper = PROJECT_ROOT / "scripts/a0509_web_prepare_robot.sh"
        completed = subprocess.run(
            [str(helper)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        assert self.prep_log is not None
        self.prep_log.write_text(completed.stdout, encoding="utf-8")
        with self._lock:
            if completed.returncode != 0:
                self._set_state_locked(
                    "FAILED",
                    f"prepare robot failed with code {completed.returncode}",
                    "prepare_failed",
                )
                raise RuntimeError(self.detail)
            self.prepared_at = time.monotonic()
            self.prepared_run_id = bundle.run_id
            self.preflight_at = None
            self.preflight_run_id = None
            self._set_state_locked(
                "PREPARED",
                "prep pose and verified open gripper complete; Live remains OFF",
                "prepare_completed",
            )
            return self._status_locked()

    def start_runtime(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        self._assert_other_runtime_idle()
        bundle = self._require_bundle(str(payload.get("run_id", "")))
        self._assert_bool(payload, "plan_reviewed")
        self._assert_bool(payload, "initial_state_matches_workcell")
        self._assert_physical_scene_requirements(bundle, payload)
        checkpoint = Path(bundle.spec.checkpoint)
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        if (checkpoint / "DEPRECATED_DO_NOT_RUN.json").is_file():
            raise RuntimeError(
                f"checkpoint is operationally deprecated: {checkpoint}"
            )
        bag_path = bundle.run_dir / "whole_policy_rosbag"
        with self._lock:
            if self.is_active():
                raise RuntimeError("a W whole-policy process is already active")
            if (
                self.prepared_at is None
                or self.prepared_run_id != bundle.run_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError(
                    "prepare the robot and verify open gripper before starting "
                    "the W runtime"
                )
            if bag_path.exists():
                raise RuntimeError(
                    "measurement bag path already exists; select a fresh W run"
                )
            self.runtime_log = bundle.run_dir / "runtime.log"
            self.bag_log = bundle.run_dir / "rosbag.log"
            self.bag_process = self._spawn(
                [
                    "ros2",
                    "bag",
                    "record",
                    "-o",
                    str(bag_path),
                    "--topics",
                    *WHOLE_POLICY_BAG_TOPICS,
                ],
                log_path=self.bag_log,
            )
            self.bag_returncode = None
            self._set_state_locked(
                "RECORDER_STARTING",
                "automatic TCP/gripper/Live rosbag recorder is starting",
                "rosbag_started",
            )
            bag_process = self.bag_process
        time.sleep(0.5)
        assert bag_process is not None
        if bag_process.poll() is not None:
            with self._lock:
                self.bag_returncode = bag_process.returncode
                self._set_state_locked(
                    "FAILED",
                    f"rosbag recorder exited with code {bag_process.returncode}",
                    "rosbag_failed",
                )
            raise RuntimeError(self.detail)
        env = dict(os.environ)
        env.update(
            {
                "MODEL_PATH": bundle.spec.checkpoint,
                "TASK_DESCRIPTION": bundle.spec.task_description,
                "DURATION_S": str(WHOLE_POLICY_PROCESS_DURATION_S),
            }
        )
        try:
            runtime_process = self._spawn(
                [str(PROJECT_ROOT / "scripts/run_a0509_act_policy_live.sh")],
                log_path=self.runtime_log,
                env=env,
            )
        except Exception:
            _terminate_group(bag_process)
            with self._lock:
                self.bag_returncode = bag_process.poll()
                self._set_state_locked(
                    "FAILED",
                    "failed to start W policy runtime; rosbag stopped",
                    "runtime_spawn_failed",
                )
            raise
        with self._lock:
            self.runtime_process = runtime_process
            self.runtime_returncode = None
            self.gate_returncode = None
            self.preflight_at = None
            self.preflight_run_id = None
            self._set_state_locked(
                "RUNTIME_STARTING",
                "Live OFF / MUX DISABLED; loading one frozen whole-task ACT policy",
                "runtime_started",
            )
            threading.Thread(
                target=self._watch_runtime,
                args=(runtime_process,),
                daemon=True,
            ).start()
            return self._status_locked()

    def _watch_runtime(self, process: subprocess.Popen[Any]) -> None:
        returncode = process.wait()
        bag: subprocess.Popen[Any] | None = None
        with self._lock:
            if process is not self.runtime_process:
                return
            self.runtime_returncode = returncode
            if self.state not in {
                "FINALIZING",
                "COMPLETED",
                "STOPPING",
                "STOPPED",
                "EMERGENCY_STOPPED",
            }:
                state = "RUNTIME_EXITED" if returncode == 0 else "FAILED"
                self._set_state_locked(
                    state,
                    f"W policy runtime exited with code {returncode}; "
                    "inspect runtime.log",
                    "runtime_exited",
                )
                bag = self.bag_process
        if bag is not None:
            _terminate_group(bag)
            with self._lock:
                self.bag_returncode = bag.poll()
                self._write_record_locked()

    def _gate_args(
        self,
        bundle: WholePolicyBundle,
        *,
        preflight: bool,
    ) -> list[str]:
        args = [
            sys.executable,
            str(PROJECT_ROOT / "scripts/a0509_act_live_trial_gate.py"),
            "--duration-sec",
            str(bundle.spec.duration_s),
        ]
        if preflight:
            args.append("--preflight-only")
        return args

    def preflight(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        self._assert_other_runtime_idle()
        bundle = self._require_bundle(str(payload.get("run_id", "")))
        self._assert_bool(payload, "plan_reviewed")
        self._assert_bool(payload, "initial_state_matches_workcell")
        self._assert_physical_scene_requirements(bundle, payload)
        with self._lock:
            if (
                self.runtime_process is None
                or self.runtime_process.poll() is not None
            ):
                raise RuntimeError("W policy runtime is not active")
            if self.bag_process is None or self.bag_process.poll() is not None:
                raise RuntimeError("automatic W rosbag recorder is not active")
            if (
                self.prepared_at is None
                or self.prepared_run_id != bundle.run_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError("robot preparation is missing or stale")
            if self.gate_process is not None and self.gate_process.poll() is None:
                raise RuntimeError("another W gate is active")
            self.gate_log = bundle.run_dir / "preflight_gate.log"
            self._set_state_locked(
                "PREFLIGHT_RUNNING",
                "checking fresh TCP/initial target while keeping Live OFF "
                "and MUX DISABLED",
                "preflight_started",
            )
        completed = subprocess.run(
            self._gate_args(bundle, preflight=True),
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        assert self.gate_log is not None
        self.gate_log.write_text(completed.stdout, encoding="utf-8")
        with self._lock:
            self.gate_returncode = completed.returncode
            passed = (
                completed.returncode == 0
                and "LIVE_TRIAL_PREFLIGHT=PASSED" in completed.stdout
            )
            if not passed:
                self._set_state_locked(
                    "FAILED",
                    f"W Live-OFF preflight failed with code "
                    f"{completed.returncode}",
                    "preflight_failed",
                )
                raise RuntimeError(self.detail)
            self.preflight_at = time.monotonic()
            self.preflight_run_id = bundle.run_id
            self._set_state_locked(
                "PREFLIGHT_PASSED",
                "standalone policy hold-target preflight passed; "
                "Live remains OFF",
                "preflight_passed",
            )
            return self._status_locked()

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._require_motion_server()
        self._assert_other_runtime_idle()
        bundle = self._require_bundle(str(payload.get("run_id", "")))
        self._assert_physical_scene_requirements(bundle, payload)
        for assertion in (
            "plan_reviewed",
            "initial_state_matches_workcell",
            "workspace_clear",
            "emergency_stop_ready",
        ):
            self._assert_bool(payload, assertion)
        if payload.get("authorization") != MOTION_AUTHORIZATION:
            raise PermissionError("real-motion authorization phrase mismatch")
        with self._lock:
            if (
                self.runtime_process is None
                or self.runtime_process.poll() is not None
            ):
                raise RuntimeError("W policy runtime is not active")
            if self.bag_process is None or self.bag_process.poll() is not None:
                raise RuntimeError("automatic W rosbag recorder is not active")
            if (
                self.prepared_at is None
                or self.prepared_run_id != bundle.run_id
                or time.monotonic() - self.prepared_at > PREP_VALID_S
            ):
                raise RuntimeError("robot preparation is missing or stale")
            if (
                self.preflight_at is None
                or self.preflight_run_id != bundle.run_id
                or time.monotonic() - self.preflight_at > PREFLIGHT_VALID_S
            ):
                raise RuntimeError(
                    "preflight is missing, stale, or belongs to another W run"
                )
            if self.gate_process is not None and self.gate_process.poll() is None:
                raise RuntimeError("a W gate process is already active")
            self.gate_log = bundle.run_dir / "execute_gate.log"
            self.gate_process = self._spawn(
                self._gate_args(bundle, preflight=False),
                log_path=self.gate_log,
            )
            self.gate_returncode = None
            self._set_state_locked(
                "RUNNING",
                f"external gate runs {bundle.spec.policy_id} for its full "
                f"{bundle.spec.duration_s:.1f} s horizon",
                "execute_requested",
            )
            threading.Thread(
                target=self._watch_gate,
                args=(self.gate_process,),
                daemon=True,
            ).start()
            return self._status_locked()

    def _watch_gate(self, process: subprocess.Popen[Any]) -> None:
        returncode = process.wait()
        with self._lock:
            if process is not self.gate_process:
                return
            self.gate_returncode = returncode
            if self.state in {"STOPPING", "STOPPED", "EMERGENCY_STOPPED"}:
                self._write_record_locked()
                return
            completed = (
                returncode == 0
                and self.gate_log is not None
                and "LIVE_TRIAL_STATE=COMPLETED"
                in "\n".join(_tail(self.gate_log, 1000))
            )
            self.state = "FINALIZING"
            self.detail = (
                "forcing final safe state and closing the automatic "
                "measurement bag"
            )
            self._append_event_locked(
                "gate_exited",
                f"returncode={returncode}",
            )
            runtime = self.runtime_process
            bag = self.bag_process
            self._write_record_locked()
        _terminate_group(runtime)
        _terminate_group(bag)
        with self._lock:
            self.runtime_returncode = None if runtime is None else runtime.poll()
            self.bag_returncode = None if bag is None else bag.poll()
            if completed:
                self._set_state_locked(
                    "COMPLETED",
                    "whole-policy horizon completed; Live OFF/MUX DISABLED "
                    "and rosbag finalized",
                    "whole_policy_completed",
                )
            else:
                self._set_state_locked(
                    "FAILED",
                    f"whole-policy gate exited without completion marker "
                    f"(code {returncode})",
                    "whole_policy_failed",
                )

    def _force_safe(self, *, emergency: bool) -> int:
        bundle = self.bundle
        log_dir = RUNS_ROOT if bundle is None else bundle.run_dir
        self.safe_log = log_dir / (
            "emergency_stop.log" if emergency else "safe_stop.log"
        )
        args = [str(PROJECT_ROOT / "scripts/a0509_web_force_safe.sh")]
        if emergency:
            args.append("--emergency")
        completed = subprocess.run(
            args,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=20,
            check=False,
        )
        self.safe_log.parent.mkdir(parents=True, exist_ok=True)
        self.safe_log.write_text(completed.stdout, encoding="utf-8")
        return completed.returncode

    def stop(self, *, emergency: bool = False) -> dict[str, Any]:
        self._require_motion_server()
        with self._lock:
            self.state = "STOPPING"
            self.detail = (
                "terminating W gate/runtime/recorder and forcing "
                "Live OFF + MUX DISABLED"
            )
            self._append_event_locked(
                "emergency_stop_requested"
                if emergency
                else "safe_stop_requested",
                self.detail,
            )
            gate = self.gate_process
            runtime = self.runtime_process
            bag = self.bag_process
            self._write_record_locked()
        _terminate_group(gate)
        safe_code = self._force_safe(emergency=emergency)
        _terminate_group(runtime)
        _terminate_group(bag)
        safe_code_2 = self._force_safe(emergency=emergency)
        with self._lock:
            self.gate_returncode = None if gate is None else gate.poll()
            self.runtime_returncode = None if runtime is None else runtime.poll()
            self.bag_returncode = None if bag is None else bag.poll()
            self._set_state_locked(
                "EMERGENCY_STOPPED" if emergency else "STOPPED",
                (
                    "safe-state requests completed and rosbag finalized"
                    if safe_code == 0 and safe_code_2 == 0
                    else "safe-state requested; inspect safe_stop log "
                    "for service errors"
                ),
                "emergency_stopped" if emergency else "stopped",
            )
            return self._status_locked()

    def shutdown(self) -> None:
        if self.is_active():
            try:
                self.stop(emergency=False)
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def logs(self) -> dict[str, Any]:
        with self._lock:
            return {
                "runtime": _tail(self.runtime_log),
                "gate": _tail(self.gate_log),
                "prepare": _tail(self.prep_log),
                "rosbag": _tail(self.bag_log),
                "safe": _tail(self.safe_log),
            }


class ControlApplication:
    def __init__(self, *, motion_enabled: bool) -> None:
        RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        self.catalog: LoadedOperatorCatalog = load_operator_catalog(
            repository_root=PROJECT_ROOT,
            config_path=CATALOG_PATH,
            audit_raw_frames=False,
        )
        self.registry = EdgeRuntimeRegistry.load(REGISTRY_PATH)
        self.command_profile = get_runtime_command_profile(
            self.registry.runtime_command_profile_id
        )
        self.runtime = RuntimeManager(
            motion_enabled=motion_enabled,
            command_profile=self.command_profile,
        )
        self.whole_policy_specs = _build_whole_policy_specs(self.catalog)
        self.whole_policy = WholePolicyRuntimeManager(
            motion_enabled=motion_enabled,
            catalog_id=self.catalog.catalog_id,
            specs=self.whole_policy_specs,
            other_runtime_active=self.runtime.is_busy,
        )
        self.csrf_token = secrets.token_urlsafe(32)
        self._lock = threading.RLock()

    def require_whole_policy_idle(self) -> None:
        if self.whole_policy.is_busy():
            raise RuntimeError(
                "a W whole-policy runtime is active; stop it before using Multi-V2"
            )

    def plan(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        request = EpisodePlanRequest.from_mapping(payload, catalog=self.catalog)
        decision = plan_level2_episode(self.catalog, self.registry, request)
        fingerprint = decision_fingerprint(
            request,
            catalog=self.catalog,
            edge_registry=self.registry,
        )
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        plan_id = f"{stamp}_{fingerprint[:12]}"
        run_dir = RUNS_ROOT / plan_id
        run_dir.mkdir(parents=True, exist_ok=False)
        result_path = run_dir / "authoritative_plan_result.json"
        multi_path: Path | None = None
        runtime_manifest: Path | None = None
        if decision.runtime_compilable:
            multi_path = compile_episode_decision(
                decision,
                catalog=self.catalog,
                edge_registry=self.registry,
                output_path=run_dir / "multi_stage_plan.json",
                composition_id=f"web_dijkstra_{fingerprint[:16]}",
            )
            runtime_manifest = build_web_runtime_support_manifest(
                multi_stage_plan_path=multi_path,
                template_path=RUNTIME_TEMPLATE_PATH,
                output_path=run_dir / "base_runtime_support_manifest.json",
                command_profile=self.command_profile,
            )
        bundle = PlanBundle(
            plan_id=plan_id,
            fingerprint=fingerprint,
            run_dir=run_dir,
            request=request,
            decision=decision,
            result_path=result_path,
            multi_stage_plan_path=multi_path,
            runtime_manifest_path=runtime_manifest,
        )
        record = bundle.public_record()
        record["runtime_command_profile"] = self.command_profile.to_record()
        record["bridge_transition_profile"] = dict(
            self.runtime.bridge_transition_profile
        )
        _json_file(result_path, record)
        with self._lock:
            self.runtime.set_bundle(bundle)
        return record

    def status(self) -> dict[str, Any]:
        verified_edges = sum(
            item.admission_status == "flexible_verified"
            for item in self.registry.edges
        )
        candidate_edges = sum(
            item.admission_status == "flexible_semantic_candidate"
            for item in self.registry.edges
        )
        return {
            "api_version": "a0509.semantic_dijkstra_control.v1",
            "backend_connected": True,
            "bind_scope": "loopback_only",
            "csrf_token": self.csrf_token,
            "project_root": str(PROJECT_ROOT),
            "catalog_id": self.catalog.catalog_id,
            "operator_count": len(self.catalog.operators),
            "level2_edge_count": verified_edges,
            "level2_registry_record_count": len(self.registry.edges),
            "level2_candidate_edge_count": candidate_edges,
            "registry_path": str(self.registry.source_path),
            "runtime_command_profile": self.command_profile.to_record(),
            "bridge_transition_profile": dict(
                self.runtime.bridge_transition_profile
            ),
            "motion_authorization_phrase": MOTION_AUTHORIZATION,
            "prep_authorization_phrase": PREP_AUTHORIZATION,
            "runtime": self.runtime.status(),
            "whole_policy_specs": [
                self.whole_policy_specs[policy_id].to_record()
                for policy_id in sorted(self.whole_policy_specs)
            ],
            "whole_policy": self.whole_policy.status(),
        }


class ControlRequestHandler(SimpleHTTPRequestHandler):
    server_version = "A0509SemanticDijkstraControl/1.0"

    @property
    def app(self) -> ControlApplication:
        return self.server.control_app  # type: ignore[attr-defined]

    def _send_json(self, status: int, value: Mapping[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parsed = urlparse(origin)
        return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}

    def _read_json(self) -> dict[str, Any]:
        if not self._origin_allowed():
            raise PermissionError("cross-origin control request rejected")
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("application/json"):
            raise ValueError("API requests require application/json")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length is required")
        length = int(raw_length)
        if not 0 <= length <= MAX_REQUEST_BYTES:
            raise ValueError("request body is too large")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("request JSON must be an object")
        return value

    def _require_csrf(self) -> None:
        if self.headers.get("X-A0509-Control-Token") != self.app.csrf_token:
            raise PermissionError("missing or invalid local control token")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.app.status())
            return
        if path == "/api/logs":
            self._send_json(HTTPStatus.OK, self.app.runtime.logs())
            return
        if path == "/api/whole-policy/logs":
            self._send_json(HTTPStatus.OK, self.app.whole_policy.logs())
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            self._require_csrf()
            payload = self._read_json()
            if path == "/api/plan":
                result = self.app.plan(payload)
            elif path == "/api/runtime/start":
                self.app.require_whole_policy_idle()
                result = self.app.runtime.start_runtime(payload)
            elif path == "/api/runtime/prepare":
                self.app.require_whole_policy_idle()
                result = self.app.runtime.prepare_robot(payload)
            elif path == "/api/runtime/preflight":
                self.app.require_whole_policy_idle()
                result = self.app.runtime.preflight(payload)
            elif path == "/api/runtime/execute":
                self.app.require_whole_policy_idle()
                result = self.app.runtime.execute(payload)
            elif path == "/api/runtime/stop":
                result = self.app.runtime.stop(emergency=False)
            elif path == "/api/runtime/emergency-stop":
                result = self.app.runtime.stop(emergency=True)
            elif path == "/api/whole-policy/select":
                result = self.app.whole_policy.select(payload)
            elif path == "/api/whole-policy/prepare":
                result = self.app.whole_policy.prepare_robot(payload)
            elif path == "/api/whole-policy/runtime/start":
                result = self.app.whole_policy.start_runtime(payload)
            elif path == "/api/whole-policy/preflight":
                result = self.app.whole_policy.preflight(payload)
            elif path == "/api/whole-policy/execute":
                result = self.app.whole_policy.execute(payload)
            elif path == "/api/whole-policy/stop":
                result = self.app.whole_policy.stop(emergency=False)
            elif path == "/api/whole-policy/emergency-stop":
                result = self.app.whole_policy.stop(emergency=True)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown API path"})
                return
            self._send_json(HTTPStatus.OK, result)
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except (TypeError, ValueError, RuntimeError, FileNotFoundError, KeyError) as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": f"{type(exc).__name__}: {exc}"},
            )
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except subprocess.TimeoutExpired as exc:
            self._send_json(
                HTTPStatus.GATEWAY_TIMEOUT,
                {"error": f"subprocess timeout: {exc}"},
            )
        except Exception as exc:  # fail closed without exposing a traceback
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"internal server error: {type(exc).__name__}"},
            )

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("WEB " + (format % args) + "\n")


class ControlHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: Any,
        *,
        control_app: ControlApplication,
    ) -> None:
        self.control_app = control_app
        super().__init__(server_address, handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--enable-motion", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bind not in {"127.0.0.1", "localhost"}:
        raise SystemExit("A0509 control server may bind only to loopback")
    if not 1 <= args.port <= 65535:
        raise SystemExit("port must be in [1, 65535]")
    app = ControlApplication(motion_enabled=args.enable_motion)
    handler = partial(ControlRequestHandler, directory=str(GUI_ROOT))
    server = ControlHTTPServer(
        (args.bind, args.port),
        handler,
        control_app=app,
    )
    print("A0509 Semantic Dijkstra Control", flush=True)
    print(f"O URL: http://{args.bind}:{args.port}/control.html", flush=True)
    print(
        f"W URL: http://{args.bind}:{args.port}/whole-policy.html",
        flush=True,
    )
    status = app.status()
    print(
        "Level-2 registry: "
        f"verified={status['level2_edge_count']} "
        f"candidate={status['level2_candidate_edge_count']} "
        f"records={status['level2_registry_record_count']}",
        flush=True,
    )
    print(
        "Motion endpoints: " + ("ENABLED_WITH_GATE" if args.enable_motion else "DISABLED"),
        flush=True,
    )
    print("Direct 30 Hz commands from web: NEVER", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        app.whole_policy.shutdown()
        app.runtime.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
