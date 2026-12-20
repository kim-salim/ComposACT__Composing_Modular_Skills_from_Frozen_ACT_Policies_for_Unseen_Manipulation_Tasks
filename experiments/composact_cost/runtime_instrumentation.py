"""Opt-in monkeypatch timing of the existing Multi-V2 implementation.

This module changes no planner, policy, Bridge, admission, queue, or command
value. Wrappers call the production callable exactly once and only enqueue a
short timing record after it returns or raises.
"""

from __future__ import annotations

import contextvars
import functools
import itertools
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .runtime_recorder import recorder


_INSTALLED = False
_SPAN_STACK: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "a0509_cost_span_stack", default=()
)
_SPAN_IDS = itertools.count(1)
_OBJECT_CONTEXT: dict[int, dict[str, Any]] = {}
_OBJECT_LOCK = threading.Lock()
_TRIAL_STARTED: set[int] = set()


def _remember(value: Any, **metadata: Any) -> None:
    with _OBJECT_LOCK:
        current = dict(_OBJECT_CONTEXT.get(id(value), {}))
        current.update({key: item for key, item in metadata.items() if item is not None})
        _OBJECT_CONTEXT[id(value)] = current


def _context(value: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    with _OBJECT_LOCK:
        metadata.update(_OBJECT_CONTEXT.get(id(value), {}))
    manifest = getattr(value, "manifest", None) or getattr(value, "_v2_manifest", None)
    if manifest is not None:
        metadata.setdefault("handoff_id", getattr(manifest, "handoff_id", None))
        metadata.setdefault("composition_id", getattr(manifest, "composition_id", None))
    session = getattr(value, "session", None)
    if session is not None:
        metadata.setdefault("policy_id", getattr(session, "policy_id", None))
        with _OBJECT_LOCK:
            metadata.update({k: v for k, v in _OBJECT_CONTEXT.get(id(session), {}).items() if k not in metadata})
    metadata.setdefault("policy_id", getattr(value, "policy_id", None))
    return {key: item for key, item in metadata.items() if item is not None}


def _result_metadata(stage: str, value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if stage == "bridge_compute":
        queue = getattr(value, "queue", None)
        selected = getattr(value, "selected", None)
        result.update(
            {
                "valid": bool(getattr(value, "valid", queue is not None)),
                "candidates_evaluated": getattr(value, "candidates_evaluated", None),
                "candidates_hard_passed": getattr(value, "candidates_hard_passed", None),
                "selected_generator_type": getattr(selected, "generator_type", None),
                "search_latency_ms_internal": (
                    None if getattr(value, "search_latency_s", None) is None
                    else float(value.search_latency_s) * 1000.0
                ),
            }
        )
    elif stage in {"handoff_check", "crossfade_update"}:
        result.update(
            {
                "command_source": getattr(value, "source", None),
                "successor_generation": getattr(value, "successor_generation", None),
                "transition_to_b_after_commit": getattr(value, "transition_to_b_after_commit", None),
                "failure_reason": getattr(value, "failure_reason", None),
            }
        )
    elif stage == "queue_commit_extra":
        if isinstance(value, (str, int, float, bool)) or value is None:
            result["return_value"] = value
        result["generation"] = getattr(value, "generation", None)
        result["status"] = getattr(value, "status", None)
    return {key: item for key, item in result.items() if item is not None}


def _timed_callable(
    original: Callable[..., Any],
    *,
    stage: str,
    operation: str,
    conditional: Callable[[tuple[Any, ...], dict[str, Any]], bool] | None = None,
) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if conditional is not None and not conditional(args, kwargs):
            return original(*args, **kwargs)
        span_id = next(_SPAN_IDS)
        stack = _SPAN_STACK.get()
        token = _SPAN_STACK.set((*stack, span_id))
        started_ns = time.perf_counter_ns()
        status = "ok"
        error = None
        result: Any = None
        try:
            result = original(*args, **kwargs)
            return result
        except BaseException as exc:
            status = "exception"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ended_ns = time.perf_counter_ns()
            _SPAN_STACK.reset(token)
            owner = args[0] if args else None
            metadata = _context(owner) if owner is not None else {}
            if stage == "bridge_compute" and args:
                manifest = args[0] if hasattr(args[0], "handoff_id") else (args[1] if len(args) > 1 and hasattr(args[1], "handoff_id") else None)
                if manifest is not None:
                    metadata.setdefault("handoff_id", getattr(manifest, "handoff_id", None))
                    metadata.setdefault("composition_id", getattr(manifest, "composition_id", None))
            recorder().emit(
                "timed_span",
                span_id=span_id,
                parent_span_id=stack[-1] if stack else None,
                stage=stage,
                operation=operation,
                start_ns=started_ns,
                end_ns=ended_ns,
                duration_ns=ended_ns - started_ns,
                status=status,
                error=error,
                **metadata,
                **(_result_metadata(stage, result) if status == "ok" else {}),
            )
    setattr(wrapped, "_a0509_cost_instrumented", True)
    return wrapped


def _patch_method(cls: type, name: str, stage: str, operation: str) -> None:
    original = getattr(cls, name)
    if getattr(original, "_a0509_cost_instrumented", False):
        return
    setattr(cls, name, _timed_callable(original, stage=stage, operation=operation))


def _patch_function(module: Any, name: str, stage: str, operation: str, *, conditional=None) -> None:
    original = getattr(module, name)
    if getattr(original, "_a0509_cost_instrumented", False):
        return
    setattr(module, name, _timed_callable(original, stage=stage, operation=operation, conditional=conditional))


def _compact_event(self: Any, event: str, details: dict[str, Any], now_ns: int) -> dict[str, Any]:
    keep = {
        "generation", "bridge_index", "remaining_steps", "request_purpose",
        "status", "stale", "failure_reason", "splice_index",
        "selected_splice_index", "compatibility", "transition_id",
        "source_stage", "successor_stage", "stage_id", "policy_id",
        "registry_visit", "crossfade_steps", "bridge_progress",
        "gpu_wait_latency_ms", "backend_total_latency_ms",
        "total_preparation_latency_ms", "snapshot_latency_ms",
        "request_timestamp_s", "completion_timestamp_s",
        "invalidated_generation", "final_stage", "completion_authority",
        "reason", "current", "previous", "b_steps_sent",
    }
    value = {key: details.get(key) for key in keep if key in details}
    coordinator = getattr(self, "_v2_coordinator", None)
    if coordinator is not None:
        value.setdefault("handoff_id", getattr(getattr(coordinator, "manifest", None), "handoff_id", None))
        value.setdefault("coordinator_state", getattr(getattr(coordinator, "state", None), "value", None))
        bridge = getattr(coordinator, "bridge", None)
        if bridge is not None:
            value.setdefault("bridge_steps", getattr(bridge, "steps", None))
            value.setdefault("bridge_index_observed", getattr(coordinator, "bridge_index", None))
            value.setdefault("control_hz", getattr(getattr(coordinator, "config", None), "control_hz", 30.0))
    generation = value.get("generation")
    successor = getattr(coordinator, "successor", None) if coordinator is not None else None
    session = getattr(successor, "session", None)
    policy_id = getattr(session, "policy_id", None)
    if policy_id is not None:
        value.setdefault("policy_id", policy_id)
    if generation is not None and policy_id is not None:
        value["chunk_id"] = f"{policy_id}:generation:{generation}"
    if event in {"act_b_preview_requested", "act_b_shadow_requested"}:
        steps = value.get("bridge_steps")
        index = details.get("bridge_index", value.get("bridge_index_observed"))
        hz = float(value.get("control_hz") or 30.0)
        crossfade = int(getattr(getattr(coordinator, "config", None), "crossfade_steps", 0))
        if isinstance(steps, int) and isinstance(index, int) and hz > 0:
            # Production has a dynamic admission window, not a native scheduled
            # instant. Store the latest crossfade-start deadline as an explicit
            # derived schedule and preserve every request/retry as a revision.
            ticks = max(0, steps - index - crossfade)
            value["scheduled_handoff_ns"] = now_ns + int(ticks * 1e9 / hz)
            value["scheduled_handoff_source"] = "derived_latest_crossfade_start_from_bridge_remaining"
            value["schedule_revision_reason"] = event
        else:
            value["scheduled_handoff_ns"] = None
            value["scheduled_handoff_source"] = "unknown"
    if event == "soft_handoff_started":
        value["b_handoff_ready_ns"] = now_ns
    if event == "act_b_shadow_result" and details.get("completion_timestamp_s") is not None:
        value["gpu_output_ready_ns"] = int(round(float(details["completion_timestamp_s"]) * 1e9))
        value["gpu_output_clock"] = "production time.monotonic"
    return {key: item for key, item in value.items() if item is not None}


def _install_event_mirror(strategy_cls: type) -> None:
    original = strategy_cls._event
    if getattr(original, "_a0509_cost_instrumented", False):
        return
    interesting = {
        "act_b_preview_requested", "act_b_shadow_requested", "act_b_shadow_result",
        "act_b_preview_result_rejected_outer_not_ready", "act_b_prefix_admission",
        "soft_handoff_started", "act_b_full_takeover", "endpoint_fallback_entered",
        "v2_fail_closed", "multi_requested_bridge_rejected", "multi_requested_bridge_ready",
        "multi_source_policy_invalidated", "multi_policy_takeover_committed",
        "act_b_refresh_queue_hold_started", "multi_episode_control_complete",
        "multi_terminal_inference_end", "state_transition",
    }
    @functools.wraps(original)
    def wrapped(self: Any, event: str, **details: Any) -> Any:
        value = original(self, event, **details)
        if event in interesting:
            now_ns = time.perf_counter_ns()
            recorder().emit(
                "production_event",
                event=event,
                **_context(self),
                **_compact_event(self, event, details, now_ns),
            )
        return value
    setattr(wrapped, "_a0509_cost_instrumented", True)
    strategy_cls._event = wrapped


def _install_plan_and_lifecycle(strategy_cls: type) -> None:
    original_setup = strategy_cls.setup
    @functools.wraps(original_setup)
    def setup(self: Any, ctx: Any) -> Any:
        value = original_setup(self, ctx)
        plan = getattr(self, "_multi_plan", None)
        stages = []
        transitions = []
        if plan is not None:
            for stage in getattr(plan, "stages", ()):
                stages.append({
                    "stage_id": getattr(stage, "stage_id", None),
                    "policy_id": getattr(stage, "policy_id", None),
                    "operator_id": getattr(stage, "operator_id", None),
                    "exit_authority": getattr(stage, "exit_authority", None),
                })
            for edge in getattr(plan, "transitions", ()):
                manifest = getattr(edge, "handoff_manifest", None)
                transition_id = getattr(edge, "transition_id", None)
                handoff_id = getattr(manifest, "handoff_id", None)
                transitions.append({
                    "transition_id": transition_id,
                    "handoff_id": handoff_id,
                    "source_stage": getattr(edge, "source_stage", None),
                    "successor_stage": getattr(edge, "successor_stage", None),
                })
            _remember(self, composition_id=getattr(plan, "composition_id", None), plan_path=str(getattr(plan, "source_path", "")))
        recorder().emit(
            "runtime_plan",
            composition_id=getattr(plan, "composition_id", None),
            plan_path=str(getattr(plan, "source_path", "")) if plan is not None else os.environ.get("MULTI_STAGE_PLAN"),
            stages=stages,
            transitions=transitions,
        )
        return value
    setattr(setup, "_a0509_cost_instrumented", True)
    strategy_cls.setup = setup

    original_configure = strategy_cls._configure_edge_runtime
    @functools.wraps(original_configure)
    def configure(self: Any, edge: Any) -> Any:
        session = original_configure(self, edge)
        manifest = getattr(edge, "handoff_manifest", None)
        metadata = {
            "transition_id": getattr(edge, "transition_id", None),
            "handoff_id": getattr(manifest, "handoff_id", None),
        }
        _remember(session, **metadata)
        coordinator = getattr(self, "_v2_coordinator", None)
        if coordinator is not None:
            _remember(coordinator, **metadata)
            _remember(getattr(coordinator, "successor", None), **metadata)
        _remember(self, **metadata)
        return session
    setattr(configure, "_a0509_cost_instrumented", True)
    strategy_cls._configure_edge_runtime = configure

    original_start = strategy_cls._assert_task_a_start
    @functools.wraps(original_start)
    def start(self: Any, state: Any) -> Any:
        value = original_start(self, state)
        if id(self) not in _TRIAL_STARTED:
            _TRIAL_STARTED.add(id(self))
            recorder().emit("trial_start", **_context(self))
        return value
    setattr(start, "_a0509_cost_instrumented", True)
    strategy_cls._assert_task_a_start = start

    original_complete = strategy_cls._complete_multi_episode_from_control_thread
    @functools.wraps(original_complete)
    def complete(self: Any) -> Any:
        try:
            return original_complete(self)
        finally:
            recorder().emit("trial_end", outcome="completed", **_context(self))
    setattr(complete, "_a0509_cost_instrumented", True)
    strategy_cls._complete_multi_episode_from_control_thread = complete

    original_fail = strategy_cls._fail
    @functools.wraps(original_fail)
    def fail(self: Any, reason: str) -> Any:
        try:
            return original_fail(self, reason)
        finally:
            recorder().emit("trial_end", outcome="failed", reason=str(reason), **_context(self))
    setattr(fail, "_a0509_cost_instrumented", True)
    strategy_cls._fail = fail


def install() -> bool:
    global _INSTALLED
    if _INSTALLED or os.environ.get("A0509_COST_INSTRUMENTATION") != "1":
        return False
    from lerobot_robot_doosan_a0509.task_c_handoff import flexible_bridge
    from lerobot_robot_doosan_a0509.task_c_handoff.async_successor import AsyncSuccessorController
    from lerobot_robot_doosan_a0509.task_c_handoff.coordinator import TaskCHandoffV2Coordinator
    from lerobot_robot_doosan_a0509.task_c_handoff.policy_registry import PolicyRegistry
    from offline_tools.task_c_bridge_v0.runtime_policy import AsyncPolicySession
    from lerobot_robot_doosan_a0509.task_c_live_v2_rollout import TaskCLiveV2Strategy
    from lerobot_robot_doosan_a0509.task_c_multi_live_v2_rollout import TaskCMultiLiveV2Strategy

    _patch_function(flexible_bridge, "search_flexible_bridge_queue", "bridge_compute", "full_flexible_search")
    _patch_function(flexible_bridge, "rebase_cached_flexible_bridge", "bridge_compute", "adaptive_rebase")
    _patch_function(
        flexible_bridge,
        "_build_queue_candidate",
        "connector_compute",
        "connector_candidate_build_validate",
        conditional=lambda _args, kwargs: "connector" in str(kwargs.get("generator_type", "")),
    )
    _patch_method(TaskCHandoffV2Coordinator, "_handoff_window_tick", "handoff_check", "window_outer_prefix_splice_selection")
    _patch_method(TaskCHandoffV2Coordinator, "_tick_soft_handoff", "crossfade_update", "per_tick_precomputed_crossfade_update")

    for cls, names in (
        (AsyncSuccessorController, ("request", "activate_ready", "reject_ready", "invalidate")),
        (AsyncPolicySession, ("prime", "activate", "deactivate_and_clear")),
        (PolicyRegistry, ("begin_visit", "deactivate_active")),
    ):
        for name in names:
            _patch_method(cls, name, "queue_commit_extra", f"{cls.__name__}.{name}")

    _install_event_mirror(TaskCLiveV2Strategy)
    _install_plan_and_lifecycle(TaskCMultiLiveV2Strategy)
    recorder().emit(
        "instrumentation_installed",
        default_off=True,
        no_cuda_synchronization_added=True,
        no_control_thread_file_io=True,
        source_tree_modified=False,
    )
    _INSTALLED = True
    return True
