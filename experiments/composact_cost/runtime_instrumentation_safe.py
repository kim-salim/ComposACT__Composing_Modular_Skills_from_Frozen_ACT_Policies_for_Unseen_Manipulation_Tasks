"""Safety adapter for the opt-in runtime instrumentation installer."""

from __future__ import annotations

import functools
import time
from typing import Any

from . import runtime_instrumentation as implementation
from .runtime_recorder import recorder


def _safe_event_mirror(strategy_cls: type) -> None:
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
            merged = implementation._context(self)
            merged.update(implementation._compact_event(self, event, details, now_ns))
            recorder().emit("production_event", event=event, **merged)
        return value

    setattr(wrapped, "_a0509_cost_instrumented", True)
    strategy_cls._event = wrapped


def install() -> bool:
    implementation._install_event_mirror = _safe_event_mirror
    return implementation.install()
