"""Final runtime installer: safe event mirror plus queue/handoff association."""

from __future__ import annotations

import functools

from .runtime_instrumentation_safe import install as install_base


def install() -> bool:
    changed = install_base()
    from composact_cost.runtime_instrumentation import _remember
    from lerobot_robot_doosan_a0509.task_c_handoff.coordinator import TaskCHandoffV2Coordinator

    original = TaskCHandoffV2Coordinator.__init__
    if not getattr(original, "_a0509_cost_context_associated", False):
        @functools.wraps(original)
        def associated_init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            manifest = getattr(self, "manifest", None)
            metadata = {
                "handoff_id": getattr(manifest, "handoff_id", None),
                "composition_id": getattr(manifest, "composition_id", None),
            }
            _remember(self, **metadata)
            successor = getattr(self, "successor", None)
            if successor is not None:
                _remember(successor, **metadata)
                session = getattr(successor, "session", None)
                if session is not None:
                    _remember(session, **metadata)
        setattr(associated_init, "_a0509_cost_context_associated", True)
        TaskCHandoffV2Coordinator.__init__ = associated_init
    return changed
