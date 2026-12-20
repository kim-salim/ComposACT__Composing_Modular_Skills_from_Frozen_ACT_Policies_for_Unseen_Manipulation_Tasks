"""Non-blocking per-process event recorder for live transition instrumentation."""

from __future__ import annotations

import atexit
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any


def _read_mapping(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("JSON root is not a mapping")
    return value


def _load_manual_context() -> dict[str, Any]:
    path = os.environ.get("A0509_COST_CONTEXT_FILE", "")
    if not path:
        return {}
    try:
        return _read_mapping(Path(path))
    except BaseException as exc:
        return {"context_error": f"{type(exc).__name__}: {exc}", "context_path": path}


def _load_auto_plan_context() -> dict[str, Any]:
    """Derive stable per-web-run metadata without touching production inputs."""

    raw_plan_path = os.environ.get("MULTI_STAGE_PLAN", "")
    if not raw_plan_path:
        return {
            "context_source": "auto_plan",
            "auto_context_status": "multi_stage_plan_env_missing",
        }
    plan_path = Path(raw_plan_path).expanduser().resolve()
    try:
        plan = _read_mapping(plan_path)
    except BaseException as exc:
        return {
            "context_source": "auto_plan",
            "auto_context_status": "plan_read_failed",
            "context_error": f"{type(exc).__name__}: {exc}",
            "multi_stage_plan": str(plan_path),
        }

    provenance = plan.get("planner_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    operators = provenance.get("operators")
    operator_path = [str(value) for value in operators] if isinstance(operators, list) else []
    manifest_path = Path(
        os.environ.get(
            "A0509_COST_TASK_MANIFEST",
            str(Path(__file__).resolve().parents[1] / "task_manifest_38.json"),
        )
    ).expanduser().resolve()
    matches: list[dict[str, Any]] = []
    manifest_error = None
    try:
        manifest = _read_mapping(manifest_path)
        matches = [
            task for task in manifest.get("tasks", [])
            if isinstance(task, dict)
            and [str(value) for value in task.get("operator_path", [])] == operator_path
        ]
    except BaseException as exc:
        manifest_error = f"{type(exc).__name__}: {exc}"

    web_run_id = plan_path.parent.name
    result: dict[str, Any] = {
        "schema_version": "a0509.composact.auto_live_trial_context.v1",
        "context_source": "auto_plan",
        "trial_id": f"auto_{web_run_id}",
        "web_run_id": web_run_id,
        "multi_stage_plan": str(plan_path),
        "composition_id": plan.get("composition_id"),
        "operator_path": operator_path,
        "task_manifest_path": str(manifest_path),
        "round": None,
        "attempt": None,
    }
    if len(matches) == 1:
        result.update(
            {
                "auto_context_status": "matched_unique_operator_path",
                "task_id": matches[0].get("task_id"),
                "level": matches[0].get("level"),
            }
        )
    elif not matches:
        result.update(
            {
                "auto_context_status": "outside_or_unmatched_task_manifest",
                "task_id": None,
                "level": None,
            }
        )
    else:
        result.update(
            {
                "auto_context_status": "ambiguous_operator_path",
                "task_id": None,
                "level": None,
                "matched_task_ids": [value.get("task_id") for value in matches],
            }
        )
    if manifest_error is not None:
        result["task_manifest_error"] = manifest_error
    return result


def _load_context() -> dict[str, Any]:
    mode = os.environ.get("A0509_COST_CONTEXT_MODE", "manual").strip().lower()
    if mode == "auto_plan":
        return _load_auto_plan_context()
    manual = _load_manual_context()
    if mode == "auto_fallback" and not manual.get("trial_id"):
        return _load_auto_plan_context()
    return manual


def _record_context(context: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "task_id", "trial_id", "round", "attempt", "level",
        "context_source", "auto_context_status", "web_run_id",
        "multi_stage_plan", "composition_id", "operator_path",
    )
    return {key: context.get(key) for key in keys}


class RuntimeRecorder:
    """Control-facing calls enqueue only; one daemon thread owns file I/O."""

    def __init__(self) -> None:
        output = os.environ.get("A0509_COST_RUN_DIR", "")
        if not output:
            raise RuntimeError("A0509_COST_RUN_DIR is required when instrumentation is enabled")
        self.output_dir = Path(output).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.path = self.output_dir / f"runtime_events_pid_{self.pid}.jsonl"
        self.context = _load_context()
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(
            maxsize=int(os.environ.get("A0509_COST_EVENT_QUEUE_CAPACITY", "65536"))
        )
        self._sequence = 0
        self._dropped = 0
        self._closed = False
        self._thread = threading.Thread(
            target=self._writer,
            name=f"a0509-cost-writer-{self.pid}",
            daemon=True,
        )
        self._thread.start()
        self.emit(
            "recorder_started",
            instrumentation_version="a0509.composact.cost.v1",
            argv=list(__import__("sys").argv),
            multi_stage_plan=os.environ.get("MULTI_STAGE_PLAN"),
        )
        atexit.register(self.close)

    @property
    def dropped(self) -> int:
        return self._dropped

    def emit(self, record_type: str, **details: Any) -> None:
        if self._closed:
            return
        self._sequence += 1
        record = {
            "schema_version": "a0509.composact.runtime_event.v1",
            "record_type": record_type,
            "sequence": self._sequence,
            "pid": self.pid,
            "thread_id": threading.get_native_id(),
            "recorded_ns": time.perf_counter_ns(),
            **_record_context(self.context),
            **details,
        }
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self._dropped += 1

    def _writer(self) -> None:
        with self.path.open("a", encoding="utf-8", buffering=1) as stream:
            while True:
                item = self._queue.get()
                if item is None:
                    final = {
                        "schema_version": "a0509.composact.runtime_event.v1",
                        "record_type": "recorder_stopped",
                        "sequence": self._sequence + 1,
                        "pid": self.pid,
                        "thread_id": threading.get_native_id(),
                        "recorded_ns": time.perf_counter_ns(),
                        "dropped_event_count": self._dropped,
                        **_record_context(self.context),
                    }
                    stream.write(json.dumps(final, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                    stream.flush()
                    return
                stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True, default=str) + "\n")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # The writer drains concurrently; startup/teardown may wait but the
            # fixed-rate control path never calls close.
            self._queue.put(None, timeout=2.0)
        self._thread.join(timeout=3.0)


_RECORDER: RuntimeRecorder | None = None


def recorder() -> RuntimeRecorder:
    global _RECORDER
    if _RECORDER is None:
        _RECORDER = RuntimeRecorder()
    return _RECORDER
