#!/usr/bin/env python3
"""Initialize or finalize a one-start/one-stop ComposACT cost recording session.

The manager reads only external instrumentation JSONL and Multi-V2 plan JSON.
It never imports ROS or robot-control modules and never changes production files.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from composact_cost.common import read_json, write_csv, write_json


STATE_SCHEMA = "a0509.composact.cost_recording_session.v1"
SUMMARY_SCHEMA = "a0509.composact.cost_recording_session_summary.v1"
TRIAL_SCHEMA = "a0509.composact.cost_recording_session_trial.v1"
TRIAL_FIELDS = (
    "schema_version", "session_index", "round", "attempt", "trial_id", "web_run_id", "task_id",
    "level", "auto_context_status", "composition_id", "operator_path",
    "multi_stage_plan", "first_recorded_ns", "last_recorded_ns",
    "runtime_event_file_n", "pid_n", "event_n", "parse_error_n",
    "recorder_started_n", "recorder_stopped_n", "unclosed_writer_file_n",
    "writer_drop_n", "trial_start_n", "trial_end_n", "trial_outcomes",
    "planned_transition_n", "started_transition_n", "completed_transition_n",
    "outcome", "plan_reused_multiple_attempts", "measurement_valid",
    "measurement_issues",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _plan_info(plan_path: str, task_manifest: dict[str, Any]) -> dict[str, Any]:
    if not plan_path:
        return {
            "web_run_id": None,
            "composition_id": None,
            "operator_path": [],
            "task_id": None,
            "level": None,
            "auto_context_status": "multi_stage_plan_missing",
            "planned_transition_n": 0,
        }
    path = Path(plan_path)
    try:
        plan = read_json(path)
    except BaseException as exc:
        return {
            "web_run_id": path.parent.name,
            "composition_id": None,
            "operator_path": [],
            "task_id": None,
            "level": None,
            "auto_context_status": f"plan_read_failed:{type(exc).__name__}",
            "planned_transition_n": 0,
        }
    provenance = plan.get("planner_provenance") or {}
    operator_path = [str(value) for value in provenance.get("operators") or []]
    matches = [
        task for task in task_manifest.get("tasks", [])
        if [str(value) for value in task.get("operator_path") or []] == operator_path
    ]
    if len(matches) == 1:
        task_id = matches[0].get("task_id")
        level = matches[0].get("level")
        match_status = "matched_unique_operator_path"
    elif not matches:
        task_id = None
        level = None
        match_status = "outside_or_unmatched_task_manifest"
    else:
        task_id = None
        level = None
        match_status = "ambiguous_operator_path"
    return {
        "web_run_id": path.parent.name,
        "composition_id": plan.get("composition_id"),
        "operator_path": operator_path,
        "task_id": task_id,
        "level": level,
        "auto_context_status": match_status,
        "planned_transition_n": len(plan.get("transitions") or []),
    }


def _load_event_groups(run_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(run_dir.rglob("runtime_events_pid_*.jsonl")):
        records: list[dict[str, Any]] = []
        parse_error_n = 0
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise TypeError("event is not a mapping")
            except BaseException as exc:
                parse_error_n += 1
                value = {
                    "record_type": "parse_error",
                    "line_number": line_number,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            value["source_file"] = str(path)
            records.append(value)
        plan_path = next(
            (
                str(value.get("multi_stage_plan") or value.get("plan_path"))
                for value in records
                if value.get("multi_stage_plan") or value.get("plan_path")
            ),
            "",
        )
        group_key = plan_path or f"unresolved::{path.name}"
        groups[group_key].extend(records)
        file_meta[str(path)] = {
            "plan_path": plan_path,
            "parse_error_n": parse_error_n,
            "started": any(value.get("record_type") == "recorder_started" for value in records),
            "stopped": any(value.get("record_type") == "recorder_stopped" for value in records),
        }
    return groups, file_meta


def _last_record_type(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - 8192), os.SEEK_SET)
            lines = [line for line in stream.read().splitlines() if line.strip()]
        if not lines:
            return None
        value = json.loads(lines[-1].decode("utf-8"))
        return value.get("record_type") if isinstance(value, dict) else None
    except BaseException:
        return None


def _wait_for_writer_settle(run_dir: Path, timeout_s: float) -> dict[str, Any]:
    """Wait after GUI exit until event files are stable and end in stop records."""

    started = time.monotonic()
    previous: tuple[tuple[str, int, int, str | None], ...] | None = None
    stable_since: float | None = None
    while True:
        files = sorted(run_dir.rglob("runtime_events_pid_*.jsonl"))
        snapshot = tuple(
            (
                str(path),
                path.stat().st_size,
                path.stat().st_mtime_ns,
                _last_record_type(path),
            )
            for path in files
        )
        now = time.monotonic()
        all_closed = all(value[3] == "recorder_stopped" for value in snapshot)
        if snapshot == previous and all_closed:
            stable_since = stable_since if stable_since is not None else now
            if now - stable_since >= 0.5:
                return {
                    "waited_s": now - started,
                    "timed_out": False,
                    "event_file_n": len(snapshot),
                    "all_writers_closed": True,
                }
        else:
            stable_since = None
        if now - started >= max(0.0, timeout_s):
            return {
                "waited_s": now - started,
                "timed_out": True,
                "event_file_n": len(snapshot),
                "all_writers_closed": all_closed,
            }
        previous = snapshot
        time.sleep(0.1)


def initialize(run_dir: Path, task_manifest: Path, launcher: str) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "recording_session_state.json"
    if state_path.exists():
        raise RuntimeError(f"recording session already initialized: {state_path}")
    state = {
        "schema_version": STATE_SCHEMA,
        "run_id": run_dir.name,
        "status": "recording",
        "started_at_utc": _utc_now(),
        "started_wall_time_ns": time.time_ns(),
        "session_manager_pid": os.getpid(),
        "hostname": socket.gethostname(),
        "launcher": launcher,
        "task_manifest": str(task_manifest.resolve()),
        "context_mode": "auto_plan",
        "recording_scope": "transition_computation_events_only",
        "rosbag_recording": False,
        "video_recording": False,
        "robot_command_issued_by_manager": False,
    }
    write_json(state_path, state)
    return state


def finalize(
    run_dir: Path,
    task_manifest_path: Path,
    launcher_exit_code: int | None,
    termination_signal: str | None,
    settle_timeout_s: float = 0.0,
) -> dict[str, Any]:
    writer_settle = _wait_for_writer_settle(run_dir, settle_timeout_s)
    task_manifest = read_json(task_manifest_path)
    groups, file_meta = _load_event_groups(run_dir)
    rows: list[dict[str, Any]] = []
    for plan_path, values in groups.items():
        actual_plan_path = "" if plan_path.startswith("unresolved::") else plan_path
        plan = _plan_info(actual_plan_path, task_manifest)
        files = {str(value.get("source_file")) for value in values if value.get("source_file")}
        pids = {value.get("pid") for value in values if value.get("pid") is not None}
        event_times = [
            int(value["recorded_ns"]) for value in values
            if isinstance(value.get("recorded_ns"), int)
        ]
        start_events = [value for value in values if value.get("record_type") == "trial_start"]
        end_events = [value for value in values if value.get("record_type") == "trial_end"]
        runtime_plans = [value for value in values if value.get("record_type") == "runtime_plan"]
        production = [value for value in values if value.get("record_type") == "production_event"]
        trial_ids = {
            str(value.get("trial_id")) for value in values if value.get("trial_id")
        }
        event_task_ids = {
            str(value.get("task_id")) for value in values if value.get("task_id")
        }
        context_statuses = {
            str(value.get("auto_context_status"))
            for value in values if value.get("auto_context_status")
        }
        handoff_started = {
            str(value.get("handoff_id")) for value in production
            if value.get("handoff_id")
            and value.get("event") in {
                "multi_requested_bridge_ready", "multi_source_policy_invalidated",
                "act_b_preview_requested", "act_b_shadow_requested",
                "soft_handoff_started", "act_b_full_takeover",
                "multi_policy_takeover_committed",
            }
        }
        handoff_completed = {
            str(value.get("handoff_id")) for value in production
            if value.get("handoff_id")
            and value.get("event") in {"act_b_full_takeover", "multi_policy_takeover_committed"}
        }
        planned_transition_n = max(
            [plan["planned_transition_n"]]
            + [len(value.get("transitions") or []) for value in runtime_plans]
        )
        outcomes = [str(value.get("outcome") or "unknown") for value in end_events]
        if "completed" in outcomes:
            outcome = "completed"
        elif outcomes:
            outcome = "failed"
        elif start_events:
            outcome = "incomplete_or_interrupted"
        else:
            outcome = "not_started"
        drop_n = sum(
            int(value.get("dropped_event_count") or 0)
            for value in values if value.get("record_type") == "recorder_stopped"
        )
        parse_error_n = sum(file_meta[path]["parse_error_n"] for path in files)
        unclosed_n = sum(
            bool(file_meta[path]["started"] and not file_meta[path]["stopped"])
            for path in files
        )
        issues: list[str] = []
        if parse_error_n:
            issues.append("json_parse_error")
        if drop_n:
            issues.append("writer_event_loss")
        if unclosed_n:
            issues.append("writer_not_cleanly_closed")
        if len(trial_ids) > 1:
            issues.append("multiple_trial_ids_for_one_plan")
        if len(event_task_ids) > 1:
            issues.append("multiple_task_ids_for_one_plan")
        if len(start_events) > 1:
            issues.append("plan_reused_multiple_attempts")
        if not actual_plan_path:
            issues.append("multi_stage_plan_unresolved")
        if plan["task_id"] is None:
            issues.append("task_not_in_fixed_38_manifest")
        trial_id = next(iter(trial_ids), f"auto_{plan['web_run_id'] or Path(plan_path).stem}")
        rows.append(
            {
                "schema_version": TRIAL_SCHEMA,
                "session_index": 0,
                "trial_id": trial_id,
                "web_run_id": plan["web_run_id"],
                "task_id": next(iter(event_task_ids), plan["task_id"]),
                "level": plan["level"],
                "auto_context_status": ";".join(sorted(context_statuses)) or plan["auto_context_status"],
                "composition_id": plan["composition_id"],
                "operator_path": plan["operator_path"],
                "multi_stage_plan": actual_plan_path,
                "first_recorded_ns": min(event_times) if event_times else None,
                "last_recorded_ns": max(event_times) if event_times else None,
                "runtime_event_file_n": len(files),
                "pid_n": len(pids),
                "event_n": len(values),
                "parse_error_n": parse_error_n,
                "recorder_started_n": sum(value.get("record_type") == "recorder_started" for value in values),
                "recorder_stopped_n": sum(value.get("record_type") == "recorder_stopped" for value in values),
                "unclosed_writer_file_n": unclosed_n,
                "writer_drop_n": drop_n,
                "trial_start_n": len(start_events),
                "trial_end_n": len(end_events),
                "trial_outcomes": outcomes,
                "planned_transition_n": planned_transition_n,
                "started_transition_n": len(handoff_started),
                "completed_transition_n": len(handoff_completed),
                "outcome": outcome,
                "plan_reused_multiple_attempts": len(start_events) > 1,
                "measurement_valid": not issues,
                "measurement_issues": issues,
            }
        )
    rows.sort(key=lambda value: (value["first_recorded_ns"] is None, value["first_recorded_ns"] or 0))
    occurrence_by_task: Counter[str] = Counter()
    for index, row in enumerate(rows, start=1):
        row["session_index"] = index
        if row["task_id"] is not None:
            occurrence_by_task[str(row["task_id"])] += 1
            row["round"] = occurrence_by_task[str(row["task_id"])]
            row["attempt"] = 1
        else:
            row["round"] = None
            row["attempt"] = None

    automatic_schedule = {
        "schema_version": "a0509.composact.auto_recording_schedule.v1",
        "source": "recording_session_trials_sorted_by_first_monotonic_event",
        "run_id": run_dir.name,
        "trial_schedule": [
            {
                "order": row["session_index"],
                "round": row["round"],
                "attempt": row["attempt"],
                "task_id": row["task_id"],
                "trial_id": row["trial_id"],
                "web_run_id": row["web_run_id"],
                "outcome": row["outcome"],
            }
            for row in rows if row["task_id"] is not None
        ],
    }

    summary = {
        "schema_version": SUMMARY_SCHEMA,
        "run_id": run_dir.name,
        "finalized_at_utc": _utc_now(),
        "finalized_wall_time_ns": time.time_ns(),
        "launcher_exit_code": launcher_exit_code,
        "termination_signal": termination_signal,
        "writer_settle": writer_settle,
        "task_manifest": str(task_manifest_path.resolve()),
        "recording_scope": "transition_computation_events_only",
        "rosbag_recording": False,
        "video_recording": False,
        "robot_command_issued_by_manager": False,
        "counts": {
            "web_run_or_unresolved_group_n": len(rows),
            "matched_task_run_n": sum(row["task_id"] is not None for row in rows),
            "completed_trial_n": sum(row["outcome"] == "completed" for row in rows),
            "failed_trial_n": sum(row["outcome"] == "failed" for row in rows),
            "incomplete_or_interrupted_trial_n": sum(row["outcome"] == "incomplete_or_interrupted" for row in rows),
            "not_started_run_n": sum(row["outcome"] == "not_started" for row in rows),
            "valid_recording_n": sum(bool(row["measurement_valid"]) for row in rows),
            "recording_with_issue_n": sum(not bool(row["measurement_valid"]) for row in rows),
            "writer_drop_total": sum(int(row["writer_drop_n"]) for row in rows),
            "completed_transition_total": sum(int(row["completed_transition_n"]) for row in rows),
        },
        "issue_counts": dict(
            Counter(issue for row in rows for issue in row["measurement_issues"])
        ),
        "trials": rows,
    }
    write_csv(run_dir / "recording_session_trials.csv", rows, TRIAL_FIELDS)
    write_json(run_dir / "recording_session_summary.json", summary)
    write_json(run_dir / "recording_session_schedule.json", automatic_schedule)

    state_path = run_dir / "recording_session_state.json"
    state = read_json(state_path) if state_path.is_file() else {
        "schema_version": STATE_SCHEMA,
        "run_id": run_dir.name,
        "started_at_utc": None,
    }
    state.update(
        {
            "status": "finalized",
            "finalized_at_utc": summary["finalized_at_utc"],
            "finalized_wall_time_ns": summary["finalized_wall_time_ns"],
            "launcher_exit_code": launcher_exit_code,
            "termination_signal": termination_signal,
            "summary_path": str(run_dir / "recording_session_summary.json"),
            "trial_inventory_path": str(run_dir / "recording_session_trials.csv"),
            "automatic_schedule_path": str(run_dir / "recording_session_schedule.json"),
        }
    )
    write_json(state_path, state)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=Path("experiments/task_manifest_38.json"),
    )
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--initialize", action="store_true")
    operation.add_argument("--finalize", action="store_true")
    parser.add_argument("--launcher", default="")
    parser.add_argument("--launcher-exit-code", type=int)
    parser.add_argument("--termination-signal")
    parser.add_argument("--settle-timeout-s", type=float, default=5.0)
    args = parser.parse_args()
    if args.initialize:
        result = initialize(args.run_dir, args.task_manifest, args.launcher)
    else:
        result = finalize(
            args.run_dir,
            args.task_manifest,
            args.launcher_exit_code,
            args.termination_signal,
            args.settle_timeout_s,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
