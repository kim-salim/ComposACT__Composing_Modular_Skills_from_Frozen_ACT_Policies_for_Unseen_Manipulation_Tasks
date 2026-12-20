"""Aggregate planner, ACT, and opt-in live transition measurements."""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .common import read_json, summary_stats, write_csv, write_json


TRANSITION_STAGES = {
    "bridge_compute", "connector_compute", "handoff_check",
    "crossfade_update", "queue_commit_extra",
}
STAGE_FIELDS = (
    "schema_version", "source_file", "task_id", "trial_id", "level",
    "handoff_id", "transition_id", "pid", "thread_id", "span_id",
    "parent_span_id", "stage", "operation", "start_ns", "end_ns",
    "duration_ns", "duration_ms", "status", "error", "included_online",
    "exclusion_reason", "selected_generator_type", "candidates_evaluated",
)
B_FIELDS = (
    "schema_version", "source_file", "task_id", "trial_id", "level",
    "handoff_id", "transition_id", "event", "generation", "chunk_id",
    "request_purpose", "status", "failure_reason", "recorded_ns",
    "scheduled_handoff_ns", "scheduled_handoff_source",
    "schedule_revision_reason", "gpu_output_ready_ns", "b_handoff_ready_ns",
    "gpu_wait_latency_ms", "backend_total_latency_ms",
    "total_preparation_latency_ms", "stale",
)
HANDOFF_FIELDS = (
    "schema_version", "task_id", "trial_id", "level", "handoff_id",
    "transition_id", "planned", "started", "completed", "outcome",
    "bridge_compute_ms", "connector_compute_ms", "handoff_check_ms",
    "crossfade_update_ms", "queue_commit_extra_ms", "transition_logic_ms",
    "timed_span_n", "b_request_n", "b_forward_completed_n",
    "additional_reinference_n", "discarded_output_n", "gpu_wait_mean_ms",
    "gpu_wait_p95_ms", "scheduled_handoff_original_ns",
    "scheduled_handoff_final_ns", "schedule_revision_n",
    "b_handoff_ready_ns", "handoff_slack_ms", "readiness_hold_ms",
    "readiness_hold_status", "event_loss", "measurement_valid",
    "invalid_reason",
)
TRIAL_FIELDS = (
    "schema_version", "task_id", "trial_id", "round", "attempt", "level",
    "planned_transition_n", "started_transition_n", "completed_transition_n",
    "failed_transition_n", "trial_started_ns", "trial_ended_ns", "outcome",
    "event_loss", "runtime_event_file_n", "measurement_valid", "invalid_reason",
)


def _read_csvs(paths: Iterable[Path]) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    fields: list[str] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not fields:
                fields = list(reader.fieldnames or [])
            rows.extend(dict(row) for row in reader)
    return rows, fields


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _union_ns(intervals: Iterable[tuple[int, int]]) -> int:
    ordered = sorted((int(start), int(end)) for start, end in intervals if int(end) >= int(start))
    if not ordered:
        return 0
    total = 0
    left, right = ordered[0]
    for start, end in ordered[1:]:
        if start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    return total + right - left


def _load_events(live_dirs: Iterable[Path]) -> list[dict[str, Any]]:
    result = []
    for live_dir in live_dirs:
        for path in sorted(live_dir.rglob("runtime_events_pid_*.jsonl")):
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    result.append({
                        "record_type": "parse_error", "source_file": str(path),
                        "line_number": line_number, "error": str(exc),
                    })
                    continue
                value["source_file"] = str(path)
                result.append(value)
    return result


def _format(stats: dict[str, Any], name: str) -> str:
    value = stats[name]
    return "미측정" if value is None else f"{value:.3f}"


def _table_cell(stats: dict[str, Any] | None, field: str) -> str:
    if not stats or not stats.get("n"):
        return "TBD"
    if field == "mean_sd":
        return f"{stats['mean']:.3f} $\\pm$ {stats['sample_sd']:.3f}"
    if field == "p95":
        return f"{stats['p95']:.3f}"
    if field == "n":
        return str(stats["n"])
    raise KeyError(field)


def _aggregate_runtime(
    events: list[dict[str, Any]],
    task_manifest: dict[str, Any],
    representative: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    task_by_id = {task["task_id"]: task for task in task_manifest["tasks"]}
    level_by_task = {key: value["level"] for key, value in task_by_id.items()}
    transition_map: dict[tuple[str | None, str], str] = {}
    for event in events:
        if event.get("record_type") != "runtime_plan":
            continue
        trial_id = event.get("trial_id")
        for transition in event.get("transitions", []):
            if transition.get("handoff_id"):
                transition_map[(trial_id, transition["handoff_id"])] = transition.get("transition_id")

    spans = [event for event in events if event.get("record_type") == "timed_span"]
    span_index = {(event.get("pid"), event.get("span_id")): event for event in spans}
    # Inherit a handoff from a nested parent (connector and queue spans).
    for _ in range(4):
        changed = False
        for event in spans:
            if event.get("handoff_id") or event.get("parent_span_id") is None:
                continue
            parent = span_index.get((event.get("pid"), event.get("parent_span_id")))
            if parent and parent.get("handoff_id"):
                event["handoff_id"] = parent["handoff_id"]
                changed = True
        if not changed:
            break

    trial_start = {
        event.get("trial_id"): int(event["recorded_ns"])
        for event in events if event.get("record_type") == "trial_start" and event.get("trial_id")
    }
    stage_rows = []
    grouped_spans: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in spans:
        task_id = event.get("task_id")
        trial_id = event.get("trial_id")
        handoff_id = event.get("handoff_id")
        stage = event.get("stage")
        start = int(event.get("start_ns", 0))
        included = stage in TRANSITION_STAGES
        exclusion = None
        if stage == "bridge_compute" and event.get("operation") == "full_flexible_search":
            if trial_id not in trial_start or start < trial_start[trial_id]:
                included = False
                exclusion = "pre_live_nominal_template_search"
        if not handoff_id:
            included = False
            exclusion = exclusion or "handoff_context_unknown"
        if trial_id in trial_start and start < trial_start[trial_id]:
            included = False
            exclusion = exclusion or "before_trial_start"
        transition_id = transition_map.get((trial_id, handoff_id)) if handoff_id else None
        row = {
            "schema_version": "a0509.composact.transition_stage.v1",
            "source_file": event.get("source_file"), "task_id": task_id,
            "trial_id": trial_id, "level": level_by_task.get(task_id),
            "handoff_id": handoff_id, "transition_id": transition_id,
            "pid": event.get("pid"), "thread_id": event.get("thread_id"),
            "span_id": event.get("span_id"), "parent_span_id": event.get("parent_span_id"),
            "stage": stage, "operation": event.get("operation"),
            "start_ns": start, "end_ns": event.get("end_ns"),
            "duration_ns": event.get("duration_ns"),
            "duration_ms": int(event.get("duration_ns", 0)) / 1e6,
            "status": event.get("status"), "error": event.get("error"),
            "included_online": included, "exclusion_reason": exclusion,
            "selected_generator_type": event.get("selected_generator_type"),
            "candidates_evaluated": event.get("candidates_evaluated"),
        }
        stage_rows.append(row)
        if included and task_id and trial_id and handoff_id:
            grouped_spans[(task_id, trial_id, handoff_id)].append(row)

    production = [event for event in events if event.get("record_type") == "production_event"]
    grouped_events: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    b_rows = []
    b_names = {
        "act_b_preview_requested", "act_b_shadow_requested", "act_b_shadow_result",
        "act_b_preview_result_rejected_outer_not_ready", "act_b_prefix_admission",
        "soft_handoff_started", "act_b_full_takeover", "act_b_refresh_queue_hold_started",
    }
    for event in production:
        task_id, trial_id, handoff_id = event.get("task_id"), event.get("trial_id"), event.get("handoff_id")
        if task_id and trial_id and handoff_id:
            grouped_events[(task_id, trial_id, handoff_id)].append(event)
        if event.get("event") in b_names:
            b_rows.append({
                "schema_version": "a0509.composact.b_event.v1",
                "source_file": event.get("source_file"), "task_id": task_id,
                "trial_id": trial_id, "level": level_by_task.get(task_id),
                "handoff_id": handoff_id,
                "transition_id": transition_map.get((trial_id, handoff_id)) if handoff_id else event.get("transition_id"),
                **{key: event.get(key) for key in B_FIELDS if key not in {"schema_version", "source_file", "task_id", "trial_id", "level", "handoff_id", "transition_id"}},
            })

    all_keys = set(grouped_spans) | set(grouped_events)
    handoff_rows = []
    drop_by_trial: Counter[str] = Counter()
    files_by_trial: dict[str, set[str]] = defaultdict(set)
    for event in events:
        trial_id = event.get("trial_id")
        if trial_id:
            files_by_trial[trial_id].add(str(event.get("source_file", "")))
            drop_by_trial[trial_id] += int(event.get("dropped_event_count", 0) or 0)
    for key in sorted(all_keys):
        task_id, trial_id, handoff_id = key
        task = task_by_id.get(task_id, {})
        values = sorted(grouped_spans.get(key, []), key=lambda row: int(row["start_ns"]))
        event_values = sorted(grouped_events.get(key, []), key=lambda row: int(row.get("recorded_ns", 0)))
        by_stage = defaultdict(list)
        for row in values:
            by_stage[row["stage"]].append((int(row["start_ns"]), int(row["end_ns"])))
        transition_ns = _union_ns(
            (int(row["start_ns"]), int(row["end_ns"])) for row in values
        )
        requests = [event for event in event_values if event.get("event") in {"act_b_preview_requested", "act_b_shadow_requested"}]
        results = [event for event in event_values if event.get("event") == "act_b_shadow_result"]
        ready = [event for event in event_values if event.get("event") == "soft_handoff_started"]
        takeovers = [event for event in event_values if event.get("event") in {"act_b_full_takeover", "multi_policy_takeover_committed"}]
        activated_generation = next((event.get("generation") for event in reversed(takeovers) if event.get("generation") is not None), None)
        completed = bool(takeovers)
        started = bool(values or requests or any(event.get("event") == "multi_source_policy_invalidated" for event in event_values))
        failure_events = [event for event in event_values if event.get("event") in {"v2_fail_closed", "endpoint_fallback_entered"}]
        outcome = "completed" if completed else ("failed_or_fallback" if failure_events else ("started_unresolved" if started else "not_started"))
        gpu_waits = [float(event["gpu_wait_latency_ms"]) for event in results if event.get("gpu_wait_latency_ms") is not None]
        schedules = [int(event["scheduled_handoff_ns"]) for event in requests if event.get("scheduled_handoff_ns") is not None]
        ready_ns = next((int(event["b_handoff_ready_ns"]) for event in reversed(ready) if event.get("b_handoff_ready_ns") is not None and (activated_generation is None or event.get("generation") == activated_generation)), None)
        final_schedule = schedules[-1] if schedules else None
        slack = None if final_schedule is None or ready_ns is None else (final_schedule - ready_ns) / 1e6
        completed_generations = {event.get("generation") for event in results if event.get("generation") is not None}
        additional = None if activated_generation is None else sum(event.get("generation") != activated_generation for event in requests)
        discarded = None if activated_generation is None else sum(generation != activated_generation for generation in completed_generations)
        invalid_reasons = []
        if drop_by_trial[trial_id]:
            invalid_reasons.append("writer_event_loss")
        if not values:
            invalid_reasons.append("no_timed_spans")
        if not completed:
            invalid_reasons.append("transition_not_completed")
        row = {
            "schema_version": "a0509.composact.handoff_summary.v1",
            "task_id": task_id, "trial_id": trial_id, "level": task.get("level"),
            "handoff_id": handoff_id, "transition_id": transition_map.get((trial_id, handoff_id)),
            "planned": True, "started": started, "completed": completed, "outcome": outcome,
            **{f"{stage}_ms": _union_ns(by_stage.get(stage, [])) / 1e6 for stage in sorted(TRANSITION_STAGES)},
            "transition_logic_ms": transition_ns / 1e6 if values else None,
            "timed_span_n": len(values), "b_request_n": len(requests),
            "b_forward_completed_n": len(completed_generations),
            "additional_reinference_n": additional, "discarded_output_n": discarded,
            "gpu_wait_mean_ms": None if not gpu_waits else sum(gpu_waits) / len(gpu_waits),
            "gpu_wait_p95_ms": summary_stats(gpu_waits)["p95"],
            "scheduled_handoff_original_ns": schedules[0] if schedules else None,
            "scheduled_handoff_final_ns": final_schedule,
            "schedule_revision_n": max(0, len(schedules) - 1),
            "b_handoff_ready_ns": ready_ns, "handoff_slack_ms": slack,
            "readiness_hold_ms": None,
            "readiness_hold_status": "unknown_not_separable_from_production_events",
            "event_loss": drop_by_trial[trial_id],
            "measurement_valid": not invalid_reasons,
            "invalid_reason": invalid_reasons,
        }
        handoff_rows.append(row)

    # Retain all 25 scheduled attempts, even before/after failures.
    end_events = [event for event in events if event.get("record_type") == "trial_end"]
    start_events = [event for event in events if event.get("record_type") == "trial_start"]
    start_by_trial = {event.get("trial_id"): event for event in start_events if event.get("trial_id")}
    end_by_trial = {event.get("trial_id"): event for event in end_events if event.get("trial_id")}
    handoff_by_trial = defaultdict(list)
    for row in handoff_rows:
        handoff_by_trial[row["trial_id"]].append(row)
    trial_rows = []
    schedule = representative["trial_schedule"]
    known_trials = {value["trial_id"]: value for value in schedule}
    for trial_id in set(known_trials) | set(start_by_trial) | set(end_by_trial) | set(handoff_by_trial):
        spec = known_trials.get(trial_id, {})
        task_id = spec.get("task_id") or (start_by_trial.get(trial_id) or end_by_trial.get(trial_id) or {}).get("task_id")
        task = task_by_id.get(task_id, {})
        handoffs = handoff_by_trial.get(trial_id, [])
        end = end_by_trial.get(trial_id)
        outcome = "not_run" if trial_id not in start_by_trial else (end.get("outcome") if end else "incomplete_or_still_running")
        invalid = []
        if outcome != "completed":
            invalid.append(outcome)
        if drop_by_trial[trial_id]:
            invalid.append("writer_event_loss")
        trial_rows.append({
            "schema_version": "a0509.composact.trial_result.v1",
            "task_id": task_id, "trial_id": trial_id,
            "round": spec.get("round"), "attempt": spec.get("attempt"),
            "level": task.get("level"),
            "planned_transition_n": task.get("policy_switch_count"),
            "started_transition_n": sum(bool(row["started"]) for row in handoffs),
            "completed_transition_n": sum(bool(row["completed"]) for row in handoffs),
            "failed_transition_n": sum(row["outcome"] == "failed_or_fallback" for row in handoffs),
            "trial_started_ns": (start_by_trial.get(trial_id) or {}).get("recorded_ns"),
            "trial_ended_ns": (end or {}).get("recorded_ns"),
            "outcome": outcome, "event_loss": drop_by_trial[trial_id],
            "runtime_event_file_n": len(files_by_trial[trial_id]),
            "measurement_valid": not invalid, "invalid_reason": invalid,
        })
    return stage_rows, b_rows, handoff_rows, sorted(trial_rows, key=lambda row: (row.get("round") or 999, row.get("trial_id") or ""))


def aggregate(
    *, planner_dir: Path, act_dir: Path, live_dirs: list[Path],
    task_manifest_path: Path, representative_path: Path,
    environment_path: Path, qa_paths: list[Path], output_dir: Path,
) -> dict[str, Any]:
    task_manifest = read_json(task_manifest_path)
    representative = read_json(representative_path)
    planning_rows, planning_fields = _read_csvs(sorted(planner_dir.glob("planning_samples_session_*.csv")))
    act_rows, act_fields = _read_csvs(sorted(act_dir.glob("act_reference_samples_session_*.csv")))
    if not planning_rows or not act_rows:
        raise RuntimeError("planner and ACT benchmark samples are both required")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "planning_samples.csv", planning_rows, planning_fields)
    write_csv(output_dir / "act_reference_samples.csv", act_rows, act_fields)
    events = _load_events(live_dirs)
    stage_rows, b_rows, handoff_rows, trial_rows = _aggregate_runtime(events, task_manifest, representative)
    write_csv(output_dir / "transition_stages.csv", stage_rows, STAGE_FIELDS)
    write_csv(output_dir / "b_inference_events.csv", b_rows, B_FIELDS)
    write_csv(output_dir / "handoff_summary.csv", handoff_rows, HANDOFF_FIELDS)
    write_csv(output_dir / "trial_results.csv", trial_rows, TRIAL_FIELDS)

    measured_plans = [row for row in planning_rows if not _bool(row.get("warmup")) and row.get("status") == "plan_found"]
    planner_stats = {
        level: summary_stats(_number(row.get("latency_ms")) for row in measured_plans if row.get("level") == level and _number(row.get("latency_ms")) is not None)
        for level in ("L1", "L2")
    }
    measured_act = [row for row in act_rows if not _bool(row.get("warmup")) and row.get("status") == "ok"]
    act_stats = summary_stats(_number(row.get("latency_ms")) for row in measured_act if _number(row.get("latency_ms")) is not None)
    valid_handoffs = [row for row in handoff_rows if row["measurement_valid"]]
    transition_stats = {
        level: summary_stats(row["transition_logic_ms"] for row in valid_handoffs if row["level"] == level)
        for level in ("L1", "L2")
    }
    qa = [read_json(path) for path in qa_paths if path.is_file()]
    planned_transition_n = sum(int(row.get("planned_transition_n") or 0) for row in trial_rows)
    started_transition_n = sum(int(row["started_transition_n"]) for row in trial_rows)
    completed_transition_n = sum(int(row["completed_transition_n"]) for row in trial_rows)
    summary = {
        "schema_version": "a0509.composact.cost_summary.v1",
        "units": "milliseconds",
        "task_scope": task_manifest["paper_scope_counts"],
        "planner": {
            "L1": planner_stats["L1"], "L2": planner_stats["L2"],
            "measured_n_total": len(measured_plans),
            "failed_or_no_path_n": sum(not _bool(row.get("warmup")) and row.get("status") != "plan_found" for row in planning_rows),
            "path_mismatch_n": sum(not _bool(row.get("warmup")) and not _bool(row.get("path_match")) for row in planning_rows),
        },
        "act_reference": act_stats,
        "online_transition": {
            "L1": transition_stats["L1"], "L2": transition_stats["L2"],
            "valid_transition_n": len(valid_handoffs),
            "invalid_or_incomplete_transition_n": len(handoff_rows) - len(valid_handoffs),
            "planned_transition_n": planned_transition_n,
            "started_transition_n": started_transition_n,
            "completed_transition_n": completed_transition_n,
            "readiness_rate_denominator": started_transition_n,
            "readiness_rate_numerator": sum(row["b_handoff_ready_ns"] is not None for row in handoff_rows),
            "readiness_rate": None if started_transition_n == 0 else sum(row["b_handoff_ready_ns"] is not None for row in handoff_rows) / started_transition_n,
            "additional_reinference": summary_stats(row["additional_reinference_n"] for row in valid_handoffs if row["additional_reinference_n"] is not None),
            "gpu_wait_ms": summary_stats(row["gpu_wait_mean_ms"] for row in valid_handoffs if row["gpu_wait_mean_ms"] is not None),
            "readiness_hold_ms": None,
            "readiness_hold_reason": "not inferred when production events cannot separate B-readiness hold from tracking/settling",
        },
        "qa": qa,
        "interpretation": {
            "dijkstra_and_transition": "additional non-neural execution overhead",
            "act": "fresh neural chunk reference",
            "do_not_sum_as_overall_inference_latency": True,
        },
        "raw_files": {
            "planning": str(output_dir / "planning_samples.csv"),
            "act": str(output_dir / "act_reference_samples.csv"),
            "transition_stages": str(output_dir / "transition_stages.csv"),
            "b_events": str(output_dir / "b_inference_events.csv"),
            "trials": str(output_dir / "trial_results.csv"),
            "handoffs": str(output_dir / "handoff_summary.csv"),
        },
    }
    write_json(output_dir / "summary.json", summary)
    for source, name in (
        (task_manifest_path, "task_manifest_38.json"),
        (representative_path, "representative_25_manifest.json"),
        (environment_path, "execution_environment_manifest.json"),
    ):
        shutil.copy2(source, output_dir / name)

    rows = [
        ("Representative ACT inference", act_stats),
        ("Dijkstra planning, L1", planner_stats["L1"]),
        ("Dijkstra planning, L2", planner_stats["L2"]),
        ("Online transition logic, L1", transition_stats["L1"]),
        ("Online transition logic, L2", transition_stats["L2"]),
    ]
    latex = [
        "% Required packages: \\usepackage{booktabs}",
        "\\begin{table}[!t]", "\\caption{ComposACT computational cost (ms).}",
        "\\label{tab:composact_computational_cost}", "\\centering", "\\small",
        "\\begin{tabular}{lrrr}", "\\toprule",
        "Component & Mean $\\pm$ SD & P95 & N \\\\", "\\midrule",
    ]
    latex.extend(f"{name} & {_table_cell(stats, 'mean_sd')} & {_table_cell(stats, 'p95')} & {_table_cell(stats, 'n')} \\\\" for name, stats in rows)
    latex.extend([
        "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{2pt}\\footnotesize Dijkstra and online transition logic are non-neural additional overheads; ACT is a fresh-chunk neural reference. They are not summed as a single inference latency.",
        "\\end{table}", "",
    ])
    (output_dir / "computational_cost_table.tex").write_text("\n".join(latex), encoding="utf-8")

    report = [
        "# A0509 ComposACT 추가 계산 비용 결과", "",
        "## 핵심 결과", "",
        "Dijkstra와 온라인 전환 로직은 비신경망 추가 오버헤드이며, ACT 값은 fresh 100-step chunk의 신경망 기준값이다. 세 값을 합쳐 `전체 inference latency`로 해석하지 않는다.", "",
        "| 항목 | Mean ± sample SD (ms) | Median (ms) | P95 (ms) | Max (ms) | N |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in rows:
        mean_sd = "미측정" if not stats["n"] else f"{stats['mean']:.3f} ± {stats['sample_sd']:.3f}"
        report.append(f"| {name} | {mean_sd} | {_format(stats, 'median')} | {_format(stats, 'p95')} | {_format(stats, 'max')} | {stats['n']} |")
    report.extend([
        "", "## 측정 상태", "",
        f"- Planner: 본 측정 {len(measured_plans):,}회, 실패/no-path {summary['planner']['failed_or_no_path_n']}회, 경로 불일치 {summary['planner']['path_mismatch_n']}회.",
        f"- ACT: 본 측정 {act_stats['n']:,}회. 데이터 decode·전처리·GPU 전송·모델 로딩·warmup은 타이머 밖이다.",
        f"- 실기 온라인 전환: 유효 {len(valid_handoffs)}회, 미측정/불완전 {len(handoff_rows) - len(valid_handoffs)}회. 로봇 실기는 이번 작업에서 실행하지 않았다.",
        "- `transition_logic_ms`는 중첩/병렬 span의 단순 합이 아니라 동일 monotonic clock 구간의 합집합이다.",
        "- nominal Bridge template의 pre-live cache 계산은 온라인 전환 값에서 제외하고 raw stage에는 제외 사유와 함께 보존한다.",
        "- readiness hold는 B 준비 부족만 분리 가능한 명시적 근거가 없으면 null로 유지한다.",
        "", "## 38-task 범위", "",
        f"활성 v29 inventory는 {task_manifest['active_inventory_counts']['total']}개다. 논문 범위 38개는 L1 30개와 비서랍 출발 L2 8개로 구성되며 task 50과 원본 whole-task 11개는 포함하지 않는다.",
        "", "## 원자료", "",
        f"- `{output_dir / 'planning_samples.csv'}`",
        f"- `{output_dir / 'act_reference_samples.csv'}`",
        f"- `{output_dir / 'transition_stages.csv'}`",
        f"- `{output_dir / 'b_inference_events.csv'}`",
        f"- `{output_dir / 'trial_results.csv'}`",
        f"- `{output_dir / 'handoff_summary.csv'}`",
    ])
    (output_dir / "report_ko.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-dir", type=Path, required=True)
    parser.add_argument("--act-dir", type=Path, required=True)
    parser.add_argument("--live-dir", type=Path, action="append", default=[])
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--representative", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--qa", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = aggregate(
        planner_dir=args.planner_dir, act_dir=args.act_dir, live_dirs=args.live_dir,
        task_manifest_path=args.task_manifest, representative_path=args.representative,
        environment_path=args.environment, qa_paths=args.qa, output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
