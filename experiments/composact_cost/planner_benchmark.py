"""Repeated command-free timing of the production Level-2 UCS function."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .common import canonical_json, read_json, write_csv, write_json
from .paths import CATALOG, EXPERIMENT_ROOT, PROJECT_ROOT, REGISTRY, add_project_import_paths


FIELDS = (
    "schema_version",
    "session",
    "seed",
    "sample_index",
    "task_number",
    "task_id",
    "audit_id",
    "level",
    "policy_switch_count",
    "warmup",
    "start_ns",
    "end_ns",
    "latency_ns",
    "latency_ms",
    "status",
    "error",
    "path",
    "expected_path",
    "path_match",
    "policy_sequence",
    "total_cost",
    "expanded_states",
    "generated_states",
    "stale_frontier_entries",
    "rejected_total",
    "rejected_reason_counts",
    "diagnostics_sha256",
    "cache_hit",
    "cache_contract",
    "max_plans",
)


def _flatten_rejections(diagnostics: Any) -> tuple[int, dict[str, int]]:
    reasons: Counter[str] = Counter()
    for per_operator in diagnostics.rejected_by_operator.values():
        reasons.update({str(key): int(value) for key, value in per_operator.items()})
    return sum(reasons.values()), dict(sorted(reasons.items()))


def run_session(
    *,
    task_manifest: Path,
    output_dir: Path,
    session: int,
    seed: int,
    warmup_per_task: int,
    samples_per_task: int,
) -> dict[str, Any]:
    add_project_import_paths()
    from paper.offline import load_planning_catalog
    from lerobot_robot_doosan_a0509.interior_policy.episode_control import EpisodePlanRequest
    from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import EdgeRuntimeRegistry, uniform_cost_search_level2

    scope = read_json(task_manifest)
    catalog = load_planning_catalog()
    registry = EdgeRuntimeRegistry.load(REGISTRY)
    prepared: dict[str, tuple[dict[str, Any], Any, tuple[Any, ...]]] = {}
    for task in scope["tasks"]:
        request = EpisodePlanRequest.from_mapping(task["request"], catalog=catalog)
        operators = tuple(catalog.by_id[item] for item in request.enabled_operator_ids)
        prepared[task["task_id"]] = (task, request, operators)

    rng = random.Random(seed)
    schedule: list[tuple[str, bool]] = []
    for task_id in prepared:
        schedule.extend((task_id, True) for _ in range(warmup_per_task))
    rng.shuffle(schedule)
    measured: list[tuple[str, bool]] = []
    for task_id in prepared:
        measured.extend((task_id, False) for _ in range(samples_per_task))
    rng.shuffle(measured)
    schedule.extend(measured)

    rows: list[dict[str, Any]] = []
    for sample_index, (task_id, warmup) in enumerate(schedule):
        task, request, operators = prepared[task_id]
        started_ns = time.perf_counter_ns()
        try:
            result = uniform_cost_search_level2(
                request.initial_state,
                request.goal,
                operators,
                registry,
                cost_config=request.cost_config,
                max_plans=request.max_plans,
                bridge_admission_mode=request.bridge_admission_mode,
                allow_intermediate_release=request.allow_intermediate_release,
            )
        except BaseException as exc:
            ended_ns = time.perf_counter_ns()
            row = {
                "status": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "path": None,
                "policy_sequence": None,
                "total_cost": None,
                "expanded_states": None,
                "generated_states": None,
                "stale_frontier_entries": None,
                "rejected_total": None,
                "rejected_reason_counts": None,
                "diagnostics_sha256": None,
                "path_match": False,
            }
        else:
            ended_ns = time.perf_counter_ns()
            plan = result.best_plan
            rejected_total, rejection_counts = _flatten_rejections(result.diagnostics)
            diagnostic_record = result.diagnostics.to_record()
            row = {
                "status": "no_path" if plan is None else "plan_found",
                "error": None,
                "path": None if plan is None else list(plan.operator_ids),
                "policy_sequence": None if plan is None else list(plan.policy_sequence),
                "total_cost": None if plan is None else plan.total_cost,
                "expanded_states": result.diagnostics.expanded_states,
                "generated_states": result.diagnostics.generated_states,
                "stale_frontier_entries": result.diagnostics.stale_frontier_entries,
                "rejected_total": rejected_total,
                "rejected_reason_counts": rejection_counts,
                "diagnostics_sha256": hashlib.sha256(canonical_json(diagnostic_record).encode()).hexdigest(),
                "path_match": plan is not None and list(plan.operator_ids) == task["operator_path"],
            }
        latency_ns = ended_ns - started_ns
        rows.append(
            {
                "schema_version": "a0509.composact.planning_sample.v1",
                "session": session,
                "seed": seed,
                "sample_index": sample_index,
                "task_number": task["task_number"],
                "task_id": task_id,
                "audit_id": task["audit_id"],
                "level": task["level"],
                "policy_switch_count": task["policy_switch_count"],
                "warmup": warmup,
                "start_ns": started_ns,
                "end_ns": ended_ns,
                "latency_ns": latency_ns,
                "latency_ms": latency_ns / 1e6,
                "expected_path": task["operator_path"],
                "cache_hit": False,
                "cache_contract": "production UCS has no result cache; fresh local frontier/best_cost each call",
                "max_plans": request.max_plans,
                **row,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"planning_samples_session_{session}.csv"
    write_csv(csv_path, rows, FIELDS)
    measured_rows = [row for row in rows if not row["warmup"]]
    metadata = {
        "schema_version": "a0509.composact.planning_session.v1",
        "session": session,
        "seed": seed,
        "task_manifest": str(task_manifest.resolve()),
        "task_count": len(prepared),
        "level_counts": dict(Counter(task["level"] for task, _, _ in prepared.values())),
        "warmup_per_task": warmup_per_task,
        "samples_per_task": samples_per_task,
        "warmup_n": len(rows) - len(measured_rows),
        "measurement_n": len(measured_rows),
        "plan_found_n": sum(row["status"] == "plan_found" for row in measured_rows),
        "path_match_n": sum(bool(row["path_match"]) for row in measured_rows),
        "failed_n": sum(row["status"] != "plan_found" for row in measured_rows),
        "timer": "time.perf_counter_ns",
        "timer_boundary": "immediately before uniform_cost_search_level2 through its return/exception",
        "preloaded_outside_timer": ["operator catalog", "edge registry", "WorldState", "goal", "operator tuple"],
        "included": ["dynamic registry admission construction", "operator ordering", "frontier expansion", "precondition/admission checks", "edge lookup", "cost", "path reconstruction"],
        "excluded": ["GUI", "JSON file I/O", "catalog/registry loading", "request parsing", "printing"],
        "csv": str(csv_path),
    }
    write_json(output_dir / f"planning_session_{session}.json", metadata)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=Path, default=EXPERIMENT_ROOT / "task_manifest_38.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup-per-task", type=int, default=10)
    parser.add_argument("--samples-per-task", type=int, default=100)
    args = parser.parse_args(argv)
    result = run_session(
        task_manifest=args.task_manifest,
        output_dir=args.output_dir,
        session=args.session,
        seed=args.seed,
        warmup_per_task=args.warmup_per_task,
        samples_per_task=args.samples_per_task,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
