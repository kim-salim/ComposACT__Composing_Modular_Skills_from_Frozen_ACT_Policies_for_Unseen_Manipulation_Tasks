#!/usr/bin/env python3
"""Extract objective production timing already present in v29 Multi-V2 traces.

This is a read-only extractor for the two production repositories and
``external/a0509_web_runs``.  It writes only to the external computational
cost experiment result directory.  Historical production traces directly time
adaptive Bridge search and ACT-B backend inference; they do not contain
callable-level timers for every non-neural handoff/crossfade/queue operation.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from composact_cost.common import (
    canonical_json,
    read_json,
    sha256_file,
    summary_stats,
    write_csv,
    write_json,
)


SCHEMA = "a0509.composact.historical_v29_transition.v1"
EXPECTED_CATALOG_ID = (
    "a0509_t1_t11_semantic_v8_t10_1_zyz_positive_b_20260914"
)
EXPECTED_BRIDGE_PROFILE = "v20_endpoint_consensus_realign"
EXPECTED_BRIDGE_MODE = "flexible_level2"

RUN_FIELDS = (
    "schema_version", "run_id", "run_date", "task_id", "audit_id", "level",
    "in_paper_38_scope", "composition_id", "operator_path", "plan_path",
    "plan_sha256", "trace_path", "trace_sha256", "catalog_id",
    "catalog_path", "catalog_sha256", "registry_path", "registry_sha256",
    "runtime_command_profile_id", "bridge_transition_profile_id",
    "bridge_admission_mode", "forward_only", "allow_intermediate_release",
    "planned_transition_n", "accepted_bridge_n", "completed_takeover_n",
    "handoff_b_result_n", "endpoint_fallback_n", "source_identity_match",
    "trace_available", "run_exclusion_reasons",
)

TRANSITION_FIELDS = (
    "schema_version", "run_id", "run_date", "task_id", "audit_id", "level",
    "in_paper_38_scope", "composition_id", "operator_path",
    "transition_index", "transition_id", "handoff_id", "source_operator",
    "successor_operator", "source_stage", "successor_stage",
    "bridge_ready_timestamp_s", "bridge_generation_latency_ms",
    "bridge_worker_search_latency_ms", "bridge_request_to_poll_latency_ms",
    "bridge_internal_latency_abs_delta_ms", "bridge_candidates_evaluated",
    "bridge_candidates_hard_passed", "bridge_generator_type",
    "bridge_transition_started", "bridge_execution_started",
    "prefix_admission_pass", "soft_handoff_started", "takeover_completed",
    "takeover_generation", "takeover_timestamp_s", "endpoint_fallback_used",
    "handoff_b_result_found", "b_gpu_inference_latency_ms",
    "b_backend_total_latency_ms", "b_total_preparation_latency_ms",
    "b_gpu_wait_latency_ms", "b_snapshot_latency_ms",
    "preview_b_result_n", "preview_gpu_inference_sum_ms",
    "handoff_b_result_n", "additional_handoff_attempt_n",
    "bridge_measurement_valid", "b_measurement_valid",
    "paper_bridge_included", "paper_b_included", "exclusion_reasons",
    "plan_path", "trace_path",
)

B_FIELDS = (
    "schema_version", "run_id", "run_date", "task_id", "audit_id", "level",
    "in_paper_38_scope", "composition_id", "transition_id", "handoff_id",
    "event_timestamp_s", "request_purpose", "generation", "status", "stale",
    "failure_reason", "selected_for_takeover", "prefix_admission_pass",
    "takeover_completed", "gpu_inference_latency_ms",
    "backend_total_latency_ms", "total_preparation_latency_ms",
    "gpu_wait_latency_ms", "snapshot_latency_ms", "request_timestamp_s",
    "completion_timestamp_s", "trace_path",
)


def _event_time(value: dict[str, Any]) -> float:
    raw = value.get("timestamp_s")
    return float(raw) if isinstance(raw, (int, float)) else math.inf


def _numeric(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _load_trace(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.is_file():
        return records, ["trace_missing"]
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"trace_json_error_line_{number}:{exc.msg}")
    return records, errors


def _last_before(
    records: Iterable[dict[str, Any]], timestamp_s: float
) -> dict[str, Any] | None:
    values = [value for value in records if _event_time(value) <= timestamp_s]
    return max(values, key=_event_time) if values else None


def _first_after(
    records: Iterable[dict[str, Any]], timestamp_s: float
) -> dict[str, Any] | None:
    values = [value for value in records if _event_time(value) >= timestamp_s]
    return min(values, key=_event_time) if values else None


def _manifest_handoff_id(transition: dict[str, Any]) -> str | None:
    raw = transition.get("handoff_manifest")
    if not raw:
        return None
    path = Path(str(raw))
    if not path.is_file():
        return None
    try:
        return read_json(path).get("handoff_id")
    except (OSError, ValueError, TypeError):
        return None


def _stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    return summary_stats(
        value for value in values
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    )


def _latex_cell(stats: dict[str, Any], field: str) -> str:
    if not stats.get("n"):
        return "TBD"
    if field == "mean_sd":
        return f"{stats['mean']:.3f} $\\pm$ {stats['sample_sd']:.3f}"
    if field == "p95":
        return f"{stats['p95']:.3f}"
    if field == "n":
        return str(stats["n"])
    raise KeyError(field)


def _table(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for label, metric in (
        ("Adaptive Bridge generation, L1", "bridge_generation_ms"),
        ("Adaptive Bridge generation, L2", "bridge_generation_ms"),
        ("Handoff ACT-B GPU inference, L1", "act_b_gpu_inference_ms"),
        ("Handoff ACT-B GPU inference, L2", "act_b_gpu_inference_ms"),
    ):
        level = "L1" if label.endswith("L1") else "L2"
        stats = summary["paper_eligible_completed_transitions"][level][metric]
        rows.append(
            f"{label} & {_latex_cell(stats, 'mean_sd')} & "
            f"{_latex_cell(stats, 'p95')} & {_latex_cell(stats, 'n')} \\\\"
        )
    return "\n".join(
        [
            "% Required packages: \\usepackage{booktabs}",
            "\\begin{table}[!t]",
            "\\caption{Timing recovered from matched v29 production transitions (ms).}",
            "\\label{tab:composact_historical_transition_timing}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lrrr}",
            "\\toprule",
            "Component & Mean $\\pm$ SD & P95 & N \\\\ ",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\par\\vspace{2pt}\\footnotesize Bridge generation is non-neural search/validation. ACT-B is GPU forward time. Only transitions with a matched accepted Bridge, PASS admission, and full takeover are included; these values are not summed as one inference latency.",
            "\\end{table}",
            "",
        ]
    )


def _auxiliary_table(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for label, metric in (
        ("Adaptive Bridge generation, L1", "bridge_generation_ms"),
        ("Adaptive Bridge generation, L2", "bridge_generation_ms"),
        ("Handoff ACT-B GPU inference, L1", "act_b_gpu_inference_ms"),
        ("Handoff ACT-B GPU inference, L2", "act_b_gpu_inference_ms"),
    ):
        level = "L1" if label.endswith("L1") else "L2"
        stats = summary["exact_v29_completed_transitions_all_tasks"][level][metric]
        rows.append(
            f"{label} & {_latex_cell(stats, 'mean_sd')} & "
            f"{_latex_cell(stats, 'p95')} & {_latex_cell(stats, 'n')} \\\\"
        )
    return "\n".join(
        [
            "% Required packages: \\usepackage{booktabs}",
            "\\begin{table}[!t]",
            "\\caption{Auxiliary timing from all exact-v29 production transitions (ms).}",
            "\\label{tab:composact_historical_transition_timing_aux}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lrrr}",
            "\\toprule",
            "Component & Mean $\\pm$ SD & P95 & N \\\\ ",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\par\\vspace{2pt}\\footnotesize This auxiliary table preserves the exact current v29 catalog/registry/runtime identity, but its L2 rows come from drawer-source variants outside the fixed 38-task paper scope. It must not be presented as a final-38 L2 evaluation.",
            "\\end{table}",
            "",
        ]
    )


def _report(summary: dict[str, Any]) -> str:
    eligible = summary["paper_eligible_completed_transitions"]
    lines = [
        "# v29 기존 실증 trace 계산시간 추출",
        "",
        "## 결론",
        "",
        "기존 Multi-V2 trace에는 채택된 current-state adaptive Bridge의 생성·검증 시간과 "
        "handoff에 실제 사용된 ACT-B GPU 추론시간이 직접 저장돼 있다. 이 두 값은 기존 "
        "실증 자료에서 객관적으로 재집계할 수 있다.",
        "",
        "과거 trace에는 `handoff_check`, tick별 `crossfade_update`, `queue_commit_extra`의 "
        "개별 callable start/end가 없으므로 이들을 합친 전체 `transition_logic_ms`는 "
        "복원하지 않았다. 이벤트 간 벽시계 차이로 대체하거나 0으로 채우지 않았다.",
        "",
        "## 엄격한 포함 기준",
        "",
        f"- catalog: `{summary['identity']['catalog_id']}` / `{summary['identity']['catalog_sha256']}`",
        f"- registry: `{summary['identity']['registry_path']}` / `{summary['identity']['registry_sha256']}`",
        f"- command profile: `{summary['identity']['runtime_command_profile_id']}`",
        f"- Bridge profile: `{summary['identity']['bridge_transition_profile_id']}`",
        "- `flexible_level2`, forward-only, intermediate release 금지",
        "- 외부 38-task manifest에 포함되고, adaptive Bridge 채택 후 prefix PASS와 "
        "`act_b_full_takeover`까지 generation이 연결된 전환만 논문 후보 표본으로 포함",
        "- preview orientation 추론과 실패·재시도는 원자료에는 보존하지만 최종 handoff "
        "ACT-B 한 건으로 대체하지 않음",
        "",
        "## 결과",
        "",
        "| 지표 | Level | Mean ± sample SD (ms) | Median | P95 | Max | N |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric, label in (
        ("bridge_generation_ms", "Adaptive Bridge 생성·검증"),
        ("act_b_gpu_inference_ms", "최종 handoff ACT-B GPU forward"),
        ("act_b_backend_total_ms", "최종 handoff ACT-B backend 전체"),
        ("act_b_total_preparation_ms", "최종 B chunk 요청-준비 완료"),
    ):
        for level in ("L1", "L2"):
            value = eligible[level][metric]
            if value["n"]:
                rendered = (
                    f"{value['mean']:.3f} ± {value['sample_sd']:.3f} | "
                    f"{value['median']:.3f} | {value['p95']:.3f} | "
                    f"{value['max']:.3f} | {value['n']}"
                )
            else:
                rendered = "미측정 | 미측정 | 미측정 | 미측정 | 0"
            lines.append(f"| {label} | {level} | {rendered} |")
    auxiliary = summary["exact_v29_completed_transitions_all_tasks"]
    lines.extend(
        [
            "",
            "## 정확한 v29 전체의 보조 근거",
            "",
            "아래 값은 catalog·registry·runtime identity가 현재 v29와 정확히 같지만, "
            "고정 38-task 범위 밖의 drawer-source L2 변형도 포함한다. 알고리즘 실행시간의 "
            "보조 근거로는 사용할 수 있으나 `최종 38개 L2 평가`로 표기하면 안 된다.",
            "",
            "| 지표 | Level | Mean ± sample SD (ms) | Median | P95 | Max | N |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for metric, label in (
        ("bridge_generation_ms", "Adaptive Bridge 생성·검증"),
        ("act_b_gpu_inference_ms", "최종 handoff ACT-B GPU forward"),
    ):
        for level in ("L1", "L2"):
            value = auxiliary[level][metric]
            if value["n"]:
                rendered = (
                    f"{value['mean']:.3f} ± {value['sample_sd']:.3f} | "
                    f"{value['median']:.3f} | {value['p95']:.3f} | "
                    f"{value['max']:.3f} | {value['n']}"
                )
            else:
                rendered = "미측정 | 미측정 | 미측정 | 미측정 | 0"
            lines.append(f"| {label} | {level} | {rendered} |")
    counts = summary["counts"]
    lines.extend(
        [
            "",
            "## 표본 흐름",
            "",
            f"- 발견한 v29 plan: {counts['v29_plan_n']}개",
            f"- trace가 있는 v29 run: {counts['v29_trace_n']}개",
            f"- 38-task 범위 run: {counts['paper_scope_run_n']}개",
            f"- 계획된 전환: {counts['planned_transition_n']}개",
            f"- 채택된 adaptive Bridge: {counts['accepted_bridge_n']}개",
            f"- full takeover 완료: {counts['completed_takeover_n']}개",
            f"- Bridge 논문 후보 표본: {counts['paper_bridge_sample_n']}개",
            f"- 최종 handoff ACT-B 논문 후보 표본: {counts['paper_b_sample_n']}개",
            f"- 38-task 범위와 무관하게 정확한 v29 Bridge 표본: {counts['exact_v29_all_bridge_sample_n']}개",
            f"- 38-task 범위와 무관하게 정확한 v29 ACT-B 표본: {counts['exact_v29_all_b_sample_n']}개",
            "",
            "## 해석 제한",
            "",
            "- `bridge_generation_latency_ms`는 신경망 inference가 아니라 current-state/A-chunk "
            "기반 Bridge 후보 생성·검증 CPU 시간이다.",
            "- `gpu_inference_latency_ms`만 ACT-B GPU forward 시간이다. backend 전체 및 "
            "request-to-ready는 별도 열로 유지했다.",
            "- 동일 v29 artifact SHA와 runtime profile은 trace/plan에서 확인 가능하지만, "
            "과거 실행 당시 working-tree 전체 Git SHA는 trace에 직접 저장되지 않았다.",
            "- 따라서 이 결과는 v29 production artifact/profile 일치 표본이며, 전체 "
            "전환 callable 합계는 별도 opt-in instrumentation이 필요하다.",
            "",
            "## 결과 파일",
            "",
            "- `historical_v29_run_inventory.csv`",
            "- `historical_v29_transition_samples.csv`",
            "- `historical_v29_b_inference_samples.csv`",
            "- `historical_v29_transition_summary.json`",
            "- `historical_production_timing_table.tex`",
            "- `historical_production_timing_aux_v29_table.tex`",
            "",
        ]
    )
    return "\n".join(lines)


def extract(web_runs: Path, task_manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    task_manifest = read_json(task_manifest_path)
    task_by_path = {
        tuple(task["operator_path"]): task for task in task_manifest["tasks"]
    }
    expected_catalog = task_manifest["inputs"]["catalog"]
    expected_registry = task_manifest["inputs"]["registry"]
    expected_profile = task_manifest["registry"]["runtime_command_profile_id"]

    run_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    b_rows: list[dict[str, Any]] = []

    for plan_path in sorted(web_runs.glob("*/multi_stage_plan.json")):
        try:
            plan = read_json(plan_path)
        except (OSError, ValueError, TypeError):
            continue
        provenance = plan.get("planner_provenance") or {}
        if provenance.get("catalog_id") != EXPECTED_CATALOG_ID:
            continue
        if str(provenance.get("edge_registry", "")) != expected_registry["path"]:
            continue

        run_id = plan_path.parent.name
        run_date = run_id[:8]
        trace_path = plan_path.parent / "runtime_output" / "task_c_multi_v2_trace.jsonl"
        records, trace_errors = _load_trace(trace_path)
        by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for value in records:
            if value.get("event"):
                by_event[str(value["event"])].append(value)

        operator_path = tuple(provenance.get("operators") or [])
        task = task_by_path.get(operator_path)
        in_scope = task is not None
        level = task.get("level") if task else (
            "L1" if len(plan.get("transitions") or []) == 1 else "L2"
        )

        strategy = next(iter(by_event.get("strategy_ready_external_gate_required", [])), {})
        bridge_profile = strategy.get("bridge_transition_profile_id")
        if bridge_profile is None:
            bridge_profile = EXPECTED_BRIDGE_PROFILE if records else None
        request = provenance.get("web_request") or {}
        identity_reasons: list[str] = list(trace_errors)
        checks = (
            (provenance.get("catalog_path") == expected_catalog["path"], "catalog_path_mismatch"),
            (provenance.get("catalog_sha256") == expected_catalog["sha256"], "catalog_sha256_mismatch"),
            (provenance.get("edge_registry_sha256") == expected_registry["sha256"], "registry_sha256_mismatch"),
            (plan.get("runtime_command_profile_id") == expected_profile, "runtime_profile_mismatch"),
            (provenance.get("bridge_admission_mode") == EXPECTED_BRIDGE_MODE, "bridge_mode_mismatch"),
            (request.get("forward_only") is True, "forward_only_not_true"),
            (request.get("allow_intermediate_release") is False, "intermediate_release_not_false"),
            (bridge_profile == EXPECTED_BRIDGE_PROFILE, "bridge_profile_mismatch"),
        )
        identity_reasons.extend(reason for passed, reason in checks if not passed)
        if not in_scope:
            identity_reasons.append("outside_fixed_38_task_scope")
        source_identity_match = not [
            value for value in identity_reasons
            if value != "outside_fixed_38_task_scope"
        ]

        trace_transition_map: dict[str, str] = {}
        ready_records = by_event.get("multi_stage_v2_ready", [])
        if ready_records:
            for edge in ready_records[-1].get("transitions", []):
                if edge.get("transition_id") and edge.get("handoff_id"):
                    trace_transition_map[str(edge["transition_id"])] = str(edge["handoff_id"])

        plan_transitions = plan.get("transitions") or []
        for index, edge in enumerate(plan_transitions):
            transition_id = str(edge.get("transition_id") or f"transition_{index:02d}")
            handoff_id = trace_transition_map.get(transition_id) or _manifest_handoff_id(edge)
            relevant = lambda name: [
                value for value in by_event.get(name, [])
                if handoff_id is None or value.get("handoff_id") == handoff_id
            ]
            bridge_ready_values = relevant("multi_requested_bridge_ready")
            bridge_ready = bridge_ready_values[0] if len(bridge_ready_values) == 1 else (
                bridge_ready_values[-1] if bridge_ready_values else None
            )
            bridge_time = _event_time(bridge_ready) if bridge_ready else math.inf
            bridge_record = (bridge_ready or {}).get("bridge") or {}
            generation_latency = _numeric(bridge_record.get("generation_latency_ms"))

            worker_candidates = [
                value for value in relevant("flexible_bridge_worker_result")
                if value.get("request_kind") == "adaptive_rebase"
                and value.get("status") == "ready"
                and _event_time(value) <= bridge_time
            ]
            worker = None
            if worker_candidates and generation_latency is not None:
                worker = min(
                    worker_candidates,
                    key=lambda value: abs(
                        float(((value.get("search") or {}).get("search_latency_ms") or math.inf))
                        - generation_latency
                    ),
                )
            elif worker_candidates:
                worker = max(worker_candidates, key=_event_time)
            worker_search = _numeric(((worker or {}).get("search") or {}).get("search_latency_ms"))
            latency_delta = (
                None if generation_latency is None or worker_search is None
                else abs(generation_latency - worker_search)
            )

            transition_started = _first_after(relevant("multi_transition_started"), bridge_time)
            bridge_started = _first_after(relevant("act_a_to_precomputed_bridge_v2"), bridge_time)
            takeovers = _first_after(relevant("act_b_full_takeover"), bridge_time)
            takeover_generation = None if takeovers is None else takeovers.get("generation")
            takeover_time = math.inf if takeovers is None else _event_time(takeovers)
            prefixes = [
                value for value in relevant("act_b_prefix_admission")
                if _event_time(value) >= bridge_time
                and _event_time(value) <= takeover_time
                and (
                    takeover_generation is None
                    or value.get("generation") == takeover_generation
                )
            ]
            prefix_pass = any(value.get("compatibility") == "PASS" for value in prefixes)
            soft_values = [
                value for value in relevant("soft_handoff_started")
                if _event_time(value) >= bridge_time
                and _event_time(value) <= takeover_time
                and (
                    takeover_generation is None
                    or value.get("generation") == takeover_generation
                )
            ]
            endpoint_values = [
                value for name in (
                    "endpoint_v1_fallback_requested",
                    "multi_endpoint_fallback_started",
                    "multi_endpoint_act_b_full_takeover",
                )
                for value in relevant(name)
                if _event_time(value) >= bridge_time and _event_time(value) <= takeover_time
            ]

            b_results = [
                value for value in relevant("act_b_shadow_result")
                if _event_time(value) >= bridge_time
                and _event_time(value) <= takeover_time
            ]
            handoff_results = [
                value for value in b_results
                if value.get("request_purpose") == "handoff_admission"
            ]
            selected_b = next(
                (
                    value for value in reversed(handoff_results)
                    if takeover_generation is not None
                    and value.get("generation") == takeover_generation
                ),
                None,
            )
            previews = [
                value for value in b_results
                if value.get("request_purpose") == "preview_orientation"
            ]

            transition_reasons: list[str] = []
            if not source_identity_match:
                transition_reasons.append("source_identity_mismatch")
            if not in_scope:
                transition_reasons.append("outside_fixed_38_task_scope")
            if handoff_id is None:
                transition_reasons.append("handoff_id_unresolved")
            if bridge_ready is None:
                transition_reasons.append("accepted_bridge_event_missing")
            if len(bridge_ready_values) > 1:
                transition_reasons.append("multiple_accepted_bridge_events")
            if generation_latency is None:
                transition_reasons.append("bridge_generation_latency_missing")
            if worker_search is None:
                transition_reasons.append("adaptive_worker_timing_match_missing")
            elif latency_delta is not None and latency_delta > 1e-6:
                transition_reasons.append("bridge_internal_latency_mismatch")
            if transition_started is None:
                transition_reasons.append("transition_started_missing")
            if bridge_started is None:
                transition_reasons.append("bridge_execution_started_missing")
            if not prefix_pass:
                transition_reasons.append("prefix_pass_missing")
            if not soft_values:
                transition_reasons.append("soft_handoff_start_missing")
            if takeovers is None:
                transition_reasons.append("full_takeover_missing")
            if endpoint_values:
                transition_reasons.append("endpoint_fallback_used")
            if selected_b is None:
                transition_reasons.append("takeover_b_result_missing")

            bridge_valid = not any(
                reason in transition_reasons
                for reason in (
                    "source_identity_mismatch", "handoff_id_unresolved",
                    "accepted_bridge_event_missing", "multiple_accepted_bridge_events",
                    "bridge_generation_latency_missing",
                    "adaptive_worker_timing_match_missing",
                    "bridge_internal_latency_mismatch", "transition_started_missing",
                    "bridge_execution_started_missing", "prefix_pass_missing",
                    "soft_handoff_start_missing", "full_takeover_missing",
                    "endpoint_fallback_used",
                )
            )
            b_valid = bridge_valid and selected_b is not None and _numeric(
                ((selected_b.get("backend_stage_timing") or {}).get("gpu_inference_latency_ms"))
            ) is not None
            paper_bridge = in_scope and bridge_valid
            paper_b = in_scope and b_valid

            transition_row = {
                "schema_version": SCHEMA,
                "run_id": run_id,
                "run_date": run_date,
                "task_id": None if task is None else task["task_id"],
                "audit_id": None if task is None else task["audit_id"],
                "level": level,
                "in_paper_38_scope": in_scope,
                "composition_id": plan.get("composition_id"),
                "operator_path": list(operator_path),
                "transition_index": index,
                "transition_id": transition_id,
                "handoff_id": handoff_id,
                "source_operator": edge.get("source_operator"),
                "successor_operator": edge.get("successor_operator"),
                "source_stage": edge.get("source_stage"),
                "successor_stage": edge.get("successor_stage"),
                "bridge_ready_timestamp_s": None if bridge_ready is None else bridge_ready.get("timestamp_s"),
                "bridge_generation_latency_ms": generation_latency,
                "bridge_worker_search_latency_ms": worker_search,
                "bridge_request_to_poll_latency_ms": _numeric((worker or {}).get("request_to_poll_latency_ms")),
                "bridge_internal_latency_abs_delta_ms": latency_delta,
                "bridge_candidates_evaluated": ((worker or {}).get("search") or {}).get("candidates_evaluated"),
                "bridge_candidates_hard_passed": ((worker or {}).get("search") or {}).get("candidates_hard_passed"),
                "bridge_generator_type": bridge_record.get("candidate_generator_type"),
                "bridge_transition_started": transition_started is not None,
                "bridge_execution_started": bridge_started is not None,
                "prefix_admission_pass": prefix_pass,
                "soft_handoff_started": bool(soft_values),
                "takeover_completed": takeovers is not None,
                "takeover_generation": takeover_generation,
                "takeover_timestamp_s": None if takeovers is None else takeovers.get("timestamp_s"),
                "endpoint_fallback_used": bool(endpoint_values),
                "handoff_b_result_found": selected_b is not None,
                "b_gpu_inference_latency_ms": None if selected_b is None else _numeric((selected_b.get("backend_stage_timing") or {}).get("gpu_inference_latency_ms")),
                "b_backend_total_latency_ms": None if selected_b is None else _numeric(selected_b.get("backend_total_latency_ms")),
                "b_total_preparation_latency_ms": None if selected_b is None else _numeric(selected_b.get("total_preparation_latency_ms")),
                "b_gpu_wait_latency_ms": None if selected_b is None else _numeric(selected_b.get("gpu_wait_latency_ms")),
                "b_snapshot_latency_ms": None if selected_b is None else _numeric(selected_b.get("snapshot_latency_ms")),
                "preview_b_result_n": len(previews),
                "preview_gpu_inference_sum_ms": sum(
                    _numeric((value.get("backend_stage_timing") or {}).get("gpu_inference_latency_ms")) or 0.0
                    for value in previews
                ),
                "handoff_b_result_n": len(handoff_results),
                "additional_handoff_attempt_n": max(0, len(handoff_results) - (1 if selected_b else 0)),
                "bridge_measurement_valid": bridge_valid,
                "b_measurement_valid": b_valid,
                "paper_bridge_included": paper_bridge,
                "paper_b_included": paper_b,
                "exclusion_reasons": transition_reasons,
                "plan_path": str(plan_path),
                "trace_path": str(trace_path),
            }
            transition_rows.append(transition_row)

            for value in b_results:
                generation = value.get("generation")
                related_prefix = any(
                    candidate.get("generation") == generation
                    and candidate.get("compatibility") == "PASS"
                    for candidate in prefixes
                )
                timing = value.get("backend_stage_timing") or {}
                b_rows.append(
                    {
                        "schema_version": "a0509.composact.historical_v29_b_inference.v1",
                        "run_id": run_id,
                        "run_date": run_date,
                        "task_id": None if task is None else task["task_id"],
                        "audit_id": None if task is None else task["audit_id"],
                        "level": level,
                        "in_paper_38_scope": in_scope,
                        "composition_id": plan.get("composition_id"),
                        "transition_id": transition_id,
                        "handoff_id": handoff_id,
                        "event_timestamp_s": value.get("timestamp_s"),
                        "request_purpose": value.get("request_purpose"),
                        "generation": generation,
                        "status": value.get("status"),
                        "stale": value.get("stale"),
                        "failure_reason": value.get("failure_reason"),
                        "selected_for_takeover": selected_b is value,
                        "prefix_admission_pass": related_prefix,
                        "takeover_completed": takeovers is not None,
                        "gpu_inference_latency_ms": _numeric(timing.get("gpu_inference_latency_ms")),
                        "backend_total_latency_ms": _numeric(value.get("backend_total_latency_ms")),
                        "total_preparation_latency_ms": _numeric(value.get("total_preparation_latency_ms")),
                        "gpu_wait_latency_ms": _numeric(value.get("gpu_wait_latency_ms")),
                        "snapshot_latency_ms": _numeric(value.get("snapshot_latency_ms")),
                        "request_timestamp_s": value.get("request_timestamp_s"),
                        "completion_timestamp_s": value.get("completion_timestamp_s"),
                        "trace_path": str(trace_path),
                    }
                )

        run_rows.append(
            {
                "schema_version": "a0509.composact.historical_v29_run.v1",
                "run_id": run_id,
                "run_date": run_date,
                "task_id": None if task is None else task["task_id"],
                "audit_id": None if task is None else task["audit_id"],
                "level": level,
                "in_paper_38_scope": in_scope,
                "composition_id": plan.get("composition_id"),
                "operator_path": list(operator_path),
                "plan_path": str(plan_path),
                "plan_sha256": sha256_file(plan_path),
                "trace_path": str(trace_path),
                "trace_sha256": sha256_file(trace_path) if trace_path.is_file() else None,
                "catalog_id": provenance.get("catalog_id"),
                "catalog_path": provenance.get("catalog_path"),
                "catalog_sha256": provenance.get("catalog_sha256"),
                "registry_path": provenance.get("edge_registry"),
                "registry_sha256": provenance.get("edge_registry_sha256"),
                "runtime_command_profile_id": plan.get("runtime_command_profile_id"),
                "bridge_transition_profile_id": bridge_profile,
                "bridge_admission_mode": provenance.get("bridge_admission_mode"),
                "forward_only": request.get("forward_only"),
                "allow_intermediate_release": request.get("allow_intermediate_release"),
                "planned_transition_n": len(plan_transitions),
                "accepted_bridge_n": len(by_event.get("multi_requested_bridge_ready", [])),
                "completed_takeover_n": len(by_event.get("act_b_full_takeover", [])),
                "handoff_b_result_n": sum(
                    value.get("request_purpose") == "handoff_admission"
                    for value in by_event.get("act_b_shadow_result", [])
                ),
                "endpoint_fallback_n": len(by_event.get("multi_endpoint_fallback_started", [])),
                "source_identity_match": source_identity_match,
                "trace_available": trace_path.is_file(),
                "run_exclusion_reasons": identity_reasons,
            }
        )

    included_bridge = [row for row in transition_rows if row["paper_bridge_included"]]
    included_b = [row for row in transition_rows if row["paper_b_included"]]
    all_exact_bridge = [
        row for row in transition_rows if row["bridge_measurement_valid"]
    ]
    all_exact_b = [row for row in transition_rows if row["b_measurement_valid"]]

    def level_metrics(
        bridge_rows: list[dict[str, Any]], b_result_rows: list[dict[str, Any]]
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for level in ("L1", "L2"):
            bridge_values = [row for row in bridge_rows if row["level"] == level]
            b_values = [row for row in b_result_rows if row["level"] == level]
            result[level] = {
                "bridge_generation_ms": _stats(row["bridge_generation_latency_ms"] for row in bridge_values),
                "bridge_request_to_poll_ms": _stats(row["bridge_request_to_poll_latency_ms"] for row in bridge_values),
                "act_b_gpu_inference_ms": _stats(row["b_gpu_inference_latency_ms"] for row in b_values),
                "act_b_backend_total_ms": _stats(row["b_backend_total_latency_ms"] for row in b_values),
                "act_b_total_preparation_ms": _stats(row["b_total_preparation_latency_ms"] for row in b_values),
                "act_b_gpu_wait_ms": _stats(row["b_gpu_wait_latency_ms"] for row in b_values),
                "preview_forward_count_per_transition": _stats(row["preview_b_result_n"] for row in bridge_values),
                "preview_gpu_inference_sum_ms_per_transition": _stats(row["preview_gpu_inference_sum_ms"] for row in bridge_values),
                "unique_run_n": len({row["run_id"] for row in bridge_values}),
                "unique_task_n": len({row["task_id"] for row in bridge_values}),
            }
        return result

    level_summary = level_metrics(included_bridge, included_b)
    exact_v29_all_summary = level_metrics(all_exact_bridge, all_exact_b)

    exclusion_counts = Counter(
        reason for row in transition_rows for reason in row["exclusion_reasons"]
    )
    summary = {
        "schema_version": "a0509.composact.historical_v29_summary.v1",
        "metric_contract": {
            "bridge_generation_ms": "production monotonic timer inside adaptive Bridge candidate generation and validation; non-neural",
            "act_b_gpu_inference_ms": "production backend_stage_timing.gpu_inference_latency_ms for the generation committed at act_b_full_takeover",
            "transition_logic_ms": None,
            "transition_logic_unavailable_reason": "historical traces do not have callable-level start/end spans for handoff_check, crossfade_update, connector_compute, and queue_commit_extra",
            "do_not_sum_as_single_inference_latency": True,
        },
        "identity": {
            "catalog_id": EXPECTED_CATALOG_ID,
            "catalog_path": expected_catalog["path"],
            "catalog_sha256": expected_catalog["sha256"],
            "registry_path": expected_registry["path"],
            "registry_sha256": expected_registry["sha256"],
            "runtime_command_profile_id": expected_profile,
            "bridge_transition_profile_id": EXPECTED_BRIDGE_PROFILE,
            "bridge_admission_mode": EXPECTED_BRIDGE_MODE,
            "forward_only": True,
            "allow_intermediate_release": False,
            "current_catalog_sha256": sha256_file(expected_catalog["path"]),
            "current_registry_sha256": sha256_file(expected_registry["path"]),
        },
        "counts": {
            "v29_plan_n": len(run_rows),
            "v29_trace_n": sum(row["trace_available"] for row in run_rows),
            "paper_scope_run_n": sum(row["in_paper_38_scope"] for row in run_rows),
            "planned_transition_n": len(transition_rows),
            "accepted_bridge_n": sum(row["bridge_ready_timestamp_s"] is not None for row in transition_rows),
            "completed_takeover_n": sum(row["takeover_completed"] for row in transition_rows),
            "paper_bridge_sample_n": len(included_bridge),
            "paper_b_sample_n": len(included_b),
            "exact_v29_all_bridge_sample_n": len(all_exact_bridge),
            "exact_v29_all_b_sample_n": len(all_exact_b),
            "b_event_n": len(b_rows),
            "excluded_transition_reason_counts": dict(sorted(exclusion_counts.items())),
        },
        "paper_eligible_completed_transitions": level_summary,
        "exact_v29_completed_transitions_all_tasks": exact_v29_all_summary,
        "per_task": {},
    }
    for task_id in sorted({row["task_id"] for row in transition_rows if row["task_id"]}):
        rows = [row for row in transition_rows if row["task_id"] == task_id]
        good_bridge = [row for row in rows if row["paper_bridge_included"]]
        good_b = [row for row in rows if row["paper_b_included"]]
        summary["per_task"][task_id] = {
            "level": rows[0]["level"],
            "run_n": len({row["run_id"] for row in rows}),
            "planned_transition_n": len(rows),
            "completed_transition_n": sum(row["takeover_completed"] for row in rows),
            "bridge_generation_ms": _stats(row["bridge_generation_latency_ms"] for row in good_bridge),
            "act_b_gpu_inference_ms": _stats(row["b_gpu_inference_latency_ms"] for row in good_b),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "historical_v29_run_inventory.csv", run_rows, RUN_FIELDS)
    write_csv(output_dir / "historical_v29_transition_samples.csv", transition_rows, TRANSITION_FIELDS)
    write_csv(output_dir / "historical_v29_b_inference_samples.csv", b_rows, B_FIELDS)
    write_json(output_dir / "historical_v29_transition_summary.json", summary)
    (output_dir / "historical_v29_transition_report_ko.md").write_text(
        _report(summary), encoding="utf-8"
    )
    (output_dir / "historical_production_timing_table.tex").write_text(
        _table(summary), encoding="utf-8"
    )
    (output_dir / "historical_production_timing_aux_v29_table.tex").write_text(
        _auxiliary_table(summary), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--web-runs", type=Path, default=Path("external/a0509_web_runs"))
    parser.add_argument(
        "--task-manifest", type=Path,
        default=Path("experiments/task_manifest_38.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("experiments/results/computational_cost_20260915"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = extract(args.web_runs, args.task_manifest, args.output_dir)
    print(canonical_json(summary["counts"]))
    for level in ("L1", "L2"):
        values = summary["paper_eligible_completed_transitions"][level]
        print(
            level,
            "bridge", canonical_json(values["bridge_generation_ms"]),
            "act_b_gpu", canonical_json(values["act_b_gpu_inference_ms"]),
        )


if __name__ == "__main__":
    main()
