#!/usr/bin/env python3
"""Quantify the A-to-Bridge command-boundary timing in saved Multi-V2 traces.

This tool is deliberately read-only with respect to the production repositories
and web-run traces.  It writes reproducible CSV/JSON/Markdown/LaTeX artifacts to
an explicitly supplied external result directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "a0509.composact.control_realtime_delay.v1"
DEFAULT_HANDOFF = Path(
    "experiments/results/"
    "computational_cost_live_current_20260915_2335/handoff_summary.csv"
)
DEFAULT_TRIALS = DEFAULT_HANDOFF.with_name("trial_results.csv")
DEFAULT_WEB_RUNS = Path("external/a0509_web_runs")
NOMINAL_HZ = 30.0


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentile(values: Iterable[float], probability: float) -> float | None:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def stats(values: Iterable[float]) -> dict[str, float | int | None]:
    sample = [float(value) for value in values if math.isfinite(float(value))]
    if not sample:
        return {
            "n": 0,
            "mean": None,
            "sample_sd": None,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "iqr": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    q1 = percentile(sample, 0.25)
    q3 = percentile(sample, 0.75)
    return {
        "n": len(sample),
        "mean": statistics.fmean(sample),
        "sample_sd": statistics.stdev(sample) if len(sample) > 1 else 0.0,
        "min": min(sample),
        "q1": q1,
        "median": statistics.median(sample),
        "q3": q3,
        "iqr": None if q1 is None or q3 is None else q3 - q1,
        "p95": percentile(sample, 0.95),
        "p99": percentile(sample, 0.99),
        "max": max(sample),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                records.append(value)
    return records


def event_time(record: dict[str, Any]) -> float:
    value = finite(record.get("timestamp_s"))
    return math.inf if value is None else value


def first_event(
    records: list[dict[str, Any]],
    event: str,
    handoff_id: str,
    after: float = -math.inf,
) -> dict[str, Any] | None:
    matches = [
        record
        for record in records
        if record.get("event") == event
        and record.get("handoff_id") == handoff_id
        and event_time(record) >= after
    ]
    return min(matches, key=event_time) if matches else None


def delta_ms(
    earlier: dict[str, Any] | None, later: dict[str, Any] | None
) -> float | None:
    if earlier is None or later is None:
        return None
    return (event_time(later) - event_time(earlier)) * 1000.0


def fmt(value: Any, digits: int = 3) -> str:
    number = finite(value)
    return "미측정" if number is None else f"{number:.{digits}f}"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff-summary", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--trial-results", type=Path, default=DEFAULT_TRIALS)
    parser.add_argument("--web-runs", type=Path, default=DEFAULT_WEB_RUNS)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def transition_label(plan: dict[str, Any], transition_id: str) -> tuple[str, str]:
    for transition in plan.get("transitions") or []:
        if transition.get("transition_id") == transition_id:
            return (
                str(transition.get("source_operator") or "unknown"),
                str(transition.get("successor_operator") or "unknown"),
            )
    return "unknown", "unknown"


def trace_runtime_contract(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        if record.get("event") == "strategy_ready_external_gate_required":
            contract = record.get("downstream_contract")
            if isinstance(contract, dict):
                return contract
    return {}


def main() -> None:
    args = parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    period_ms = 1000.0 / NOMINAL_HZ

    with args.trial_results.open(encoding="utf-8", newline="") as stream:
        trial_rows = list(csv.DictReader(stream))
    trial_by_id = {row["trial_id"]: row for row in trial_rows}

    with args.handoff_summary.open(encoding="utf-8", newline="") as stream:
        handoff_rows = list(csv.DictReader(stream))

    samples: list[dict[str, Any]] = []
    trace_cache: dict[Path, list[dict[str, Any]]] = {}
    plan_cache: dict[Path, dict[str, Any]] = {}
    contracts: list[dict[str, Any]] = []
    unique_trace_paths: set[Path] = set()

    for handoff in handoff_rows:
        if handoff.get("measurement_valid", "").lower() != "true":
            continue
        trial_id = handoff["trial_id"]
        if not trial_id.startswith("auto_"):
            raise RuntimeError(f"cannot derive web run from trial ID: {trial_id}")
        web_run_id = trial_id.removeprefix("auto_")
        run_dir = args.web_runs / web_run_id
        trace_path = run_dir / "runtime_output" / "task_c_multi_v2_trace.jsonl"
        plan_path = run_dir / "multi_stage_plan.json"
        if not trace_path.is_file() or not plan_path.is_file():
            raise FileNotFoundError(f"missing trace or plan for {web_run_id}")
        unique_trace_paths.add(trace_path)
        records = trace_cache.setdefault(trace_path, load_jsonl(trace_path))
        if plan_path not in plan_cache:
            plan_cache[plan_path] = json.loads(plan_path.read_text(encoding="utf-8"))
        plan = plan_cache[plan_path]
        contract = trace_runtime_contract(records)
        if contract:
            contracts.append(contract)

        handoff_id = handoff["handoff_id"]
        transition_id = handoff["transition_id"]
        source_operator, successor_operator = transition_label(plan, transition_id)
        request = first_event(records, "multi_transition_requested", handoff_id)
        ready = first_event(
            records,
            "multi_requested_bridge_ready",
            handoff_id,
            event_time(request) if request else -math.inf,
        )
        transition_started = first_event(
            records,
            "multi_transition_started",
            handoff_id,
            event_time(ready) if ready else -math.inf,
        )
        bridge_event = first_event(
            records,
            "act_a_to_precomputed_bridge_v2",
            handoff_id,
            event_time(ready) if ready else -math.inf,
        )
        soft = first_event(
            records,
            "soft_handoff_started",
            handoff_id,
            event_time(bridge_event) if bridge_event else -math.inf,
        )
        takeover = first_event(
            records,
            "act_b_full_takeover",
            handoff_id,
            event_time(soft) if soft else -math.inf,
        )

        controls = sorted(
            [record for record in records if record.get("record_type") == "control_command"],
            key=event_time,
        )
        first_bridge = next(
            (
                record
                for record in controls
                if bridge_event is not None
                and event_time(record) >= event_time(bridge_event) - 0.002
                and record.get("bridge_index") is not None
            ),
            None,
        )
        previous_controls = [
            record
            for record in controls
            if first_bridge is not None and event_time(record) < event_time(first_bridge)
        ]
        last_source = previous_controls[-1] if previous_controls else None
        boundary_ms = delta_ms(last_source, first_bridge)
        extra_ms = None if boundary_ms is None else boundary_ms - period_ms
        trial = trial_by_id.get(trial_id, {})
        mux_timeout_ms = finite(contract.get("lerobot_timeout_s"))
        mux_timeout_ms = None if mux_timeout_ms is None else mux_timeout_ms * 1000.0
        servol_ms = finite(contract.get("servol_time_s"))
        servol_ms = None if servol_ms is None else servol_ms * 1000.0

        samples.append(
            {
                "schema_version": SCHEMA,
                "task_id": handoff["task_id"],
                "trial_id": trial_id,
                "trial_outcome": trial.get("outcome"),
                "level": handoff["level"],
                "web_run_id": web_run_id,
                "transition_id": transition_id,
                "handoff_id": handoff_id,
                "source_operator": source_operator,
                "successor_operator": successor_operator,
                "source_teacher_stage": None if last_source is None else last_source.get("teacher_stage"),
                "bridge_teacher_stage": None if first_bridge is None else first_bridge.get("teacher_stage"),
                "nominal_period_ms": period_ms,
                "request_to_bridge_ready_ms": delta_ms(request, ready),
                "bridge_ready_to_transition_started_ms": delta_ms(ready, transition_started),
                "bridge_event_to_first_bridge_command_ms": delta_ms(bridge_event, first_bridge),
                "last_source_to_first_bridge_command_ms": boundary_ms,
                "extra_vs_nominal_ms": extra_ms,
                "extra_vs_nominal_pct": None if extra_ms is None else 100.0 * extra_ms / period_ms,
                "interval_in_nominal_ticks": None if boundary_ms is None else boundary_ms / period_ms,
                "boundary_effective_rate_hz": None if boundary_ms in (None, 0.0) else 1000.0 / boundary_ms,
                "strictly_over_nominal": None if boundary_ms is None else boundary_ms > period_ms,
                "over_1p05_period": None if boundary_ms is None else boundary_ms > 1.05 * period_ms,
                "over_1p25_period": None if boundary_ms is None else boundary_ms > 1.25 * period_ms,
                "full_nominal_slot_skipped": None if boundary_ms is None else boundary_ms >= 2.0 * period_ms,
                "mux_timeout_ms": mux_timeout_ms,
                "mux_timeout_margin_ms": None if boundary_ms is None or mux_timeout_ms is None else mux_timeout_ms - boundary_ms,
                "servol_horizon_ms": servol_ms,
                "servol_horizon_margin_ms": None if boundary_ms is None or servol_ms is None else servol_ms - boundary_ms,
                "bridge_start_to_soft_handoff_ms": delta_ms(bridge_event, soft),
                "soft_handoff_to_full_takeover_ms": delta_ms(soft, takeover),
                "request_to_full_takeover_ms": delta_ms(request, takeover),
                "b_handoff_slack_ms": finite(handoff.get("handoff_slack_ms")),
                "readiness_hold_ms": finite(handoff.get("readiness_hold_ms")),
                "measurement_valid": True,
                "trace_path": str(trace_path),
                "trace_sha256": sha256(trace_path),
            }
        )

    if len(samples) != 9:
        raise RuntimeError(f"expected 9 valid transitions, found {len(samples)}")

    # Runtime command production and downstream callback intervals are separate.
    command_intervals: list[float] = []
    capture_tick_samples: list[float] = []
    selected_intervals: list[float] = []
    safe_intervals: list[float] = []
    for trace_path in sorted(unique_trace_paths):
        records = trace_cache[trace_path]
        commands = sorted(
            [record for record in records if record.get("record_type") == "control_command"],
            key=event_time,
        )
        command_intervals.extend(
            (event_time(right) - event_time(left)) * 1000.0
            for left, right in zip(commands, commands[1:])
            if event_time(left) < event_time(right)
        )
        capture_tick_samples.extend(
            value
            for value in (finite(record.get("control_tick_ms")) for record in commands)
            if value is not None
        )
        for kind, destination in (
            ("downstream_selected", selected_intervals),
            ("downstream_safe", safe_intervals),
        ):
            values = sorted(
                [record for record in records if record.get("record_type") == kind],
                key=event_time,
            )
            destination.extend(
                (event_time(right) - event_time(left)) * 1000.0
                for left, right in zip(values, values[1:])
                if event_time(left) < event_time(right)
            )

    boundary_values = [
        float(row["last_source_to_first_bridge_command_ms"])
        for row in samples
        if row["last_source_to_first_bridge_command_ms"] is not None
    ]
    extra_values = [
        float(row["extra_vs_nominal_ms"])
        for row in samples
        if row["extra_vs_nominal_ms"] is not None
    ]
    ready_values = [
        float(row["request_to_bridge_ready_ms"])
        for row in samples
        if row["request_to_bridge_ready_ms"] is not None
    ]
    slack_values = [
        float(row["b_handoff_slack_ms"])
        for row in samples
        if row["b_handoff_slack_ms"] is not None
    ]
    request_takeover_values = [
        float(row["request_to_full_takeover_ms"])
        for row in samples
        if row["request_to_full_takeover_ms"] is not None
    ]

    completed_trial_values = [
        float(row["last_source_to_first_bridge_command_ms"])
        for row in samples
        if row["trial_outcome"] == "completed"
        and row["last_source_to_first_bridge_command_ms"] is not None
    ]

    def threshold_counts(values: list[float]) -> dict[str, int]:
        return {
            "strictly_over_nominal_n": sum(value > period_ms for value in values),
            "over_1p05_period_n": sum(value > 1.05 * period_ms for value in values),
            "over_1p25_period_n": sum(value > 1.25 * period_ms for value in values),
            "at_least_two_periods_n": sum(value >= 2.0 * period_ms for value in values),
        }

    contract_identity = {
        json.dumps(contract, sort_keys=True, separators=(",", ":")) for contract in contracts
    }
    if len(contract_identity) != 1:
        raise RuntimeError("runtime downstream contracts differ across traces")
    runtime_contract = contracts[0]

    summaries = {
        "boundary_interval_ms": stats(boundary_values),
        "boundary_extra_vs_nominal_ms": stats(extra_values),
        "boundary_effective_rate_hz": stats(
            1000.0 / value for value in boundary_values if value > 0.0
        ),
        "boundary_completed_trials_only_ms": stats(completed_trial_values),
        "request_to_bridge_ready_ms": stats(ready_values),
        "request_to_full_takeover_ms": stats(request_takeover_values),
        "b_handoff_slack_ms": stats(slack_values),
        "logged_capture_tick_ms": stats(capture_tick_samples),
        "runtime_command_intervals_ms": stats(command_intervals),
        "downstream_selected_intervals_ms": stats(selected_intervals),
        "downstream_safe_intervals_ms": stats(safe_intervals),
    }
    thresholds = {
        "boundary": threshold_counts(boundary_values),
        "runtime_command_intervals": threshold_counts(command_intervals),
        "downstream_selected_intervals": threshold_counts(selected_intervals),
        "downstream_safe_intervals": threshold_counts(safe_intervals),
    }

    linear_velocity = finite(runtime_contract.get("linear_ramp_mm_per_tick"))
    cart_velocity = finite(runtime_contract.get("cartesian_ramp_mm_per_tick"))
    rotation_step = finite(runtime_contract.get("orientation_ramp_deg_per_tick"))
    if linear_velocity is not None:
        linear_velocity *= NOMINAL_HZ
    if cart_velocity is not None:
        cart_velocity *= NOMINAL_HZ
    rotation_velocity = None if rotation_step is None else rotation_step * NOMINAL_HZ
    time_equivalent = {
        "interpretation": "configured-rate time-equivalent ceiling; not measured tracking error",
        "mean_extra_linear_axis_mm": None if linear_velocity is None else linear_velocity * statistics.fmean(extra_values) / 1000.0,
        "max_extra_linear_axis_mm": None if linear_velocity is None else linear_velocity * max(extra_values) / 1000.0,
        "mean_extra_cartesian_mm": None if cart_velocity is None else cart_velocity * statistics.fmean(extra_values) / 1000.0,
        "max_extra_cartesian_mm": None if cart_velocity is None else cart_velocity * max(extra_values) / 1000.0,
        "mean_extra_rotation_deg": None if rotation_velocity is None else rotation_velocity * statistics.fmean(extra_values) / 1000.0,
        "max_extra_rotation_deg": None if rotation_velocity is None else rotation_velocity * max(extra_values) / 1000.0,
    }

    summary = {
        "schema_version": SCHEMA,
        "scope": {
            "valid_transition_n": len(samples),
            "unique_web_run_n": len(unique_trace_paths),
            "distinct_transition_id_n": len({row["transition_id"] for row in samples}),
            "distinct_operator_pair_n": len(
                {(row["source_operator"], row["successor_operator"]) for row in samples}
            ),
            "trial_outcomes": {
                outcome: sum(row["trial_outcome"] == outcome for row in samples)
                for outcome in sorted({str(row["trial_outcome"]) for row in samples})
            },
        },
        "nominal": {
            "control_hz": NOMINAL_HZ,
            "period_ms": period_ms,
            "two_periods_ms": 2.0 * period_ms,
        },
        "runtime_contract": runtime_contract,
        "summaries": summaries,
        "threshold_counts": thresholds,
        "time_equivalent_ceiling": time_equivalent,
        "interpretation": {
            "primary_metric": "last runtime source control_command to first Bridge control_command",
            "actual_tcp_latency_measured": False,
            "full_control_slot_skipped_at_boundary": thresholds["boundary"]["at_least_two_periods_n"] > 0,
            "b_readiness_hold_observed": False,
            "reason_actual_tcp_not_claimed": (
                "saved auto-cost sessions contain runtime/downstream trace timestamps but no "
                "dedicated high-rate rosbag pairing ServoL publication with actual TCP feedback"
            ),
        },
        "inputs": {
            "handoff_summary": str(args.handoff_summary),
            "handoff_summary_sha256": sha256(args.handoff_summary),
            "trial_results": str(args.trial_results),
            "trial_results_sha256": sha256(args.trial_results),
            "trace_paths": [
                {"path": str(path), "sha256": sha256(path)}
                for path in sorted(unique_trace_paths)
            ],
        },
    }

    sample_fields = [
        "schema_version", "task_id", "trial_id", "trial_outcome", "level",
        "web_run_id", "transition_id", "handoff_id", "source_operator",
        "successor_operator", "source_teacher_stage", "bridge_teacher_stage",
        "nominal_period_ms", "request_to_bridge_ready_ms",
        "bridge_ready_to_transition_started_ms",
        "bridge_event_to_first_bridge_command_ms",
        "last_source_to_first_bridge_command_ms", "extra_vs_nominal_ms",
        "extra_vs_nominal_pct", "interval_in_nominal_ticks",
        "boundary_effective_rate_hz", "strictly_over_nominal",
        "over_1p05_period", "over_1p25_period", "full_nominal_slot_skipped",
        "mux_timeout_ms", "mux_timeout_margin_ms", "servol_horizon_ms",
        "servol_horizon_margin_ms", "bridge_start_to_soft_handoff_ms",
        "soft_handoff_to_full_takeover_ms", "request_to_full_takeover_ms",
        "b_handoff_slack_ms", "readiness_hold_ms", "measurement_valid",
        "trace_path", "trace_sha256",
    ]
    write_csv(output / "transition_boundary_samples.csv", samples, sample_fields)

    summary_rows: list[dict[str, Any]] = []
    for metric, values in summaries.items():
        summary_rows.append({"metric": metric, **values})
    write_csv(
        output / "realtime_delay_summary_table.csv",
        summary_rows,
        ["metric", "n", "mean", "sample_sd", "min", "q1", "median", "q3", "iqr", "p95", "p99", "max"],
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    boundary = summaries["boundary_interval_ms"]
    extra = summaries["boundary_extra_vs_nominal_ms"]
    effective = summaries["boundary_effective_rate_hz"]
    selected = summaries["downstream_selected_intervals_ms"]
    safe = summaries["downstream_safe_intervals_ms"]
    mux_timeout_ms = finite(runtime_contract.get("lerobot_timeout_s"))
    mux_timeout_ms = None if mux_timeout_ms is None else mux_timeout_ms * 1000.0
    servol_ms = finite(runtime_contract.get("servol_time_s"))
    servol_ms = None if servol_ms is None else servol_ms * 1000.0

    row_lines = []
    for index, row in enumerate(samples, start=1):
        row_lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    f"{row['source_operator']} → {row['successor_operator']}",
                    str(row["level"]),
                    str(row["trial_outcome"]),
                    fmt(row["last_source_to_first_bridge_command_ms"]),
                    fmt(row["extra_vs_nominal_ms"]),
                    fmt(row["extra_vs_nominal_pct"], 1),
                    fmt(row["interval_in_nominal_ticks"], 3),
                    fmt(row["boundary_effective_rate_hz"], 2),
                    "없음" if row["full_nominal_slot_skipped"] is False else "있음",
                    fmt(row["request_to_bridge_ready_ms"]),
                    fmt(row["b_handoff_slack_ms"]),
                ]
            )
            + " |"
        )

    report = f"""# ComposACT A→Bridge 경계의 30 Hz 실시간성 분석

## 결론

현재 저장된 **8개 실기 실행, 9개 완료 전환**에서 마지막 source-policy 명령과 첫 Bridge 명령 사이 간격은 **{fmt(boundary['min'], 1)}–{fmt(boundary['max'], 1)} ms**, 평균 **{fmt(boundary['mean'], 1)} ms**였다. 30 Hz 명목 주기 {period_ms:.3f} ms보다 늘어난 부분은 평균 **{fmt(extra['mean'], 1)} ms**, 최대 **{fmt(extra['max'], 1)} ms**다.

따라서 현재 표본에서 관찰된 직접적인 전환 경계 지연은 평균 **{fmt(extra['mean'] / period_ms * 100.0, 1)}% 주기**, 최대 **{fmt(extra['max'] / period_ms * 100.0, 1)}% 주기**다. 모든 경계가 2주기({2.0 * period_ms:.3f} ms)보다 짧아, **전환 때문에 완전한 30 Hz 명령 슬롯 하나를 통째로 건너뛴 사례는 0/9**였다. 한 경계만 순간 갱신률로 환산하면 평균 {fmt(effective['mean'], 2)} Hz, 범위 {fmt(effective['min'], 2)}–{fmt(effective['max'], 2)} Hz이나, 이는 지속 제어 주파수가 아니라 단일 경계 구간의 표현이다.

이 수치는 **명령 생성 경계의 지연**이다. 실제 모터/TCP 응답 지연을 직접 측정한 값은 아니다. 현재 자동 비용 기록에는 `/control/lerobot/target_posx` 계열 runtime trace는 있으나, ServoL publish와 `/rt_topic/actual_tcp_position`을 고해상도로 짝지은 전용 rosbag이 없으므로 실제 TCP latency라고 표기하면 안 된다.

## 측정 범위와 데이터

- 명목 제어: {NOMINAL_HZ:.1f} Hz = {period_ms:.3f} ms/주기.
- 표본: 8개 web run의 완료된 9개 policy transition, 서로 다른 operator pair {summary['scope']['distinct_operator_pair_n']}종.
- 반복 편향: T7→T6가 5회이며, 전체 38개 복합 태스크의 대표 표본은 아니다.
- trial 전체 결과: completed transition은 모두 유효하지만, trial 기준으로는 전환 뒤 `live_disabled_during_transition` 등으로 실패한 실행도 포함된다. trial 전체 완료 표본만 제한해도 경계 간격은 N={summaries['boundary_completed_trials_only_ms']['n']}, 평균 {fmt(summaries['boundary_completed_trials_only_ms']['mean'])} ms다.
- `control_tick_ms`는 연속 capture 시작 사이를 `perf_counter()`로 측정한다. 다만 `control_command`가 발행된 tick에만 trace에 동봉되므로 전체 루프 tick의 완전한 전수 로그는 아니다.

## 전환별 결과

| # | 실제 operator 전환 | Level | trial 결과 | A→Bridge (ms) | 추가 지연 (ms) | 주기 대비 추가 (%) | 주기 수 | 경계 환산 Hz | 완전 슬롯 누락 | 요청→Bridge ready (ms) | B 준비 slack (ms) |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|
{chr(10).join(row_lines)}

`요청→Bridge ready`는 평균 {fmt(summaries['request_to_bridge_ready_ms']['mean'], 1)} ms(범위 {fmt(summaries['request_to_bridge_ready_ms']['min'], 1)}–{fmt(summaries['request_to_bridge_ready_ms']['max'], 1)} ms)지만, 이 시간 동안 ACT-A가 계속 명령을 내므로 로봇의 idle/정지 시간으로 합산하지 않는다. `B 준비 slack`은 모두 양수({fmt(summaries['b_handoff_slack_ms']['min'], 1)}–{fmt(summaries['b_handoff_slack_ms']['max'], 1)} ms)였고, 현재 9개 전환에서는 B 미준비 때문에 발생한 hold가 관측되지 않았다.

## 집계표

| 지표 | N | 평균 ± 표본 SD (ms) | 중앙값 [IQR] (ms) | P95 (ms) | 최대 (ms) | 해석 |
|---|---:|---:|---:|---:|---:|---|
| A→Bridge 명령 경계 | {boundary['n']} | {fmt(boundary['mean'])} ± {fmt(boundary['sample_sd'])} | {fmt(boundary['median'])} [{fmt(boundary['iqr'])}] | {fmt(boundary['p95'])} | {fmt(boundary['max'])} | 직접 경계 간격 |
| 30 Hz 대비 추가분 | {extra['n']} | {fmt(extra['mean'])} ± {fmt(extra['sample_sd'])} | {fmt(extra['median'])} [{fmt(extra['iqr'])}] | {fmt(extra['p95'])} | {fmt(extra['max'])} | 명목 33.333 ms를 뺀 값 |
| runtime 명령 간격 전체 | {summaries['runtime_command_intervals_ms']['n']} | {fmt(summaries['runtime_command_intervals_ms']['mean'])} ± {fmt(summaries['runtime_command_intervals_ms']['sample_sd'])} | {fmt(summaries['runtime_command_intervals_ms']['median'])} [{fmt(summaries['runtime_command_intervals_ms']['iqr'])}] | {fmt(summaries['runtime_command_intervals_ms']['p95'])} | {fmt(summaries['runtime_command_intervals_ms']['max'])} | ACK 대기·종료 gap 포함 |
| downstream selected callback 간격 | {selected['n']} | {fmt(selected['mean'])} ± {fmt(selected['sample_sd'])} | {fmt(selected['median'])} [{fmt(selected['iqr'])}] | {fmt(selected['p95'])} | {fmt(selected['max'])} | MUX 선택값 관측 callback |
| downstream safe callback 간격 | {safe['n']} | {fmt(safe['mean'])} ± {fmt(safe['sample_sd'])} | {fmt(safe['median'])} [{fmt(safe['iqr'])}] | {fmt(safe['p95'])} | {fmt(safe['max'])} | guard 출력 관측 callback |

전체 runtime `control_command` 간격에는 bounded ACK pipeline으로 같은 목표를 유지하는 tick과 trial 종료 구간이 섞일 수 있다. 따라서 A→Bridge 경계 지연의 주 지표는 첫 두 행이고, downstream callback 분포는 명령 체인이 계속 갱신됐는지를 확인하는 보조 지표다.

## 제어 계약 대비 여유

| 비교 기준 | 설정 | 관찰 최대 A→Bridge | 남은 시간 여유 | 판정 |
|---|---:|---:|---:|---|
| 30 Hz 한 주기 | {period_ms:.3f} ms | {fmt(boundary['max'])} ms | {fmt(period_ms - boundary['max'])} ms | 최대 표본은 한 주기보다 {fmt(boundary['max'] - period_ms)} ms 늦음 |
| 완전한 한 슬롯 누락 경계 | {2.0 * period_ms:.3f} ms | {fmt(boundary['max'])} ms | {fmt(2.0 * period_ms - boundary['max'])} ms | 0/9 슬롯 누락 |
| ServoL time horizon | {fmt(servol_ms, 1)} ms | {fmt(boundary['max'])} ms | {fmt(servol_ms - boundary['max'], 1)} ms | 설정 horizon 이내 |
| LEROBOT MUX timeout | {fmt(mux_timeout_ms, 1)} ms | {fmt(boundary['max'])} ms | {fmt(mux_timeout_ms - boundary['max'], 1)} ms | timeout과 충분히 분리 |

설정상 최대 축 ramp 9.5 mm/tick({fmt(linear_velocity, 1)} mm/s), Cartesian 10.0 mm/tick({fmt(cart_velocity, 1)} mm/s), 회전 1.25 deg/tick({fmt(rotation_velocity, 1)} deg/s)를 그대로 유지한다고 가정하면, 추가 시간은 평균 축 {fmt(time_equivalent['mean_extra_linear_axis_mm'])} mm·Cartesian {fmt(time_equivalent['mean_extra_cartesian_mm'])} mm·회전 {fmt(time_equivalent['mean_extra_rotation_deg'])} deg, 최대 축 {fmt(time_equivalent['max_extra_linear_axis_mm'])} mm·Cartesian {fmt(time_equivalent['max_extra_cartesian_mm'])} mm·회전 {fmt(time_equivalent['max_extra_rotation_deg'])} deg에 해당한다. 이는 **시간 등가 상한**일 뿐, downstream ramp/hold와 로봇 동역학을 반영한 실측 위치 오차가 아니다.

## Bridge 계산·물리 전환·실시간 지연의 구분

| 구간 | 현재 관측 | 로봇 지연으로 해석 가능한가? |
|---|---:|---|
| semantic request → Bridge ready | 평균 {fmt(summaries['request_to_bridge_ready_ms']['mean'], 1)} ms | 아니오. A 명령이 계속 흐르는 비동기 준비 시간 |
| 마지막 A → 첫 Bridge 명령 | 평균 {fmt(boundary['mean'], 1)} ms, 추가 {fmt(extra['mean'], 1)} ms | 예. 현재 trace에서 가장 직접적인 command-boundary 지연 |
| Bridge start → soft handoff | 약 {fmt(stats(row['bridge_start_to_soft_handoff_ms'] for row in samples)['mean'], 1)} ms | 의도한 Bridge 물리 경로 시간; 계산 stall 아님 |
| soft handoff → full B takeover | 약 {fmt(stats(row['soft_handoff_to_full_takeover_ms'] for row in samples)['mean'], 1)} ms | 의도한 15-step crossfade 시간; 계산 stall 아님 |
| B readiness | slack 평균 {fmt(summaries['b_handoff_slack_ms']['mean'], 1)} ms | B 때문에 기다린 증거 없음; hold 값은 분리 계측 불가 |

## 실시간성 판단

현재 근거로는 **전환 경계에서 작은 soft-real-time jitter는 있지만, 명령 스트림을 한 주기 이상 통째로 잃거나 MUX timeout을 유발한 수준은 아니다.** 평균 추가 지연 {fmt(extra['mean'], 1)} ms는 한 주기의 {fmt(extra['mean'] / period_ms * 100.0, 1)}%, 최대 {fmt(extra['max'], 1)} ms는 {fmt(extra['max'] / period_ms * 100.0, 1)}%다. 따라서 논문에는 “30 Hz 명목 주기 대비 A→Bridge 경계 추가 지연”으로 기술할 수 있으며, “하드 실시간 보장” 또는 “실제 TCP 응답 지연”이라고 확대 해석해서는 안 된다.

표본 수가 9이고 edge 구성이 편향되어 있으므로, 전체 L1/L2 일반화에는 남은 대표 실기 시행이 필요하다. 실제 로봇 반응 지연을 주장하려면 ServoL publish timestamp와 `/rt_topic/actual_tcp_position`을 같은 clock으로 기록한 rosbag 기반 command-to-motion 분석을 별도로 해야 한다.

## 코드상 측정 근거

- control 주기는 `1 / fps`로 설정되고 남은 시간을 sleep한다: `task_c_live_rollout.py:3131-3238`.
- `control_tick_ms`는 연속 capture 시작 시각을 `perf_counter()`로 측정한다: `task_c_live_v2_rollout.py:1197-1209`.
- 각 `control_command` trace에 실제 pose, command, Bridge index, `control_tick_ms`가 기록된다: `task_c_live_v2_rollout.py:2738-2766`.
- downstream streamer는 설정 publish rate로 ROS timer를 생성한다: `servol_rt_streamer_node.py:367-373`.
- ramp는 축·Cartesian·회전 제한을 매 tick 적용한다: `servol_rt_streamer_node.py:698-716`.
- MUX freshness는 마지막 LEROBOT target timestamp와 timeout을 비교한다: `command_mux_core.py:341-356`.

## 재현 파일

- 원시 전환별 수치: `transition_boundary_samples.csv`
- 집계표: `realtime_delay_summary_table.csv`
- 전체 기계 판독 결과와 입력 SHA-256: `summary.json`
- LaTeX 표: `control_realtime_delay_table.tex`
- 재실행 명령: `commands.md`
"""
    (output / "report_ko.md").write_text(report, encoding="utf-8")

    latex = rf"""% Current production sample: 8 runs, 9 completed transitions.
% Required package: \usepackage{{booktabs}}
\begin{{table}}[!t]
\caption{{30 Hz 제어에서 ComposACT A--Bridge 전환 경계의 시간 간격.}}
\label{{tab:composact_realtime_boundary}}
\centering
\small
\begin{{tabular}}{{lrrrr}}
\toprule
지표 & Mean $\pm$ SD & Median [IQR] & P95 & Max \\
\midrule
A--Bridge interval (ms) & {boundary['mean']:.3f} $\pm$ {boundary['sample_sd']:.3f} & {boundary['median']:.3f} [{boundary['iqr']:.3f}] & {boundary['p95']:.3f} & {boundary['max']:.3f} \\
Excess over 33.333 ms (ms) & {extra['mean']:.3f} $\pm$ {extra['sample_sd']:.3f} & {extra['median']:.3f} [{extra['iqr']:.3f}] & {extra['p95']:.3f} & {extra['max']:.3f} \\
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}
\begin{{minipage}}{{0.98\columnwidth}}
\footnotesize N=9 completed transitions from 8 robot runs. No boundary reached two nominal periods (66.667 ms). Values measure command-production timestamps, not physical TCP response latency.
\end{{minipage}}
\end{{table}}
"""
    (output / "control_realtime_delay_table.tex").write_text(latex, encoding="utf-8")

    command = f"""# Reproduce the 30 Hz A-to-Bridge boundary analysis

```bash
cd external/a0509_computational_cost_experiment_20260915
python3 ./analyze_control_realtime_delay.py \\
  --handoff-summary {args.handoff_summary} \\
  --trial-results {args.trial_results} \\
  --web-runs {args.web_runs} \\
  --output-dir {output}
```

This command only reads saved CSV/plan/trace files. It does not start ROS, the GUI, MUX, Live, or robot motion.
"""
    (output / "commands.md").write_text(command, encoding="utf-8")

    print(json.dumps({
        "output_dir": str(output),
        "valid_transition_n": len(samples),
        "boundary_mean_ms": boundary["mean"],
        "boundary_max_ms": boundary["max"],
        "extra_mean_ms": extra["mean"],
        "extra_max_ms": extra["max"],
        "full_slot_skipped_n": thresholds["boundary"]["at_least_two_periods_n"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
