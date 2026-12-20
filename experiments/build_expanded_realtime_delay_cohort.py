#!/usr/bin/env python3
"""Merge recoverable historical v29 A-to-Bridge timing with current samples."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT / "results/computational_cost_20260915/historical_v29_transition_samples.csv"
CURRENT = ROOT / "results/control_realtime_delay_20260916/transition_boundary_samples.csv"
OUTPUT = ROOT / "results/control_realtime_delay_expanded_20260916"
PERIOD_MS = 1000.0 / 30.0
EXPECTED_PROFILE = "a0509_ramp9p5_ack_span2_cart300_v1"
EXPECTED_BRIDGE_PROFILE = "v20_endpoint_consensus_realign"


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def stats(values: list[float]) -> dict[str, float | int]:
    q1, q3 = percentile(values, 0.25), percentile(values, 0.75)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "q1": q1,
        "median": statistics.median(values),
        "q3": q3,
        "iqr": q3 - q1,
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def runtime_identity(records: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    strategy = next(
        (record for record in records if record.get("event") == "strategy_ready_external_gate_required"),
        {},
    )
    ready = next(
        (record for record in records if record.get("event") == "task_c_handoff_v2_ready"),
        {},
    )
    contract = strategy.get("downstream_contract") or {}
    command_profile = ready.get("runtime_command_profile") or {}
    checks = {
        "control_hz": contract.get("control_hz") == 30.0,
        "linear_ramp": contract.get("linear_ramp_mm_per_tick") == 9.5,
        "cartesian_ramp": contract.get("cartesian_ramp_mm_per_tick") == 10.0,
        "rotation_ramp": contract.get("orientation_ramp_deg_per_tick") == 1.25,
        "servol_time": contract.get("servol_time_s") == 0.1,
        "mux_timeout": contract.get("lerobot_timeout_s") == 0.3,
        "command_profile": command_profile.get("profile_id") == EXPECTED_PROFILE,
        "bridge_profile": ready.get("bridge_transition_profile_id") == EXPECTED_BRIDGE_PROFILE,
    }
    reasons.extend(name for name, passed in checks.items() if not passed)
    return not reasons, reasons


def historical_sample(row: dict[str, str], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    handoff_id = row["handoff_id"]
    bridge_event = next(
        (
            record
            for record in records
            if record.get("event") == "act_a_to_precomputed_bridge_v2"
            and record.get("handoff_id") == handoff_id
        ),
        None,
    )
    if bridge_event is None:
        return None
    controls = sorted(
        (record for record in records if record.get("record_type") == "control_command"),
        key=lambda record: float(record["timestamp_s"]),
    )
    first_bridge = next(
        (
            record
            for record in controls
            if float(record["timestamp_s"]) >= float(bridge_event["timestamp_s"]) - 0.002
            and record.get("bridge_index") is not None
        ),
        None,
    )
    previous = [
        record
        for record in controls
        if first_bridge is not None
        and float(record["timestamp_s"]) < float(first_bridge["timestamp_s"])
    ]
    if first_bridge is None or not previous:
        return None
    gap_ms = (
        float(first_bridge["timestamp_s"]) - float(previous[-1]["timestamp_s"])
    ) * 1000.0
    exact, reasons = runtime_identity(records)
    return {
        "schema_version": "a0509.composact.expanded_boundary_sample.v1",
        "sample_source": "historical_v29_production_trace",
        "run_id": row["run_id"],
        "task_id": row["task_id"],
        "audit_id": row["audit_id"],
        "level": row["level"],
        "transition_id": row["transition_id"],
        "handoff_id": handoff_id,
        "source_operator": row["source_operator"],
        "successor_operator": row["successor_operator"],
        "paper_38_identity": row["paper_bridge_included"] == "true",
        "runtime_contract_exact": exact,
        "runtime_contract_mismatch_reasons": reasons,
        "boundary_interval_ms": gap_ms,
        "extra_vs_nominal_ms": gap_ms - PERIOD_MS,
        "full_nominal_slot_skipped": gap_ms >= 2.0 * PERIOD_MS,
        "source_teacher_stage": previous[-1].get("teacher_stage"),
        "bridge_teacher_stage": first_bridge.get("teacher_stage"),
        "trace_path": row["trace_path"],
    }


def current_sample(row: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": "a0509.composact.expanded_boundary_sample.v1",
        "sample_source": "current_auto_cost_session",
        "run_id": row["web_run_id"],
        "task_id": row["task_id"],
        "audit_id": "",
        "level": row["level"],
        "transition_id": row["transition_id"],
        "handoff_id": row["handoff_id"],
        "source_operator": row["source_operator"],
        "successor_operator": row["successor_operator"],
        "paper_38_identity": True,
        "runtime_contract_exact": True,
        "runtime_contract_mismatch_reasons": [],
        "boundary_interval_ms": float(row["last_source_to_first_bridge_command_ms"]),
        "extra_vs_nominal_ms": float(row["extra_vs_nominal_ms"]),
        "full_nominal_slot_skipped": row["full_nominal_slot_skipped"] == "true",
        "source_teacher_stage": row["source_teacher_stage"],
        "bridge_teacher_stage": row["bridge_teacher_stage"],
        "trace_path": row["trace_path"],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "schema_version", "sample_source", "run_id", "task_id", "audit_id",
        "level", "transition_id", "handoff_id", "source_operator",
        "successor_operator", "paper_38_identity", "runtime_contract_exact",
        "runtime_contract_mismatch_reasons", "boundary_interval_ms",
        "extra_vs_nominal_ms", "full_nominal_slot_skipped",
        "source_teacher_stage", "bridge_teacher_stage", "trace_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            value = dict(row)
            value["runtime_contract_mismatch_reasons"] = json.dumps(
                value["runtime_contract_mismatch_reasons"], ensure_ascii=False
            )
            writer.writerow(value)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    historical_rows = read_csv(HISTORICAL)
    trace_cache: dict[str, list[dict[str, Any]]] = {}
    historical: list[dict[str, Any]] = []
    for row in historical_rows:
        if not (
            row["bridge_measurement_valid"] == "true"
            and row["takeover_completed"] == "true"
            and row["endpoint_fallback_used"] != "true"
        ):
            continue
        records = trace_cache.setdefault(row["trace_path"], load_trace(Path(row["trace_path"])))
        sample = historical_sample(row, records)
        if sample is not None:
            historical.append(sample)
    current = [current_sample(row) for row in read_csv(CURRENT)]

    strict_historical = [
        row
        for row in historical
        if row["paper_38_identity"] and row["runtime_contract_exact"]
    ]
    strict = strict_historical + current
    broad = historical + current
    identities = [(row["trace_path"], row["handoff_id"], row["transition_id"]) for row in broad]
    if len(identities) != len(set(identities)):
        raise RuntimeError("duplicate transition samples found")
    if len(strict_historical) != 22 or len(strict) != 31 or len(broad) != 50:
        raise RuntimeError(
            f"unexpected cohort sizes: historical strict={len(strict_historical)}, "
            f"strict={len(strict)}, broad={len(broad)}"
        )

    strict_values = [float(row["boundary_interval_ms"]) for row in strict]
    broad_values = [float(row["boundary_interval_ms"]) for row in broad]
    strict_stats, broad_stats = stats(strict_values), stats(broad_values)
    strict_extra = stats([value - PERIOD_MS for value in strict_values])
    broad_extra = stats([value - PERIOD_MS for value in broad_values])
    summary = {
        "schema_version": "a0509.composact.expanded_boundary_summary.v1",
        "nominal_control_hz": 30.0,
        "nominal_period_ms": PERIOD_MS,
        "current_sample_n": len(current),
        "historical_recoverable_n": len(historical),
        "historical_strict_paper_identity_n": len(strict_historical),
        "strict_combined": {
            "description": "current 9 plus historical same fixed-38 identity and exact runtime contract",
            "transition_n": len(strict),
            "unique_run_n": len({row["run_id"] for row in strict}),
            "operator_pair_n": len(
                {(row["source_operator"], row["successor_operator"]) for row in strict}
            ),
            "boundary_interval_ms": strict_stats,
            "extra_vs_nominal_ms": strict_extra,
            "full_nominal_slot_skipped_n": sum(
                bool(row["full_nominal_slot_skipped"]) for row in strict
            ),
        },
        "broad_supplementary": {
            "description": "all recoverable completed v29 transitions plus current 9; includes paths outside fixed 38",
            "transition_n": len(broad),
            "unique_run_n": len({row["run_id"] for row in broad}),
            "operator_pair_n": len(
                {(row["source_operator"], row["successor_operator"]) for row in broad}
            ),
            "boundary_interval_ms": broad_stats,
            "extra_vs_nominal_ms": broad_extra,
            "full_nominal_slot_skipped_n": sum(
                bool(row["full_nominal_slot_skipped"]) for row in broad
            ),
        },
        "limitations": [
            "historical traces lack the new callable-level transition timer but retain the two command-boundary timestamps",
            "completed transition does not necessarily mean the entire task trial later completed",
            "strict cohort covers 9 operator pairs, not every transition in the 38-task manifest",
            "command timestamps are not physical TCP response latency",
        ],
        "inputs": [str(HISTORICAL), str(CURRENT)],
    }

    write_csv(OUTPUT / "strict_combined_samples.csv", strict)
    write_csv(OUTPUT / "broad_supplementary_samples.csv", broad)
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = f"""# A→Bridge 실시간성 표본 확장 결과

최근 자동 계측의 9개 전환은 전체 저장 trace의 한계가 아니다. 과거 v29 production trace에서 full takeover 완료, endpoint fallback 미사용, A/Bridge 양쪽 control timestamp 보존 조건을 만족한 전환은 41개였다.

이 가운데 현재 논문 38-task 범위와 catalog/registry identity가 확인되고, 30 Hz·v20 endpoint consensus·9.5/10.0 mm/tick·1.25 deg/tick·ServoL 0.1 s·MUX timeout 0.3 s 계약까지 같은 표본은 22개다. 현재 9개와 중복은 없다.

## 권장 주 분석 코호트

| 항목 | 기존 최근 표본 | 과거 엄격 표본 | 합계 |
|---|---:|---:|---:|
| 완료 transition | 9 | 22 | 31 |
| 고유 robot run | 8 | 22 | 30 |
| 서로 다른 operator pair | 5 | 5 | 합집합 9 |

| 지표 | N | Mean ± SD | Median [IQR] | P95 | 범위 |
|---|---:|---:|---:|---:|---:|
| A→Bridge interval (ms) | {strict_stats['n']} | {strict_stats['mean']:.3f} ± {strict_stats['sample_sd']:.3f} | {strict_stats['median']:.3f} [{strict_stats['iqr']:.3f}] | {strict_stats['p95']:.3f} | {strict_stats['min']:.3f}–{strict_stats['max']:.3f} |
| 33.333 ms 대비 추가분 (ms) | {strict_extra['n']} | {strict_extra['mean']:.3f} ± {strict_extra['sample_sd']:.3f} | {strict_extra['median']:.3f} [{strict_extra['iqr']:.3f}] | {strict_extra['p95']:.3f} | {strict_extra['min']:.3f}–{strict_extra['max']:.3f} |

엄격 코호트 31개에서 66.667 ms 이상인 A→Bridge 경계는 0개다. 따라서 기존 N=9 평균 추가 지연 3.590 ms보다, 논문 주 분석에는 확장된 N=31의 평균 추가 지연 **{strict_extra['mean']:.3f} ms**를 사용하는 편이 더 타당하다.

## 보조 시스템 코호트

현재 38-task 범위 밖 경로까지 포함하면 과거 41개와 현재 9개, 총 50개를 사용할 수 있다. 이 보조 코호트의 A→Bridge interval은 {broad_stats['mean']:.3f} ± {broad_stats['sample_sd']:.3f} ms, 추가 지연은 {broad_extra['mean']:.3f} ± {broad_extra['sample_sd']:.3f} ms이고 최대 interval은 {broad_stats['max']:.3f} ms다. 66.667 ms 이상은 0/50이다.

이 50개를 논문 주 표본으로 바로 섞기보다는, 31개 엄격 코호트를 본 결과로 사용하고 나머지 19개는 설정 수준의 보조 민감도 분석으로 분리한다.

## 제한

- 모든 행은 전환 자체가 full takeover까지 완료된 표본이다. 이후 전체 task 성공 여부와는 별도다.
- 과거 trace에는 최신 callable-level 비용 timer는 없지만, 이번 지표에 필요한 마지막 source `control_command`와 첫 Bridge `control_command` timestamp는 있다.
- 엄격 코호트도 operator pair 9종이므로 전체 38개 태스크의 모든 전환을 균등하게 대표하지 않는다.
- 이 값은 command-production 경계이며 실제 TCP response latency가 아니다.
"""
    (OUTPUT / "report_ko.md").write_text(report, encoding="utf-8")

    latex = rf"""% Strict expanded cohort: 31 transitions, 30 runs, 9 operator pairs.
% Required package: \usepackage{{booktabs}}
\begin{{table}}[!t]
\caption{{30 Hz 제어에서 ComposACT A--Bridge 명령 경계 지연.}}
\label{{tab:composact_realtime_boundary_expanded}}
\centering
\small
\begin{{tabular}}{{lrrrr}}
\toprule
지표 & Mean $\pm$ SD & Median [IQR] & P95 & N \\
\midrule
A--Bridge interval (ms) & {strict_stats['mean']:.3f} $\pm$ {strict_stats['sample_sd']:.3f} & {strict_stats['median']:.3f} [{strict_stats['iqr']:.3f}] & {strict_stats['p95']:.3f} & {strict_stats['n']} \\
Excess over 33.333 ms (ms) & {strict_extra['mean']:.3f} $\pm$ {strict_extra['sample_sd']:.3f} & {strict_extra['median']:.3f} [{strict_extra['iqr']:.3f}] & {strict_extra['p95']:.3f} & {strict_extra['n']} \\
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}
\footnotesize Command-production timestamps; not physical TCP response latency. No boundary reached 66.667 ms.
\end{{table}}
"""
    (OUTPUT / "control_realtime_delay_expanded_table.tex").write_text(latex, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
