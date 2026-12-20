#!/usr/bin/env python3
"""Build a command-free T1--T11 semantic/planner snapshot for the standalone GUI.

This is the only component that knows where the robotics repository lives.  The
generated JSON is self-contained; the browser application never imports ROS,
LeRobot, a model checkpoint, or the Task-C runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "semantic_snapshot.json"
CATALOG_REL = Path("config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json")
RESULT_REL = Path(
    "docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14/"
    "symbolic_probe_result_v29.json"
)
FULL_LEVEL2_REL = Path(
    "docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14/"
    "level1_edge_inventory_52_scope_v29.json"
)
DEFAULT_LEVEL2_REGISTRY_REL = Path(
    "docs/artifacts/"
    "t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14/"
    "edge_registry_level2_spatial_v29.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_legacy_location_fields(value: Any) -> Any:
    """Canonicalize only the retired T6 planner location label in loaded inputs."""

    if isinstance(value, dict):
        return {
            key: (
                "black_table"
                if key == "blue_block_location" and item == "moving_source"
                else _normalize_legacy_location_fields(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_legacy_location_fields(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_project_path(
    project_root: Path,
    value: Path | None,
    default_relative: Path,
) -> Path:
    path = default_relative if value is None else value.expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _source_label(project_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _resolve_registry_reference(
    registry_path: Path,
    value: str | None,
) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = registry_path.parent / path
    return str(path.resolve())


def _merge_runtime_registry(
    structural_summary: dict[str, Any],
    runtime_registry: dict[str, Any],
    *,
    registry_path: Path,
) -> dict[str, Any]:
    """Overlay active runtime admission onto the immutable Level-1 edge facts."""

    structural_edges = structural_summary["edges"]
    runtime_edges = runtime_registry["edges"]
    structural_by_key = {
        (edge["source_operator"], edge["successor_operator"]): edge
        for edge in structural_edges
    }
    runtime_by_key = {
        (edge["source_operator"], edge["successor_operator"]): edge
        for edge in runtime_edges
    }
    if len(structural_by_key) != len(structural_edges):
        raise ValueError("duplicate operator pair in structural Level-2 summary")
    if len(runtime_by_key) != len(runtime_edges):
        raise ValueError("duplicate operator pair in active Level-2 registry")
    if structural_by_key.keys() != runtime_by_key.keys():
        missing_runtime = sorted(structural_by_key.keys() - runtime_by_key.keys())
        missing_structural = sorted(runtime_by_key.keys() - structural_by_key.keys())
        raise ValueError(
            "active Level-2 registry does not match the L1 edge inventory: "
            f"missing_runtime={missing_runtime}, "
            f"missing_structural={missing_structural}"
        )

    merged_edges: list[dict[str, Any]] = []
    for structural_edge in structural_edges:
        key = (
            structural_edge["source_operator"],
            structural_edge["successor_operator"],
        )
        runtime_edge = runtime_by_key[key]
        evidence = runtime_edge.get("evidence", {})
        merged = dict(structural_edge)
        merged.update(
            {
                "admission_status": runtime_edge["admission_status"],
                "validation_method": runtime_edge["validation_method"],
                "baseline_strict_verified": bool(
                    evidence.get(
                        "baseline_strict_verified",
                        structural_edge.get("baseline_strict_verified", False),
                    )
                ),
                "command_safe": bool(
                    evidence.get(
                        "command_safe",
                        structural_edge.get("command_safe", False),
                    )
                ),
                "fresh_successor_shadow_pass": bool(
                    evidence.get(
                        "fresh_successor_shadow_pass",
                        runtime_edge["admission_status"] == "flexible_verified",
                    )
                ),
                "flexible_manifest": _resolve_registry_reference(
                    registry_path,
                    runtime_edge.get("handoff_manifest"),
                ),
                "flexible_shadow": _resolve_registry_reference(
                    registry_path,
                    runtime_edge.get("policy_shadow"),
                ),
                "runtime_registry_evidence": evidence,
            }
        )
        merged_edges.append(merged)

    statuses = [edge["admission_status"] for edge in merged_edges]
    counts = {
        "command_safe_edges": sum(bool(edge["command_safe"]) for edge in merged_edges),
        "flexible_semantic_candidate_edges": statuses.count(
            "flexible_semantic_candidate"
        ),
        "flexible_verified_edges": statuses.count("flexible_verified"),
        "level1_direct_edges": len(merged_edges),
        "temporarily_unavailable_edges": statuses.count("temporarily_unavailable"),
    }
    return {
        **structural_summary,
        "counts": counts,
        "edges": merged_edges,
        "active_runtime_registry": {
            "path": str(registry_path),
            "sha256": _sha256(registry_path),
            "composition_id": runtime_registry.get("composition_id"),
        },
    }


def _semantic_task_snapshot(
    project_root: Path,
    task_id: str,
    task_cfg: dict[str, Any],
    task_audit: dict[str, Any],
    operators: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    semantic_path = project_root / task_cfg["semantic_artifact"]
    semantic = _load_json(semantic_path)
    operator_ids_by_segment: dict[str, list[str]] = {}
    for operator in operators:
        if operator["policy_id"] != task_id:
            continue
        for segment_id in operator.get("semantic_segment_ids", []):
            operator_ids_by_segment.setdefault(segment_id, []).append(operator["id"])

    segments: list[dict[str, Any]] = []
    for segment in semantic.get("segments", []):
        spec = segment.get("spec", {})
        segment_id = spec.get("segment_id", "unknown")
        segments.append(
            {
                "segment_id": segment_id,
                "parent_subgoal": spec.get("parent_subgoal"),
                "semantic_label": spec.get("semantic_label"),
                "label_ko": spec.get("label_ko"),
                "start_anchor": spec.get("start_anchor"),
                "end_anchor": spec.get("end_anchor"),
                "gripper_semantics": spec.get("gripper_semantics"),
                "manipulated_object": spec.get("manipulated_object"),
                "entry_state": spec.get("entry_state", {}),
                "exit_state": spec.get("exit_state", {}),
                "evidence": spec.get("evidence", []),
                "confidence": spec.get("confidence", "unknown"),
                "path_length_mm": segment.get("path_length_mm", {}),
                "phase_residual_mm": segment.get("phase_residual_mm", {}),
                "operator_ids": sorted(operator_ids_by_segment.get(segment_id, [])),
            }
        )

    events = [
        {"event_id": event_id, **event}
        for event_id, event in semantic.get("events", {}).items()
    ]
    source_rel = str(Path(task_cfg["semantic_artifact"]))
    task = {
        "task_id": task_id,
        "task_description": task_cfg.get(
            "planner_task_description", task_cfg["task_description"]
        ),
        "dataset_task_description": task_cfg["task_description"],
        "dataset_repo_id": semantic.get("dataset_repo_id"),
        "dataset_root": task_cfg["dataset_root"],
        "checkpoint": task_cfg["checkpoint"],
        "episode_count": task_audit["episode_count"],
        "total_frames": task_audit["total_frames"],
        "fps": task_audit["fps"],
        "act_contract": {
            "checkpoint_type": task_audit["checkpoint_type"],
            "chunk_size": task_audit["chunk_size"],
            "n_action_steps": task_audit["n_action_steps"],
            "action_shape": task_audit["action_shape"],
            "input_contract": task_audit["input_contract"],
        },
        "semantic_evidence": {
            "source_path": source_rel,
            "sha256_verified": task_audit["semantic_sha256_verified"],
            "phase_support_sha256_verified": task_audit[
                "phase_support_sha256_verified"
            ],
            "representative_kind": task_audit["representative_kind"],
            "representative_episode_selected": task_audit[
                "representative_episode_selected"
            ],
            "semantic_robot_executable": task_audit["semantic_robot_executable"],
            "scope": semantic.get("scope", {}),
        },
        "event_grammar": task_audit["event_grammar"],
        "events": events,
        "segments": segments,
    }
    return task, {source_rel: _sha256(semantic_path)}


def _scenario(
    scenario_id: str,
    name_ko: str,
    description_ko: str,
    initial: dict[str, Any],
    goal: dict[str, Any],
    enabled_operators: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": scenario_id,
        "name_ko": name_ko,
        "description_ko": description_ko,
        "initial_state": initial,
        "goal": goal,
        "enabled_operators": enabled_operators,
    }


def build_snapshot(
    project_root: Path,
    edge_registry_path: Path | None = None,
    *,
    catalog_path: Path | None = None,
    result_path: Path | None = None,
    full_level2_path: Path | None = None,
) -> dict[str, Any]:
    catalog_path = _resolve_project_path(project_root, catalog_path, CATALOG_REL)
    result_path = _resolve_project_path(project_root, result_path, RESULT_REL)
    full_level2_path = _resolve_project_path(project_root, full_level2_path, FULL_LEVEL2_REL)
    edge_registry_path = _resolve_project_path(
        project_root, edge_registry_path, DEFAULT_LEVEL2_REGISTRY_REL
    )
    catalog = _load_json(catalog_path)
    result = _load_json(result_path)
    runtime_registry = _normalize_legacy_location_fields(
        _load_json(edge_registry_path)
    )
    full_level2 = _merge_runtime_registry(
        _normalize_legacy_location_fields(_load_json(full_level2_path)),
        runtime_registry,
        registry_path=edge_registry_path,
    )
    operator_audit = result["artifact_audit"]["operators"]

    operators: list[dict[str, Any]] = []
    for operator in catalog["operators"]:
        enriched = dict(operator)
        audit = dict(operator_audit[operator["id"]])
        if operator["id"] == "T6.acquire_moving_block":
            stale = (
                "moving_blue_block is represented by "
                "blue_block_location=moving_source in planner state"
            )
            corrected = (
                "artifact moving_blue_block=source_region is normalized to "
                "planner blue_block_location=black_table"
            )
            audit["evidence_limitations"] = [
                corrected if item == stale else item
                for item in audit.get("evidence_limitations", [])
            ]
        enriched["audit"] = audit
        operators.append(enriched)

    tasks: dict[str, Any] = {}
    source_hashes = {
        _source_label(project_root, catalog_path): _sha256(catalog_path),
        _source_label(project_root, result_path): _sha256(result_path),
        _source_label(project_root, full_level2_path): _sha256(full_level2_path),
    }
    source_hashes[_source_label(project_root, edge_registry_path)] = _sha256(edge_registry_path)
    for task_id in sorted(catalog["tasks"]):
        task, hashes = _semantic_task_snapshot(
            project_root,
            task_id,
            catalog["tasks"][task_id],
            result["artifact_audit"]["tasks"][task_id],
            operators,
        )
        tasks[task_id] = task
        source_hashes.update(hashes)

    base = {
        "drawer": "unknown",
        "white_container": "unknown",
        "blue_block_location": "unknown",
        "holding": "none",
        "gripper": "open",
        "contact_mode": "free_space",
        "support_blue_block_location": "unknown",
        "stack": "unknown",
    }
    target = catalog["target_experiment"]
    controlled = target["controlled_operator_whitelist"]
    verified_t6_terminal_sources = sorted(
        edge["source_operator"]
        for edge in full_level2["edges"]
        if edge["successor_operator"] == "T6.stack_on_support_block"
        and edge["admission_status"] == "flexible_verified"
        and not edge["source_operator"].startswith("T6.")
    )
    scenarios = [
        _scenario(
            "target_controlled",
            "목표 실험 · T4→T2→T4 고정",
            "서랍 열기 → 왼쪽 바닥 블록 파지 → 서랍 투입 → 서랍 닫기. 네 operator만 허용합니다.",
            target["initial_state"],
            target["goal"],
            controlled,
        ),
        _scenario(
            "target_full_catalog",
            "목표 실험 · T1~T11 전체",
            "같은 목표를 27개 operator 전체에서 uniform-cost search합니다.",
            target["initial_state"],
            target["goal"],
            None,
        ),
        _scenario(
            "left_floor_to_black_table",
            "T2 · 왼쪽 바닥→검은 테이블",
            "physical setup override를 적용한 T2 방향성을 확인합니다.",
            {**base, "blue_block_location": "left_floor"},
            {"blue_block_location": "black_table", "holding": "none", "gripper": "open"},
            ["T2.acquire_from_floor", "T2.deliver_to_black_table"],
        ),
        _scenario(
            "black_table_to_right_floor",
            "T3 · 검은 테이블→오른쪽 바닥",
            "physical setup override를 적용한 T3 방향성을 확인합니다.",
            {**base, "blue_block_location": "black_table"},
            {"blue_block_location": "right_floor", "holding": "none", "gripper": "open"},
            ["T3.acquire_from_black_table", "T3.deliver_to_floor"],
        ),
        _scenario(
            "t9_black_table_to_drawer_top",
            "Level 1 · T9 검은 테이블→서랍 위",
            "T9 단일 ACT 정책의 정규화된 acquire→deliver 경로입니다. 교차-policy Bridge는 사용하지 않습니다.",
            {**base, "blue_block_location": "black_table"},
            {
                "blue_block_location": "drawer_top",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T9.acquire_from_black_table",
                "T9.deliver_to_drawer_top",
            ],
        ),
        _scenario(
            "t10_black_table_to_left_floor",
            "Level 1 · T10 검은 테이블→왼쪽 바닥",
            "T10 단일 ACT 정책의 정규화된 acquire→deliver 경로입니다. 교차-policy Bridge는 사용하지 않습니다.",
            {**base, "blue_block_location": "black_table"},
            {
                "blue_block_location": "left_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T10.acquire_from_black_table",
                "T10.deliver_to_left_floor",
            ],
        ),
        _scenario(
            "t11_right_floor_to_black_table",
            "Level 1 · T11 오른쪽 바닥→검은 테이블",
            "T11 단일 ACT 정책의 정규화된 acquire→deliver 경로입니다. 교차-policy Bridge는 사용하지 않습니다.",
            {**base, "blue_block_location": "right_floor"},
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T11.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t2_black_table",
            "Level 2 · T11 acquire→T2 검은 테이블",
            "T11으로 오른쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge와 T2 tail로 검은 테이블에 놓습니다.",
            {**base, "blue_block_location": "right_floor"},
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T2.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t10_left_floor",
            "Level 2 · T11 acquire→T10 왼쪽 바닥",
            "T11으로 오른쪽 바닥 블록을 파지한 뒤 v18 공통 Bridge와 T10 tail로 왼쪽 바닥에 놓습니다.",
            {**base, "blue_block_location": "right_floor"},
            {
                "blue_block_location": "left_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T10.deliver_to_left_floor",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t9_drawer_top",
            "Level 2 · T11 acquire→T9 서랍 위",
            "T11으로 오른쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge와 T9 tail로 서랍 위에 놓습니다.",
            {**base, "blue_block_location": "right_floor"},
            {
                "blue_block_location": "drawer_top",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T9.deliver_to_drawer_top",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t6_stack",
            "Level 2 · T11 acquire→T6 블록 적층",
            "T11으로 오른쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge와 T6 tail로 support block 위에 적층합니다.",
            {
                **base,
                "blue_block_location": "right_floor",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
            },
            {
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T6.stack_on_support_block",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t4_drawer",
            "Level 2 · 오른쪽 바닥→서랍 안",
            "서랍은 열고 흰 컨테이너는 닫은 상태에서 T11로 오른쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge로 T4의 투입·닫기 tail을 실행합니다.",
            {
                **base,
                "drawer": "open",
                "white_container": "closed",
                "blue_block_location": "right_floor",
            },
            {
                "drawer": "closed",
                "blue_block_location": "drawer",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T4.deliver_to_drawer",
                "T4.close_drawer",
            ],
        ),
        _scenario(
            "level2_t11_acquire_to_t1_white_container",
            "Level 2 · 오른쪽 바닥→흰 컨테이너 (사전 열림)",
            "서랍은 닫고 흰 컨테이너는 연 상태에서 T11로 오른쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge와 T1 tail로 흰 컨테이너에 넣습니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "open",
                "blue_block_location": "right_floor",
            },
            {
                "blue_block_location": "white_container",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T11.acquire_from_right_floor",
                "T1.deliver_to_white_container",
            ],
        ),
        _scenario(
            "level2_closed_white_container_t1_t11_t1",
            "Level 2 · 오른쪽 바닥→닫힌 흰 컨테이너",
            "T1 O1에서 흰 컨테이너를 연 뒤 exact-semantic-exit 공통 Bridge로 T11 acquire에 진입하고, 검증된 T11→T1 Bridge로 투입합니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "right_floor",
            },
            {
                "white_container": "open",
                "blue_block_location": "white_container",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T1.open_white_container",
                "T11.acquire_from_right_floor",
                "T1.deliver_to_white_container",
            ],
        ),
        _scenario(
            "level2_t2_acquire_to_t11_black_table",
            "Level 2 · T2 acquire→T11 검은 테이블",
            "T2로 왼쪽 바닥 블록을 파지한 뒤 검증된 공통 Bridge와 새 T11 tail로 검은 테이블에 놓습니다.",
            {**base, "blue_block_location": "left_floor"},
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T2.acquire_from_floor",
                "T11.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t10_acquire_to_t3_right_floor",
            "Level 2 · T10 acquire→T3 오른쪽 바닥",
            "T10으로 검은 테이블 블록을 파지한 뒤 검증된 공통 Bridge와 T3 tail로 오른쪽 바닥에 놓습니다.",
            {**base, "blue_block_location": "black_table"},
            {
                "blue_block_location": "right_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T10.acquire_from_black_table",
                "T3.deliver_to_floor",
            ],
        ),
        _scenario(
            "level2_t3_acquire_to_t9_drawer_top",
            "Level 2 · T3 acquire→T9 서랍 위",
            "T3로 검은 테이블 블록을 파지한 뒤 검증된 공통 Bridge와 T9 tail로 서랍 위에 놓습니다.",
            {**base, "blue_block_location": "black_table"},
            {
                "blue_block_location": "drawer_top",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T3.acquire_from_black_table",
                "T9.deliver_to_drawer_top",
            ],
        ),
        _scenario(
            "level2_left_floor_to_right_floor",
            "Level 2 · 왼쪽 바닥→오른쪽 바닥",
            "T2로 왼쪽 바닥에서 파지한 뒤 검증된 T2→T3 Bridge를 거쳐 T3 tail로 오른쪽 바닥에 놓습니다.",
            {**base, "blue_block_location": "left_floor"},
            {
                "blue_block_location": "right_floor",
                "holding": "none",
                "gripper": "open",
            },
            ["T2.acquire_from_floor", "T3.deliver_to_floor"],
        ),
        _scenario(
            "t1_container",
            "T1 · 흰색 컨테이너 투입",
            "검은 테이블 블록을 흰색 컨테이너에 넣는 전체 semantic chain입니다.",
            {
                **base,
                "white_container": "closed",
                "blue_block_location": "black_table",
            },
            {
                "white_container": "open",
                "blue_block_location": "white_container",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T1.open_white_container",
                "T1.acquire_from_black_table",
                "T1.deliver_to_white_container",
            ],
        ),
        _scenario(
            "t4_drawer",
            "T4 · 서랍 투입",
            "T4 whole-task의 네 semantic operator를 확인합니다.",
            {**base, "drawer": "closed", "blue_block_location": "black_table"},
            {"drawer": "closed", "blue_block_location": "drawer", "holding": "none", "gripper": "open"},
            [
                "T4.open_drawer",
                "T4.acquire_from_black_table",
                "T4.deliver_to_drawer",
                "T4.close_drawer",
            ],
        ),
        _scenario(
            "t5_retrieve",
            "T5 · 서랍에서 꺼내기",
            "서랍 내부 블록을 검은 테이블로 꺼내고 서랍을 닫습니다.",
            {**base, "drawer": "closed", "blue_block_location": "drawer"},
            {"drawer": "closed", "blue_block_location": "black_table", "holding": "none", "gripper": "open"},
            [
                "T5.open_drawer",
                "T5.acquire_from_drawer",
                "T5.deliver_to_black_table",
                "T5.close_drawer",
            ],
        ),
        _scenario(
            "level2_drawer_to_left_floor_closed",
            "Level 2 · 서랍 안→왼쪽 바닥",
            "닫힌 서랍을 T5로 열고 블록을 파지한 뒤 공통 Bridge로 T10의 왼쪽 바닥 release를 실행하고, exact-entry Bridge로 T5 S5 처음부터 서랍을 닫습니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "drawer",
            },
            {
                "drawer": "closed",
                "blue_block_location": "left_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.open_drawer",
                "T5.acquire_from_drawer",
                "T10.deliver_to_left_floor",
                "T5.close_drawer",
            ],
        ),
        _scenario(
            "experiment_25_drawer_open_to_left_floor",
            "실험 25 · 열린 서랍 안→왼쪽 바닥 (계획 전용)",
            "사용자가 보고한 초기·목표를 그대로 보존합니다. T5의 내부 acquire 구간부터 시작하는 초기 정책 재진입은 아직 start-certified가 아니므로 symbolic plan은 보이지만 실기 실행은 fail-closed입니다. 실기는 닫힌 서랍에서 시작하는 Level 2 프리셋을 사용합니다.",
            {
                **base,
                "drawer": "open",
                "white_container": "open",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "left_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.acquire_from_drawer",
                "T10.deliver_to_left_floor",
            ],
        ),
        _scenario(
            "experiment_26_drawer_closed_to_right_floor",
            "실험 26 · 닫힌 서랍 안→오른쪽 바닥",
            "닫힌 서랍을 열어 블록을 파지한 뒤 T3 tail로 오른쪽 바닥에 놓습니다. 목표는 블록 위치만 제약하며 완료 후 서랍을 다시 닫도록 강제하지 않습니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "right_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.open_drawer",
                "T5.acquire_from_drawer",
                "T3.deliver_to_floor",
            ],
        ),
        _scenario(
            "experiment_30_drawer_closed_to_white_container",
            "실험 30 · 닫힌 서랍 안→닫힌 흰 컨테이너",
            "흰 컨테이너와 서랍을 연 뒤 서랍 속 블록을 파지해 흰 컨테이너에 넣습니다. 목표는 블록 위치만 제약하며 완료 후 서랍을 다시 닫도록 강제하지 않습니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "white_container",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T1.open_white_container",
                "T5.open_drawer",
                "T5.acquire_from_drawer",
                "T1.deliver_to_white_container",
            ],
        ),
        _scenario(
            "experiment_35_stacked_top_to_drawer",
            "실험 35 · 쌓인 위쪽 블록→서랍 안",
            "검은 테이블의 support 블록 위에 실제로 쌓인 상단 블록을 T8로 파지해 서랍 안에 넣고 닫습니다. 파란 블록 2개 배치 확인이 필수입니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
            },
            {
                "drawer": "closed",
                "blue_block_location": "drawer",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T4.open_drawer",
                "T8.acquire_top_block_from_stack",
                "T4.deliver_to_drawer",
                "T4.close_drawer",
            ],
        ),
        _scenario(
            "experiment_36_stacked_top_to_white_container",
            "실험 36 · 쌓인 위쪽 블록→흰 컨테이너",
            "검은 테이블의 support 블록 위에 실제로 쌓인 상단 블록을 T8로 파지해 흰 컨테이너에 넣습니다. 파란 블록 2개 배치 확인이 필수입니다.",
            {
                **base,
                "drawer": "closed",
                "white_container": "closed",
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
            },
            {
                "blue_block_location": "white_container",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T1.open_white_container",
                "T8.acquire_top_block_from_stack",
                "T1.deliver_to_white_container",
            ],
        ),
        _scenario(
            "t6_stack",
            "T6 · 블록 적층",
            "검은 테이블 위의 이동 블록을 support block 위에 적층하는 symbolic chain입니다.",
            {
                **base,
                "blue_block_location": "black_table",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
            },
            {"blue_block_location": "stacked", "stack": "assembled", "holding": "none", "gripper": "open"},
            ["T6.acquire_moving_block", "T6.stack_on_support_block"],
        ),
        _scenario(
            "level2_left_floor_to_stack",
            "Level 2 · 왼쪽 바닥→블록 적층",
            "T2로 왼쪽 바닥 블록을 파지한 뒤 공통 verified Bridge와 T6 tail로 support block 위에 적층합니다.",
            {
                **base,
                "blue_block_location": "left_floor",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
            },
            {
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
                "holding": "none",
                "gripper": "open",
            },
            ["T2.acquire_from_floor", "T6.stack_on_support_block"],
        ),
        _scenario(
            "level2_common_acquire_to_stack",
            "Level 2 · 공통 acquire→T6 적층",
            "현재 registry에서 verified인 모든 acquire→T6 stack edge를 같은 규격으로 활성화합니다. 초기 위치와 drawer/container 상태에 맞는 acquire가 선택됩니다.",
            {
                **base,
                "blue_block_location": "left_floor",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
            },
            {
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
                "holding": "none",
                "gripper": "open",
            },
            [*verified_t6_terminal_sources, "T6.stack_on_support_block"],
        ),
        _scenario(
            "t7_drawer_top_to_black_table",
            "T7 · 서랍 위→검은 테이블",
            "서랍 위의 파란 블록을 집어 검은 테이블에 놓는 semantic chain입니다.",
            {**base, "blue_block_location": "drawer_top"},
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            ["T7.acquire_from_drawer_top", "T7.deliver_to_black_table"],
        ),
        _scenario(
            "level2_drawer_top_to_drawer",
            "Level 2 · 서랍 위→서랍",
            "T4로 서랍을 연 뒤 T7로 서랍 위 블록을 파지해 T4로 서랍 안에 넣고 닫습니다.",
            {
                **base,
                "drawer": "closed",
                "blue_block_location": "drawer_top",
            },
            {
                "drawer": "closed",
                "blue_block_location": "drawer",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T4.open_drawer",
                "T7.acquire_from_drawer_top",
                "T4.deliver_to_drawer",
                "T4.close_drawer",
            ],
        ),
        _scenario(
            "t8_unstack_to_black_table",
            "T8 · 적층 해체→검은 테이블",
            "support block 위 상단 블록을 분리해 검은 테이블에 놓습니다.",
            {
                **base,
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
            },
            {
                "blue_block_location": "black_table",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T8.acquire_top_block_from_stack",
                "T8.deliver_unstacked_to_black_table",
            ],
        ),
        _scenario(
            "level2_t5_acquire_to_t7_deliver",
            "Level 2 · T5 acquire→T7 deliver",
            "서랍에서 파지한 블록을 T7 tail로 검은 테이블에 놓는 command-free runtime-contract-compatible 조합입니다.",
            {
                **base,
                "drawer": "open",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.acquire_from_drawer",
                "T7.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t8_acquire_to_t2_deliver",
            "Level 2 · T8 acquire→T2 deliver",
            "적층 상단 블록을 T8로 파지한 뒤 T2 tail로 검은 테이블에 놓는 command-free runtime-contract-compatible 조합입니다.",
            {
                **base,
                "blue_block_location": "stacked",
                "support_blue_block_location": "black_table",
                "stack": "assembled",
            },
            {
                "blue_block_location": "black_table",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T8.acquire_top_block_from_stack",
                "T2.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t5_acquire_to_t2_deliver",
            "Level 2 · T5 acquire→T2 deliver",
            "서랍에서 T5로 파지한 블록을 T2 tail로 검은 테이블에 놓는 새 Level 2 조합입니다.",
            {
                **base,
                "drawer": "open",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "black_table",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.acquire_from_drawer",
                "T2.deliver_to_black_table",
            ],
        ),
        _scenario(
            "level2_t4_acquire_to_t3_deliver",
            "Level 2 · T4 acquire→T3 오른쪽 바닥",
            "T4로 검은 테이블 블록을 파지한 뒤 T3 tail로 오른쪽 바닥에 놓는 Level 2 조합입니다.",
            {
                **base,
                "drawer": "open",
                "blue_block_location": "black_table",
            },
            {
                "blue_block_location": "right_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T4.acquire_from_black_table",
                "T3.deliver_to_floor",
            ],
        ),
        _scenario(
            "level2_t5_acquire_to_t3_right_floor",
            "Level 2 · T5 acquire→T3 오른쪽 바닥",
            "T5로 서랍에서 파지한 뒤 검증된 direct Bridge와 T3 tail로 오른쪽 바닥에 놓습니다.",
            {
                **base,
                "drawer": "open",
                "blue_block_location": "drawer",
            },
            {
                "blue_block_location": "right_floor",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T5.acquire_from_drawer",
                "T3.deliver_to_floor",
            ],
        ),
        _scenario(
            "t6_then_t8_stack_roundtrip",
            "T6/T8 · 단일 최종상태 shortcut 확인",
            "최종 상태만 주면 Dijkstra가 불필요한 적층을 생략합니다. 순서가 필요한 T6→T8은 T6 stack과 T8 unstack 시나리오를 단계별 목표로 실행하세요.",
            {
                **base,
                "blue_block_location": "black_table",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
            },
            {
                "blue_block_location": "black_table",
                "support_blue_block_location": "black_table",
                "stack": "unassembled",
                "holding": "none",
                "gripper": "open",
            },
            [
                "T6.acquire_moving_block",
                "T6.stack_on_support_block",
                "T8.acquire_top_block_from_stack",
                "T8.deliver_unstacked_to_black_table",
            ],
        ),
    ]

    additional_v2_edges: list[dict[str, Any]] = []
    for edge in full_level2["edges"]:
        transition_type = edge["transition_type"]
        exact = bool(edge["command_safe"])
        shadow_ready = edge["admission_status"] == "flexible_verified"
        missing: list[str] = []
        if not exact:
            missing.extend(
                [
                    "planner_reviewed_edge_episode_manifest",
                    "edge_specific_bridge_hard_filter_and_dry_run",
                ]
            )
        if not shadow_ready:
            missing.append("edge_specific_fresh_successor_prefix_shadow")
        manifest_path = (
            None
            if edge.get("flexible_manifest") is None
            else Path(edge["flexible_manifest"]).expanduser().resolve()
        )
        manifest = (
            None
            if manifest_path is None or not manifest_path.is_file()
            else _load_json(manifest_path)
        )
        passing_handoff = None if manifest is None else manifest.get("handoff_id")
        passing_reports = (
            [str(Path(edge["flexible_shadow"]).expanduser().resolve())]
            if shadow_ready and edge.get("flexible_shadow")
            else []
        )
        additional_v2_edges.append(
            {
                "source_operator": edge["source_operator"],
                "successor_operator": edge["successor_operator"],
                "symbolic": {
                    "valid": True,
                    "reasons": [],
                    "transition_type": transition_type,
                },
                "source_support_available": True,
                "successor_support_available": True,
                "source_checkpoint_available": True,
                "successor_checkpoint_available": True,
                "v2_code_contract_available": True,
                "external_planner_authority_available": True,
                "structural_runtime_mapping": True,
                "exact_episode_manifest_ready": exact,
                "matching_episode_manifests": (
                    [] if passing_handoff is None else [passing_handoff]
                ),
                "policy_shadow_ready": shadow_ready,
                "matching_policy_shadow_reports": passing_reports,
                "runtime_contract_compatible": shadow_ready,
                "missing_runtime_work": missing,
                "physical_validation_performed": False,
                "candidate_feasible": int(exact),
                "candidate_total": 1,
                "representative_handoff_id": passing_handoff,
                "bridge_admission_mode": "flexible_level2",
                "bridge_admission_status": edge["admission_status"],
                "validation_method": edge["validation_method"],
                "context_independent": edge["context_independent"],
                "required_persistent_context": edge[
                    "required_persistent_context"
                ],
            }
        )

    selection_analysis = dict(result["selection_analysis"])
    selection_analysis["T6"] = (
        "its acquisition requires block=black_table plus a support block and "
        "its effect is stacked, not block=drawer"
    )

    return {
        "schema_version": "1.1.0",
        "snapshot_id": f"{catalog['catalog_id']}_dijkstra_{edge_registry_path.stem}",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_of_truth": {
            "project_root_at_export": str(project_root),
            "catalog_id": catalog["catalog_id"],
            "catalog_operator_count": len(operators),
            "source_sha256": source_hashes,
            "active_runtime_registry": full_level2["active_runtime_registry"],
            "snapshot_is_runtime_independent": True,
            "robot_commands_available": False,
        },
        "interpretation_contract": {
            "symbolic_plan_means": "preconditions/effects/cursor/cost contract admits a path",
            "symbolic_plan_does_not_mean": [
                "a physically feasible Bridge has been generated for every edge",
                "fresh ACT successor prefix compatibility has passed",
                "collision, IK, object retention, or physical success is proven",
            ],
            "levels": {
                "LEVEL_1": "symbolically plannable",
                "LEVEL_2": "exact edge manifests and V2 shadow/runtime contract ready",
                "LEVEL_3": "bounded physical experiment completed successfully",
            },
        },
        "world_state_schema": {
            "drawer": ["open", "closed", "unknown"],
            "white_container": ["open", "closed", "unknown"],
            "blue_block_location": [
                "left_floor",
                "right_floor",
                "black_table",
                "drawer",
                "white_container",
                "held",
                "stacked",
                "drawer_top",
                "unknown",
            ],
            "holding": ["none", "blue_block", "unknown"],
            "gripper": ["open", "closed", "unknown"],
            "contact_mode": [
                "free_space",
                "free_transport",
                "contact_manipulation",
                "unknown",
            ],
            "support_blue_block_location": ["black_table", "absent", "unknown"],
            "stack": ["unassembled", "assembled", "unknown"],
        },
        "physical_setup_overrides": catalog["physical_setup_overrides"],
        "tasks": tasks,
        "operators": operators,
        "scenarios": scenarios,
        "default_cost": target["cost"],
        "baseline_validation": {
            "classification": result["classification"],
            "physical_validation_performed": result["physical_validation_performed"],
            "pass_conditions": result["pass_conditions"],
            "controlled_search": result["controlled_search"],
            "controlled_replay": result["controlled_replay"],
            "full_catalog_search": result["full_catalog_search"],
            "T5_alternative": result["T5_alternative"],
            "selection_analysis": selection_analysis,
            "v2_code_audit": result["v2_code_audit"],
            "v2_edge_shadow_validation": additional_v2_edges,
            "full_level2_coverage_counts": full_level2["counts"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--symbolic-result", type=Path, default=None)
    parser.add_argument("--level1-inventory", type=Path, default=None)
    parser.add_argument(
        "--edge-registry",
        type=Path,
        default=None,
        help="active Level-2 registry; defaults to the project T1--T11 v29 registry",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    snapshot = build_snapshot(
        args.project_root.resolve(),
        edge_registry_path=args.edge_registry,
        catalog_path=args.catalog,
        result_path=args.symbolic_result,
        full_level2_path=args.level1_inventory,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "tasks": len(snapshot["tasks"]),
                "segments": sum(len(task["segments"]) for task in snapshot["tasks"].values()),
                "operators": len(snapshot["operators"]),
                "classification": snapshot["baseline_validation"]["classification"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
