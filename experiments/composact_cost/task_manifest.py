"""Resolve the paper task scope from the active v29 production inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .common import read_json, sha256_file, write_json
from .paths import ACTIVE_PATHS, CATALOG, EXPERIMENT_ROOT, PROJECT_ROOT, REGISTRY, TASK_INVENTORY, add_project_import_paths


def _cross_edges(plan: Any, registry: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for left, right in zip(plan.steps, plan.steps[1:]):
        if left.operator.policy_id == right.operator.policy_id:
            continue
        spec = registry.by_key.get((left.operator.id, right.operator.id))
        rows.append(
            {
                "source_operator": left.operator.id,
                "successor_operator": right.operator.id,
                "source_policy": left.operator.policy_id,
                "successor_policy": right.operator.policy_id,
                "registry_present": spec is not None,
                "registry": None if spec is None else spec.to_record(),
            }
        )
    return rows


def build_manifest() -> dict[str, Any]:
    add_project_import_paths()
    from lerobot_robot_doosan_a0509.interior_policy.catalog import load_operator_catalog
    from lerobot_robot_doosan_a0509.interior_policy.episode_control import EpisodePlanRequest, plan_level2_episode
    from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import EdgeRuntimeRegistry

    inventory = read_json(TASK_INVENTORY)
    catalog = load_operator_catalog(
        repository_root=PROJECT_ROOT,
        config_path=CATALOG,
        audit_raw_frames=False,
    )
    registry = EdgeRuntimeRegistry.load(REGISTRY)
    active: list[dict[str, Any]] = []
    for scenario in inventory["scenarios"]:
        payload = {
            "initial_state": scenario["initial_state"],
            "goal": scenario["goal"],
            "enabled_operator_ids": scenario.get("enabled_operators"),
            "policy_switch_penalty": catalog.target.cost_config.policy_switch_penalty,
            "same_policy_continuation_penalty": catalog.target.cost_config.same_policy_continuation_penalty,
            "bridge_admission_mode": "flexible_level2",
            "allow_intermediate_release": False,
            "max_plans": 3,
        }
        if payload["enabled_operator_ids"] is None:
            payload.pop("enabled_operator_ids")
        request = EpisodePlanRequest.from_mapping(payload, catalog=catalog)
        decision = plan_level2_episode(catalog, registry, request)
        plan = decision.selected_plan
        if plan is None:
            raise RuntimeError(f"active v29 scenario lost its plan: {scenario['id']}")
        switches = max(0, len(plan.policy_sequence) - 1)
        level = "L1" if switches == 1 else "L2" if switches >= 2 else "single_policy"
        active.append(
            {
                "task_number": int(scenario["task_number"]),
                "task_id": str(scenario["id"]),
                "audit_id": str(scenario["audit_id"]),
                "name_ko": str(scenario["name_ko"]),
                "initial_state": request.initial_state.to_record(),
                "goal": dict(request.goal),
                "enabled_operator_ids": list(request.enabled_operator_ids),
                "operator_path": list(plan.operator_ids),
                "policy_sequence": list(plan.policy_sequence),
                "policy_switch_count": switches,
                "level": level,
                "total_cost": plan.total_cost,
                "runtime_compilable": decision.runtime_compilable,
                "runtime_blockers": list(decision.runtime_blockers),
                "execution_status": scenario.get("execution_status"),
                "empirical_history": scenario.get("empirical_history"),
                "physical_warnings": scenario.get("physical_warnings", []),
                "cross_policy_edges": _cross_edges(plan, registry),
                "request": request.to_record(),
                "planner_diagnostics": decision.search.diagnostics.to_record(),
            }
        )

    l1 = [item for item in active if item["level"] == "L1"]
    l2 = [item for item in active if item["level"] == "L2"]
    # The repository contains a 52-type v29 inventory but no pre-existing
    # 38-task paper manifest. The user's fixed scope (30 L1 + 8 L2, task 50
    # excluded) uniquely resolves against v29 as: every one-switch task plus
    # the eight multi-switch tasks whose source is not the drawer interior.
    selected_l2 = [
        item
        for item in l2
        if item["initial_state"]["blue_block_location"] != "drawer"
    ]
    selected_ids = {item["task_id"] for item in l1 + selected_l2}
    selected = [item for item in active if item["task_id"] in selected_ids]
    excluded = [item for item in active if item["task_id"] not in selected_ids]
    if (len(active), len(l1), len(l2), len(selected_l2), len(selected)) != (52, 30, 22, 8, 38):
        raise RuntimeError(
            "active inventory no longer resolves to 52 / L1=30 / L2=22 / selected L2=8 / final=38"
        )
    if any(item["task_number"] == 50 for item in selected):
        raise RuntimeError("task 50 unexpectedly entered the fixed 38-task scope")

    return {
        "schema_version": "a0509.composact.computational_cost.task_manifest.v1",
        "scope_status": "resolved_from_user_fixed_counts_and_active_v29_inventory",
        "scope_caveat": (
            "No pre-existing 38-task manifest was found locally. This external manifest "
            "uses all 30 one-switch v29 tasks and the 8 non-drawer-source multi-switch "
            "tasks; the 14 drawer-source multi-switch variants, including task 50, are excluded."
        ),
        "level_definition": {
            "L1": "exactly one switch between different frozen source policies",
            "L2": "two or more switches between different frozen source policies",
        },
        "production_settings": {
            "bridge_admission_mode": "flexible_level2",
            "forward_only": True,
            "allow_intermediate_release": False,
            "operator_base_cost": 1.0,
            "policy_switch_penalty": catalog.target.cost_config.policy_switch_penalty,
            "same_policy_continuation_penalty": catalog.target.cost_config.same_policy_continuation_penalty,
        },
        "inputs": {
            key: {"path": str(path), "sha256": sha256_file(path)}
            for key, path in ACTIVE_PATHS.items()
            if Path(path).is_file()
        },
        "catalog_id": catalog.catalog_id,
        "registry": {
            "schema_version": registry.schema_version,
            "runtime_command_profile_id": registry.runtime_command_profile_id,
            "execution_tail_profile_id": registry.execution_tail_profile_id,
            "shadow_timing_admission_profile_id": registry.shadow_timing_admission_profile_id,
            "edge_count": len(registry.edges),
        },
        "active_inventory_counts": {"total": 52, "L1": 30, "L2": 22},
        "paper_scope_counts": {"total": 38, "L1": 30, "L2": 8},
        "tasks": selected,
        "excluded_active_tasks": [
            {
                "task_number": item["task_number"],
                "task_id": item["task_id"],
                "audit_id": item["audit_id"],
                "level": item["level"],
                "operator_path": item["operator_path"],
                "reason": "drawer_source_multi_switch_variant_outside_user_fixed_30_plus_8_scope",
            }
            for item in excluded
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT_ROOT / "task_manifest_38.json",
    )
    args = parser.parse_args(argv)
    manifest = build_manifest()
    write_json(args.output, manifest)
    print(args.output)


if __name__ == "__main__":
    main()
