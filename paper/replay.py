"""Run the ComposACT v29 planner and compiler on a CPU, without robot I/O."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import tempfile

from .offline import (INVENTORY, PAPER_TASKS, REGISTRY, ROOT, EdgeRuntimeRegistry,
                      load_planning_catalog, prepare_support, read, require, sha256)
from lerobot_robot_doosan_a0509.interior_policy.episode_control import (
    EpisodePlanRequest, compile_episode_decision, plan_level2_episode,
)
from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import (
    _assert_command_free_policy_shadow,
)
from lerobot_robot_doosan_a0509.task_c_handoff.models import EpisodeHandoffManifest


def verify_files():
    checks = read(ROOT / "paper/files.json")
    for name, expected in checks.items():
        require(sha256(ROOT / name) == expected, f"Checksum mismatch for {name}")


def verify_edges(registry):
    counts = Counter(edge.admission_status for edge in registry.by_key.values())
    require(counts == {"flexible_verified": 183, "flexible_semantic_candidate": 46},
            f"Unexpected edge counts: {counts}")
    for key, spec in registry.by_key.items():
        if spec.admission_status != "flexible_verified":
            continue
        manifest = EpisodeHandoffManifest.load(spec.handoff_manifest_path)
        _assert_command_free_policy_shadow(
            manifest, spec, timing_profile_id=registry.shadow_timing_admission_profile_id
        )
        require((manifest.source.task, manifest.successor.task) ==
                tuple(op.split(".")[0] for op in key), f"Mismatched policy pair: {key}")


def plan(catalog, registry, initial, scenario):
    request = EpisodePlanRequest.from_mapping(
        dict(initial_state=initial, goal=scenario["goal"], bridge_admission_mode="flexible_level2",
             max_plans=3, policy_switch_penalty=0.25, same_policy_continuation_penalty=0.0,
             allow_intermediate_release=False),
        catalog=catalog,
    )
    return plan_level2_episode(catalog, registry, request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", metavar="E001", type=str.upper, help="Plan one scenario, identified by audit ID")
    group.add_argument("--verify", action="store_true", help="Check the 38 paper tasks and all 120 expanded inputs")
    args = parser.parse_args()
    if args.verify:
        verify_files()
    catalog = load_planning_catalog()
    registry = EdgeRuntimeRegistry.load(REGISTRY)
    scenarios = {item["audit_id"]: item for item in read(INVENTORY)["scenarios"]}
    if not args.verify:
        task_id = args.task or "E001"
        if task_id not in scenarios:
            parser.error("Choose one of " + ", ".join(scenarios))
        scenario = scenarios[task_id]
        decision = plan(catalog, registry, scenario["initial_state"], scenario)
        best = decision.selected_plan
        require(best is not None, "No eligible plan")
        print(f"{task_id}   {scenario['initial_state']['blue_block_location']} -> "
              f"{scenario['goal']['blue_block_location']}")
        print(" -> ".join(best.operator_ids))
        print(f"Cost {best.total_cost:.2f}   |   Offline planning only")
        return
    require(len(catalog.operators) == 27 and len(catalog.audit.tasks) == 11, "Wrong v29 catalog")
    require(len(scenarios) == 52, "Wrong scenario count")
    verify_edges(registry)
    print("Verified 11 policies, 27 operators and 183 command-free transitions. 46 candidates excluded.")
    paper = read(PAPER_TASKS)["tasks"]
    require(Counter(t["level"] for t in paper) == {"L1": 30, "L2": 8}, "Wrong task split")
    require(len({t["audit_id"] for t in paper}) == 38, "Duplicate paper task")
    for task in paper:
        req = EpisodePlanRequest.from_mapping(task["request"], catalog=catalog)
        decision = plan_level2_episode(catalog, registry, req)
        best = decision.selected_plan
        require(best is not None and list(best.operator_ids) == task["operator_path"]
                and best.total_cost == task["total_cost"], f"Paper mismatch: {task['audit_id']}")
    print("Matched 38/38 paper paths and costs.")
    print(f"Prepared {prepare_support()} support banks.")
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for scenario in scenarios.values():
            require(scenario["validated_variants"], f"No inputs for {scenario['audit_id']}")
            for variant in scenario["validated_variants"]:
                initial = dict(scenario["initial_state"], drawer=variant["initial_drawer"],
                               white_container=variant["initial_white_container"])
                decision = plan(catalog, registry, initial, scenario)
                best = decision.selected_plan
                require(best is not None and list(best.operator_ids) == variant["operators"]
                        and best.total_cost == variant["cost"], f"Mismatch: {variant['variant_id']}")
                compile_episode_decision(decision, catalog=catalog, edge_registry=registry,
                                         output_path=Path(tmp) / f"{total}.json",
                                         composition_id=f"v29_offline_{total}")
                total += 1
    require(total == 120, "Wrong number of expanded inputs")
    print(f"52 scenarios, {total}/120 inputs planned, compiled and parsed. No robot commands.")


if __name__ == "__main__":
    main()
