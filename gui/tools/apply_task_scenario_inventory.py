#!/usr/bin/env python3
"""Replace snapshot scenarios with a validated task-inventory overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


BASE_FIELDS = {
    "drawer",
    "white_container",
    "blue_block_location",
    "holding",
    "gripper",
    "contact_mode",
    "support_blue_block_location",
    "stack",
}
EXPECTED_STATUS_COUNTS_BY_RELEASE = {
    "a0509_t1_t11_level2_v26_52_task_edges_20260911": {
        "LEVEL_1_START_CERTIFICATION_REQUIRED": 10,
        "LEVEL_2_PHYSICAL_REVALIDATION_REQUIRED": 3,
        "LEVEL_2_RUNTIME_READY": 39,
    },
    "a0509_t1_t11_level2_v27_operator_authorized_t5_start_20260911": {
        "LEVEL_2_OPERATOR_TRIAL_READY": 10,
        "LEVEL_2_PHYSICAL_REVALIDATION_REQUIRED": 3,
        "LEVEL_2_RUNTIME_READY": 39,
    },
    "a0509_t1_t11_level2_v28_t1_open_to_t8_semantic_local_20260912": {
        "LEVEL_2_OPERATOR_TRIAL_READY": 10,
        "LEVEL_2_PHYSICAL_REVALIDATION_REQUIRED": 3,
        "LEVEL_2_RUNTIME_READY": 39,
    },
    "a0509_t1_t11_level2_v29_t10_1_replacement_20260914": {
        "LEVEL_2_OPERATOR_TRIAL_READY": 10,
        "LEVEL_2_PHYSICAL_REVALIDATION_REQUIRED": 8,
        "LEVEL_2_RUNTIME_READY": 34,
    },
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.resolve().read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.resolve().read_bytes()).hexdigest()


def _validate(snapshot: dict[str, Any], inventory: dict[str, Any]) -> None:
    if inventory.get("schema_version") not in {
        "a0509.composact_52_task_release_inventory.v1",
        "a0509.composact_52_task_release_inventory.v2",
    }:
        raise ValueError("unsupported task scenario inventory")
    release_id = str(inventory.get("release_id", ""))
    expected_status_counts = EXPECTED_STATUS_COUNTS_BY_RELEASE.get(release_id)
    if expected_status_counts is None:
        raise ValueError("unsupported task scenario inventory release")
    scenarios = inventory.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != 52:
        raise ValueError("task scenario inventory must contain exactly 52 rows")
    ids = [str(item.get("id", "")) for item in scenarios]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("task scenario IDs must be non-empty and unique")
    schema = snapshot.get("world_state_schema")
    if not isinstance(schema, dict) or set(schema) != BASE_FIELDS:
        raise ValueError("snapshot world-state schema differs")
    status_counts: dict[str, int] = {}
    for item in scenarios:
        initial = item.get("initial_state")
        goal = item.get("goal")
        if not isinstance(initial, dict) or set(initial) != BASE_FIELDS:
            raise ValueError(f"scenario initial state differs: {item.get('id')}")
        if not isinstance(goal, dict) or not set(goal).issubset(BASE_FIELDS):
            raise ValueError(f"scenario goal differs: {item.get('id')}")
        for field, value in initial.items():
            if value not in schema[field]:
                raise ValueError(
                    f"invalid initial value: {item.get('id')} {field}={value}"
                )
        for field, value in goal.items():
            if value not in schema[field]:
                raise ValueError(
                    f"invalid goal value: {item.get('id')} {field}={value}"
                )
        if initial["blue_block_location"] in {"black_table", "moving_source"}:
            raise ValueError("black-table/moving-source scenario is out of scope")
        if goal.get("blue_block_location") in {"black_table", "moving_source"}:
            raise ValueError("black-table/moving-source goal is out of scope")
        status = str(item.get("execution_status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
    if status_counts != expected_status_counts:
        raise ValueError(f"task scenario status counts differ: {status_counts}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    args = parser.parse_args()
    snapshot_path = args.snapshot.expanduser().resolve()
    inventory_path = args.inventory.expanduser().resolve()
    snapshot = _load(snapshot_path)
    inventory = _load(inventory_path)
    _validate(snapshot, inventory)
    snapshot["scenarios"] = inventory["scenarios"]
    source = dict(snapshot.get("source_of_truth", {}))
    source["task_scenario_inventory"] = {
        "path": str(inventory_path),
        "sha256": _sha256(inventory_path),
        "release_id": inventory["release_id"],
        "counts": inventory["counts"],
    }
    snapshot["source_of_truth"] = source
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=snapshot_path.parent,
        prefix=f".{snapshot_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        json.dump(snapshot, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temp_path, snapshot_path)
    print(
        "A0509_TASK_SCENARIOS_APPLIED "
        f"scenarios=52 snapshot={snapshot_path} inventory={inventory_path}"
    )


if __name__ == "__main__":
    main()
