#!/usr/bin/env python3
"""Plan and compile every GUI scenario without enabling robot motion."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GUI_ROOT = REPOSITORY_ROOT / "gui"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))


def _write(path: Path, value: Any, *, force: bool) -> None:
    output = path.expanduser().resolve()
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite GUI audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_server(gui_root: Path, runs_root: Path, catalog: Path, registry: Path) -> Any:
    os.environ["A0509_WEB_RUNS_ROOT"] = str(runs_root)
    os.environ["A0509_OPERATOR_CATALOG"] = str(catalog)
    os.environ["A0509_EDGE_REGISTRY"] = str(registry)
    os.environ.setdefault(
        "A0509_BRIDGE_TRANSITION_PROFILE_ID", "v20_endpoint_consensus_realign"
    )
    name = "a0509_semantic_dijkstra_control_server_scenario_audit"
    spec = importlib.util.spec_from_file_location(name, gui_root / "server.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load GUI server module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui-root", type=Path, default=DEFAULT_GUI_ROOT)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    gui_root = args.gui_root.expanduser().resolve()
    catalog = args.catalog.expanduser().resolve()
    registry = args.registry.expanduser().resolve()
    snapshot_path = args.snapshot.expanduser().resolve()
    runs_root = Path(tempfile.mkdtemp(prefix="a0509_gui_scenario_compile_audit_"))
    server = _load_server(gui_root, runs_root, catalog, registry)
    app = server.ControlApplication(motion_enabled=False)
    snapshot = _load(snapshot_path)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for scenario in snapshot["scenarios"]:
        scenario_id = str(scenario["id"])
        payload = {
            "initial_state": dict(scenario["initial_state"]),
            "goal": dict(scenario["goal"]),
            "enabled_operator_ids": scenario.get("enabled_operators"),
            "policy_switch_penalty": 0.25,
            "same_policy_continuation_penalty": 0.0,
            "final_inference_steps": 1800,
            "max_plans": 3,
            "bridge_admission_mode": "flexible_level2",
            "allow_intermediate_release": False,
        }
        try:
            result = app.plan(payload)
            selected = result.get("selected_plan")
            if not isinstance(selected, dict):
                raise RuntimeError("planner returned no selected plan")
            execution = dict(result["execution"])
            records.append(
                {
                    "scenario_id": scenario_id,
                    "operators": list(selected["operators"]),
                    "policy_sequence": list(selected["policy_sequence"]),
                    "execution_kind": execution["kind"],
                    "runtime_compilable": bool(execution["runtime_compilable"]),
                    "blockers": list(execution["blockers"]),
                    "multi_stage_plan_path": result.get("multi_stage_plan_path"),
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "scenario_id": scenario_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    report = {
        "schema_version": "a0509.gui_scenario_compile_audit.v1",
        "catalog": str(catalog),
        "registry": str(registry),
        "snapshot": str(snapshot_path),
        "scenario_count": len(snapshot["scenarios"]),
        "plan_found_count": len(records),
        "runtime_compilable_count": sum(
            bool(item["runtime_compilable"]) for item in records
        ),
        "planning_only_count": sum(
            not bool(item["runtime_compilable"]) for item in records
        ),
        "scenarios": records,
        "failures": failures,
        "motion_enabled": False,
        "robot_commands_published": 0,
        "physical_validation_performed": False,
    }
    _write(args.output, report, force=args.force)
    print(
        "GUI_SCENARIO_COMPILE_AUDIT_COMPLETE "
        f"plans={len(records)}/{len(snapshot['scenarios'])} "
        f"runtime={report['runtime_compilable_count']} "
        f"planning_only={report['planning_only_count']} failures={len(failures)} "
        f"output={args.output.expanduser().resolve()} robot_commands_published=0"
    )
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
