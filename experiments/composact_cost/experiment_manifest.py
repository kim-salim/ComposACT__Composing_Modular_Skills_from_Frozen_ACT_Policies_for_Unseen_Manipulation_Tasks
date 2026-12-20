"""Build immutable experiment, checkpoint, and representative-trial manifests."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .common import read_json, sha256_file, write_json
from .paths import ACTIVE_PATHS, CATALOG, EXPERIMENT_ROOT, LAUNCHER, PROJECT_ROOT, REGISTRY


REPRESENTATIVE = {
    "v27_52_01_e001": "L1 기본 floor-to-floor; T2→T3 연결",
    "v27_52_17_e045": "L1 support-block/stack 조건; T7→T6 연결",
    "v27_52_41_e059": "L1 닫힌 서랍의 same-policy open/acquire 뒤 T5→T3 연결",
    "v27_52_07_e015": "L2 닫힌 컨테이너를 여는 T1→T2→T1 반복-policy 경로",
    "v27_52_05_e013": "L2 최대 전환수 동률 중 drawer open/deliver/close를 포함한 T4→T2→T4 경로",
}
BASE_ORDER = tuple(REPRESENTATIVE)


def _command(*args: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            list(args), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=20, check=False,
        )
        return {"command": list(args), "returncode": result.returncode, "output": result.stdout.strip()}
    except BaseException as exc:
        return {"command": list(args), "returncode": None, "error": f"{type(exc).__name__}: {exc}"}


def _path_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _checkpoint_records(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for policy_id, spec in sorted(catalog["tasks"].items()):
        checkpoint = Path(spec["checkpoint"])
        record: dict[str, Any] = {
            "policy_id": policy_id,
            "checkpoint": str(checkpoint),
            "dataset_root": spec.get("dataset_root"),
            "task_description": spec.get("task_description"),
        }
        for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            path = checkpoint / name
            if path.is_file():
                record[name] = _path_record(path)
            else:
                record[name] = None
        result.append(record)
    return result


def build_representative(task_manifest: dict[str, Any], output: Path) -> dict[str, Any]:
    by_id = {task["task_id"]: task for task in task_manifest["tasks"]}
    missing = sorted(set(REPRESENTATIVE) - set(by_id))
    if missing:
        raise RuntimeError(f"representative task absent from fixed 38-task scope: {missing}")
    selected = []
    for task_id, reason in REPRESENTATIVE.items():
        task = by_id[task_id]
        selected.append(
            {
                "task_id": task_id,
                "task_number": task["task_number"],
                "audit_id": task["audit_id"],
                "name_ko": task["name_ko"],
                "level": task["level"],
                "policy_switch_count": task["policy_switch_count"],
                "initial_state": task["initial_state"],
                "goal": task["goal"],
                "operator_path": task["operator_path"],
                "policy_sequence": task["policy_sequence"],
                "selection_reason": reason,
                "empirical_history": task.get("empirical_history"),
                "physical_warnings": task.get("physical_warnings", []),
            }
        )
    l2_switch_counts = [task["policy_switch_count"] for task in task_manifest["tasks"] if task["level"] == "L2"]
    trials = []
    for round_index in range(5):
        order = BASE_ORDER[round_index:] + BASE_ORDER[:round_index]
        for position, task_id in enumerate(order, start=1):
            trials.append(
                {
                    "round": round_index + 1,
                    "position_in_round": position,
                    "task_id": task_id,
                    "attempt": 1,
                    "trial_id": f"round{round_index + 1:02d}_{task_id}_attempt01",
                    "planned_status": "attempt_once_even_if_failed",
                }
            )
    record = {
        "schema_version": "a0509.composact.representative_25.v1",
        "selection_basis": "task structure only; no latency sample value is read by this builder",
        "attempt_contract": "5 tasks x 5 rounds = 25 scheduled attempts; failures are retained and never replaced",
        "level_2_max_switch_count": max(l2_switch_counts),
        "level_2_max_tie_count": sum(value == max(l2_switch_counts) for value in l2_switch_counts),
        "max_selection_note": "all eight scoped L2 tasks have two switches; task 05 is a structural tie-break for drawer manipulation",
        "selected_tasks": selected,
        "trial_schedule": trials,
    }
    write_json(output, record)
    return record


def build_environment(task_manifest_path: Path, output: Path, representative_output: Path) -> dict[str, Any]:
    task_manifest = read_json(task_manifest_path)
    catalog = read_json(CATALOG)
    representative = build_representative(task_manifest, representative_output)
    import numpy
    import torch

    versions = {}
    for package in ("lerobot", "numpy", "torch", "safetensors", "transformers", "opencv-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    paths = {name: _path_record(path) for name, path in ACTIVE_PATHS.items() if path.is_file()}
    paths.update(
        {
            name: {"path": str(path.resolve()), "exists": path.exists(), "is_directory": path.is_dir()}
            for name, path in ACTIVE_PATHS.items() if not path.is_file()
        }
    )
    record = {
        "schema_version": "a0509.composact.cost_environment.v1",
        "task_scope": {
            "manifest": _path_record(task_manifest_path),
            "count": len(task_manifest["tasks"]),
            "level_counts": task_manifest["paper_scope_counts"],
            "scope_status": task_manifest["scope_status"],
            "scope_caveat": task_manifest["scope_caveat"],
            "original_whole_task_policies_included": False,
            "task_50_included": False,
        },
        "active_paths": paths,
        "catalog_id": catalog["catalog_id"],
        "registry_sha256": sha256_file(REGISTRY),
        "launcher_sha256": sha256_file(LAUNCHER),
        "production_settings": task_manifest["production_settings"],
        "deployment_contract": {
            "input_state_shape": [13],
            "camera_shapes": {"front": [3, 480, 640], "side": [3, 480, 640], "zed_rgb": [3, 376, 672]},
            "camera_count": 3,
            "action_shape": [7],
            "chunk_size": 100,
            "n_action_steps": 100,
            "n_obs_steps": 1,
            "batch": 1,
            "precision": "float32; use_amp=false",
            "control_hz": 30.0,
            "cpu_affinity": {"ros": [6], "main_camera": [7, 8], "act": [9, 10, 11, 12], "bridge": [13]},
            "bridge_worker": "process, nice=10",
        },
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "process_affinity": sorted(os.sched_getaffinity(0)),
            "versions": versions,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "nvidia_smi": _command("nvidia-smi", "-q"),
            "nvpmodel": _command("nvpmodel", "-q"),
            "jetson_clocks": _command("jetson_clocks", "--show"),
            "lscpu": _command("lscpu", "--json"),
            "uname": _command("uname", "-a"),
        },
        "checkpoints": _checkpoint_records(catalog),
        "representative_25_manifest": str(representative_output.resolve()),
        "representative_task_ids": [value["task_id"] for value in representative["selected_tasks"]],
        "measurement_semantics": {
            "dijkstra": "additional non-neural planning overhead, ms per plan request",
            "online_transition": "additional non-neural transition logic, ms per transition; union of overlapping timed intervals",
            "act_reference": "fresh neural action-chunk forward reference only; never arithmetically added per request to label overall inference latency",
        },
    }
    write_json(output, record)
    return record


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=Path, default=EXPERIMENT_ROOT / "task_manifest_38.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representative-output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_environment(args.task_manifest, args.output, args.representative_output)
    print(json.dumps({"output": str(args.output), "task_count": result["task_scope"]["count"], "representative": result["representative_task_ids"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
