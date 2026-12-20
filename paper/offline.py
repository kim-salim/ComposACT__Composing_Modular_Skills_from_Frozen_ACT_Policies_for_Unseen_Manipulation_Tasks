"""Load the audited v29 operator metadata and reconstruct its support banks.

Only the paper examples use the metadata reader. The deployment loader retains
its independent check of the original datasets and policy files.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src/lerobot_robot_doosan_a0509", ROOT / "src/quest_a0509_teleop"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lerobot_robot_doosan_a0509.interior_policy.catalog import (
    TaskArtifactAudit,
    _assemble_catalog,
)
from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import EdgeRuntimeRegistry

CATALOG = ROOT / "config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json"
RELEASE = ROOT / "docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14"
REGISTRY = RELEASE / "edge_registry_level2_spatial_v29.json"
INVENTORY = RELEASE / "task_inventory_52_v29.json"
PAPER_TASKS = ROOT / "experiments/task_manifest_38.json"
SUPPORT = ROOT / "paper/support"


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_planning_catalog():
    """Use recorded task audits from the full dataset validation for CPU replay."""
    audits = read(ROOT / "paper/task_audit.json")

    def read_export(task_id, value, *, repo_root):
        record = dict(audits[task_id])
        for name in ("dataset_root", "checkpoint", "phase_support_artifact", "semantic_artifact"):
            require(record[name] == value[name], f"{task_id}: inconsistent {name}")
            record[name] = str(repo_root / record[name])
        for name in ("event_grammar", "action_shape", "semantic_segments"):
            record[name] = tuple(record[name])
        record["input_contract"] = {k: tuple(v) for k, v in record["input_contract"].items()}
        task = TaskArtifactAudit(**record)
        graph_path = Path(task.semantic_artifact)
        phases = Path(task.phase_support_artifact)
        for line in (graph_path.parent / "checksums.sha256").read_text().splitlines():
            expected, name = line.split()
            require(sha256(graph_path.parent / name) == expected, f"{task_id}: {name} changed")
        graph = read(graph_path)
        require(graph["episode_count"] == value["expected_episode_count"] == task.episode_count,
                f"{task_id}: episode counts differ")
        with np.load(phases, allow_pickle=False) as archive:
            arrays = dict(archive)
        for seg in task.semantic_segments:
            require(arrays[f"{seg}_episode_xyz_mm"].shape == (task.episode_count, 101, 3),
                    f"{task_id}: unexpected phase support for {seg}")
        return task, graph, arrays

    return _assemble_catalog(repository_root=ROOT, config_path=CATALOG,
                             audit_raw_frames=False, read_task=read_export)


def prepare_support():
    """Rebuild the original JSON layout with shared episode arrays. Never replace edits."""
    index = read(SUPPORT / "index.json")
    cache = {}
    for name, entry in index.items():
        output = (ROOT / name).resolve()
        require(output.is_relative_to(ROOT / "docs/artifacts") and output.name.endswith("_bank.json"),
                f"Invalid support file {name}")
        digest = entry.pop("episodes_sha256")
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                f"Invalid episode hash for {name}")
        if digest not in cache:
            blob = gzip.decompress((SUPPORT / "episodes" / (digest + ".json.gz")).read_bytes())
            require(hashlib.sha256(blob).hexdigest() == digest, f"Damaged episode data for {name}")
            cache[digest] = blob
        header = json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode()
        content = header[:-1] + b',"episodes":' + cache[digest] + b"}\n"
        if output.exists():
            require(output.read_bytes() == content, f"Refusing to overwrite a changed bank: {name}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            handle.write(content)
    return len(index)


if __name__ == "__main__":
    print(f"Prepared {prepare_support()} support banks.")
