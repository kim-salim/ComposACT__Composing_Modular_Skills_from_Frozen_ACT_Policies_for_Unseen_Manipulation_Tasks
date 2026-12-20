#!/usr/bin/env python3
"""Prepare a fail-closed positive-B policy replacement release.

Only dataset/checkpoint bindings are changed. Existing edge artifacts are
rebased to the new release root, and every edge touching a replaced policy is
demoted until the common semantic-local and frozen-successor revalidation
pipeline supplies fresh evidence. No ROS node or robot command is created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    REPOSITORY_ROOT
    / "config/interior_policy/a0509_positive_b_v23_t7_t8_replacement.json"
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _resolve(value: str, *, base: Path = REPOSITORY_ROOT) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _task(operator_id: str) -> str:
    return operator_id.split(".", 1)[0]


def _relative_artifact(value: object, source_root: Path, output_root: Path) -> object:
    if not isinstance(value, str) or not value.strip():
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = source_root / path
    return os.path.relpath(path.resolve(), start=output_root.resolve())


def _validate_replacement(task_id: str, item: Mapping[str, Any]) -> dict[str, Any]:
    dataset = _resolve(str(item["dataset_root"]))
    checkpoint = _resolve(str(item["checkpoint"]))
    provenance_path = dataset / "meta/a0509_zyz_canonicalization.json"
    model_path = checkpoint / "model.safetensors"
    for path in (dataset, checkpoint, provenance_path, model_path):
        if not path.exists():
            raise FileNotFoundError(f"replacement asset missing for {task_id}: {path}")
    if (checkpoint / "DEPRECATED_DO_NOT_RUN.json").exists():
        raise RuntimeError(f"replacement checkpoint is deprecated for {task_id}")
    if _sha256(model_path) != str(item["model_sha256"]):
        raise RuntimeError(f"checkpoint hash mismatch for {task_id}")
    if _sha256(provenance_path) != str(item["canonicalization_sha256"]):
        raise RuntimeError(f"canonicalization provenance hash mismatch for {task_id}")
    for relative, expected in dict(item["dataset_parquet_sha256"]).items():
        path = dataset / relative
        if not path.is_file() or _sha256(path) != str(expected):
            raise RuntimeError(f"dataset parquet hash mismatch for {task_id}: {relative}")
    provenance = _load(provenance_path)
    validation = dict(provenance.get("validation", {}))
    errors = [
        float(value.get("max_quaternion_error_deg", 1.0))
        for value in provenance.get("transform_report", {}).get("features", {}).values()
    ]
    if provenance.get("transform_id") != "a0509_doosan_zyz_positive_b_quaternion_v1":
        raise RuntimeError(f"unexpected transform for {task_id}")
    if validation.get("all_output_b_nonnegative") is not True:
        raise RuntimeError(f"positive-B validation missing for {task_id}")
    if not errors or max(errors) > 0.001:
        raise RuntimeError(f"quaternion preservation failed for {task_id}")
    return {
        "dataset_root": str(dataset),
        "checkpoint": str(checkpoint),
        "model_sha256": str(item["model_sha256"]),
        "canonicalization_provenance": str(provenance_path),
        "canonicalization_sha256": str(item["canonicalization_sha256"]),
        "maximum_quaternion_error_deg": max(errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    manifest = _load(manifest_path)
    if manifest.get("schema_version") != "a0509.positive_b_policy_replacement_manifest.v1":
        raise ValueError("unsupported replacement manifest")
    source_catalog_path = _resolve(str(manifest["source_catalog"]))
    source_registry_path = _resolve(str(manifest["source_registry"]))
    output_catalog_path = _resolve(str(manifest["output_catalog"]))
    output_root = _resolve(str(manifest["output_root"]))
    base_path = output_root / str(manifest["revalidation_base_name"])
    for path in (output_catalog_path, base_path):
        if path.exists() and not args.force:
            raise FileExistsError(f"refusing to overwrite prepared release: {path}")

    replacements = dict(manifest["replacements"])
    validated = {
        task_id: _validate_replacement(task_id, item)
        for task_id, item in sorted(replacements.items())
    }
    catalog = _load(source_catalog_path)
    for task_id, item in validated.items():
        if task_id not in catalog.get("tasks", {}):
            raise KeyError(f"replacement task absent from catalog: {task_id}")
        catalog["tasks"][task_id]["dataset_root"] = item["dataset_root"]
        catalog["tasks"][task_id]["checkpoint"] = item["checkpoint"]
        for field in (
            "semantic_artifact",
            "phase_support_artifact",
            "task_description_aliases",
        ):
            if field in replacements[task_id]:
                catalog["tasks"][task_id][field] = replacements[task_id][field]
    catalog["catalog_id"] = str(manifest["output_catalog_id"])
    _write(output_catalog_path, catalog)

    registry = _load(source_registry_path)
    affected: list[dict[str, Any]] = []
    replacement_tasks = set(replacements)
    for edge in registry["edges"]:
        for field in ("handoff_manifest", "policy_shadow"):
            edge[field] = _relative_artifact(
                edge.get(field), source_registry_path.parent, output_root
            )
        source = str(edge["source_operator"])
        successor = str(edge["successor_operator"])
        touched = {_task(source), _task(successor)} & replacement_tasks
        if not touched:
            continue
        affected.append(
            {
                "source_operator": source,
                "successor_operator": successor,
                "replacement_tasks": sorted(touched),
                "previous_admission_status": edge.get("admission_status"),
                "previous_validation_method": edge.get("validation_method"),
            }
        )
        evidence = dict(edge.get("evidence", {}))
        evidence.update(
            {
                "policy_replacement_revalidation": "required",
                "policy_replacement_tasks": sorted(touched),
                "legacy_runtime_evidence_executable": False,
            }
        )
        edge.update(
            {
                "admission_status": "flexible_semantic_candidate",
                "validation_method": "positive_b_policy_replacement_pending_revalidation",
                "policy_shadow": None,
                "uncertainty_penalty": max(float(edge.get("uncertainty_penalty", 0.0)), 1.0),
                "evidence": evidence,
            }
        )

    contract = dict(registry.get("selection_contract", {}))
    contract.update(
        {
            "source_catalog": str(output_catalog_path),
            "policy_replacement_release_id": str(manifest["release_id"]),
            "policy_replacement_scope": sorted(replacement_tasks),
            "policy_replacement_affected_edge_count": len(affected),
            "policy_replacement_fail_closed": True,
            "legacy_policy_evidence_executable": False,
            "regression_registry": str(source_registry_path),
            "robot_commands_published": 0,
            "physical_validation_performed": False,
        }
    )
    registry["composition_id"] = str(manifest["revalidation_base_composition_id"])
    registry["selection_contract"] = contract
    _write(base_path, registry)

    audit = {
        "schema_version": "a0509.positive_b_policy_replacement_prepare.v2",
        "release_id": str(manifest["release_id"]),
        "replacement_manifest": str(manifest_path),
        "replacement_manifest_sha256": _sha256(manifest_path),
        "source_catalog": str(source_catalog_path),
        "source_registry": str(source_registry_path),
        "output_catalog": str(output_catalog_path),
        "output_revalidation_base": str(base_path),
        "replacements": validated,
        "affected_edge_count": len(affected),
        "previous_verified_count": sum(
            item["previous_admission_status"] == "flexible_verified" for item in affected
        ),
        "affected_edges": affected,
        "robot_commands_published": 0,
        "physical_validation_performed": False,
    }
    _write(output_root / "policy_replacement_prepare_audit.json", audit)
    print(
        "POSITIVE_B_REPLACEMENT_PREPARED "
        f"release={manifest['release_id']} affected={len(affected)} "
        f"previous_verified={audit['previous_verified_count']} "
        f"catalog={output_catalog_path} base={base_path}"
    )


if __name__ == "__main__":
    main()
