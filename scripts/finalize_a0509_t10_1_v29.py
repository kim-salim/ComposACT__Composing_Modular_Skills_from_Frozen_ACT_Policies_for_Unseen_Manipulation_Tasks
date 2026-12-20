#!/usr/bin/env python3
"""Finalize the command-free T10_1 replacement registry as v29."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Mapping


PROJECT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT / "src/lerobot_robot_doosan_a0509"
QUEST_ROOT = PROJECT / "src/quest_a0509_teleop"
for value in (str(PROJECT), str(PACKAGE_ROOT), str(QUEST_ROOT)):
    if value not in sys.path:
        sys.path.insert(0, value)

from lerobot_robot_doosan_a0509.interior_policy.multi_v2_compiler import (
    EdgeRuntimeRegistry,
    FLEXIBLE_SEMANTIC_CANDIDATE,
    FLEXIBLE_VERIFIED,
)
from lerobot_robot_doosan_a0509.task_c_handoff.models import EpisodeHandoffManifest
from lerobot_robot_doosan_a0509.task_c_handoff.shadow_timing_admission import (
    BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    evaluate_shadow_control_timing,
)


ROOT = (
    PROJECT
    / "docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14"
)
BASE = ROOT / "edge_registry_level2_spatial_v29_semantic_refresh.json"
OUTPUT = ROOT / "edge_registry_level2_spatial_v29.json"
AUDIT = ROOT / "t10_1_replacement_finalize_audit.json"
CATALOG = (
    PROJECT
    / "config/interior_policy/"
    "a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json"
)
ROLLBACK = (
    PROJECT
    / "docs/artifacts/"
    "t1_t11_52_task_level2_v28_t1_t8_semantic_local_2026-09-12/"
    "edge_registry_level2_spatial_v28.json"
)
EDGE_ROOT = ROOT / "edges/t10_deliver_to_left_floor__to__t5_close_drawer"
MANIFEST = EDGE_ROOT / "flexible_reference_manifest.json"
SHADOW = EDGE_ROOT / "flexible_policy_shadow.json"
OVERLAY = EDGE_ROOT / "level2_registry_overlay.json"
SOURCE = "T10.deliver_to_left_floor"
SUCCESSOR = "T5.close_drawer"
KEY = (SOURCE, SUCCESSOR)
COMPOSITION_ID = "a0509_t1_t11_level2_v29_t10_1_replacement_20260914"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.resolve().read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.resolve().open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, value: Mapping[str, Any], *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite v29 artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), start=base.resolve())


def _status_counts(edges: list[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(edge["admission_status"]) for edge in edges).items()))


def _validate_evidence() -> dict[str, Any]:
    manifest = EpisodeHandoffManifest.load(MANIFEST)
    if (
        manifest.source.task != "T10"
        or manifest.source.segment != "S2"
        or abs(float(manifest.source.phase) - 1.0) > 1.0e-12
        or manifest.successor.task != "T5"
        or manifest.successor.segment != "S5"
        or abs(float(manifest.successor.phase)) > 1.0e-12
    ):
        raise RuntimeError("T10_1 exact-exit/T5 exact-entry identity differs")
    if (
        manifest.source.semantic.gripper_state != "open"
        or manifest.source.semantic.held_object != "none"
        or manifest.successor.semantic.gripper_state != "open"
        or manifest.successor.semantic.held_object != "none"
    ):
        raise RuntimeError("special edge semantic state differs")
    if manifest.semantic_local_total_length_mm is None:
        raise RuntimeError("special edge A+Bridge+B objective is missing")

    shadow = _load(SHADOW)
    prefix = shadow.get("prefix_admission")
    timing = evaluate_shadow_control_timing(
        shadow.get("control_timing"),
        profile_id=BOUNDED_SHADOW_TIMING_ADMISSION_PROFILE_ID,
    )
    if not (
        shadow.get("schema_version") == "a0509.task_c_handoff_v2_policy_shadow.v1"
        and shadow.get("handoff_id") == manifest.handoff_id
        and shadow.get("terminal_state") == "RUN_B"
        and shadow.get("takeover_success") is True
        and shadow.get("fallback_required") is False
        and shadow.get("robot_commands_published") == 0
        and shadow.get("live_enabled") is False
        and shadow.get("mux_selected") is False
        and isinstance(prefix, Mapping)
        and prefix.get("valid") is True
        and timing.valid
    ):
        raise RuntimeError("T10_1 to T5 command-free shadow did not pass")

    overlay = _load(OVERLAY)
    overlay_edges = list(overlay.get("edges", ()))
    if len(overlay_edges) != 1:
        raise RuntimeError("special edge overlay count differs")
    overlay_edge = dict(overlay_edges[0])
    if (
        overlay_edge.get("source_operator"),
        overlay_edge.get("successor_operator"),
    ) != KEY:
        raise RuntimeError("special edge overlay identity differs")
    return {
        "manifest": manifest,
        "shadow": shadow,
        "timing": timing.to_record(),
        "overlay_edge": overlay_edge,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for path in (BASE, CATALOG, ROLLBACK, MANIFEST, SHADOW, OVERLAY):
        if not path.is_file():
            raise FileNotFoundError(path)

    validated = _validate_evidence()
    base = _load(BASE)
    before_edges = copy.deepcopy(base["edges"])
    edges = copy.deepcopy(before_edges)
    matches = [
        edge
        for edge in edges
        if (edge["source_operator"], edge["successor_operator"]) == KEY
    ]
    if len(matches) != 1:
        raise RuntimeError("special edge is not unique")
    target = matches[0]
    if target.get("admission_status") != FLEXIBLE_SEMANTIC_CANDIDATE:
        raise RuntimeError("special edge is not fail-closed before finalization")

    manifest = validated["manifest"]
    overlay_edge = validated["overlay_edge"]
    evidence = dict(target.get("evidence", {}))
    evidence.update(dict(overlay_edge.get("evidence", {})))
    evidence.update(
        {
            "policy_replacement_revalidation": "passed_command_free",
            "legacy_runtime_evidence_executable": False,
            "command_safe": True,
            "fresh_successor_shadow_pass": True,
            "crossfade_pass": True,
            "mandatory_source_semantic_exit_preserved": True,
            "source_reference_mode": "exact_semantic_exit",
            "successor_reference_domain": "exact_operator_entry",
            "semantic_local_refresh": "promoted_exact_semantic_exit_t10_1",
            "semantic_local_objective": (
                "source_semantic_prefix+Bridge+successor_semantic_suffix"
            ),
            "semantic_local_components_mm": {
                "source_prefix_mm": manifest.semantic_local_source_prefix_mm,
                "bridge_length_mm": manifest.semantic_local_bridge_length_mm,
                "successor_suffix_mm": manifest.semantic_local_successor_suffix_mm,
                "total_length_mm": manifest.semantic_local_total_length_mm,
            },
            "shadow_timing_admission": validated["timing"],
            "physical_trials": 0,
            "physical_validation_performed": False,
            "robot_commands_published": 0,
        }
    )
    target.update(
        {
            "handoff_manifest": _relative(MANIFEST, ROOT),
            "policy_shadow": _relative(SHADOW, ROOT),
            "admission_status": FLEXIBLE_VERIFIED,
            "validation_method": str(overlay_edge["validation_method"]),
            "uncertainty_penalty": 0.0,
            "evidence": evidence,
        }
    )

    refresh_by_key = {
        (edge["source_operator"], edge["successor_operator"]): edge
        for edge in before_edges
    }
    rollback_value = _load(ROLLBACK)
    rollback_by_key = {
        (edge["source_operator"], edge["successor_operator"]): edge
        for edge in rollback_value["edges"]
    }
    if set(rollback_by_key) != set(refresh_by_key):
        raise RuntimeError("v28/v29 registry edge keys differ")

    # The generic refresh annotates every reviewed edge. Restore all non-T10
    # records byte-for-byte from v28, changing only relative artifact paths.
    for index, edge in enumerate(edges):
        edge_key = (edge["source_operator"], edge["successor_operator"])
        if any(operator.startswith("T10.") for operator in edge_key):
            continue
        inherited = copy.deepcopy(rollback_by_key[edge_key])
        for field in ("handoff_manifest", "policy_shadow"):
            raw = inherited.get(field)
            if raw:
                artifact = Path(str(raw)).expanduser()
                if not artifact.is_absolute():
                    artifact = ROLLBACK.parent / artifact
                inherited[field] = _relative(artifact, ROOT)
        edges[index] = inherited

    after_by_key = {
        (edge["source_operator"], edge["successor_operator"]): edge for edge in edges
    }
    changed_from_refresh = [
        key for key in refresh_by_key if refresh_by_key[key] != after_by_key[key]
    ]

    def resolved_record(edge: Mapping[str, Any], registry_root: Path) -> dict[str, Any]:
        value = copy.deepcopy(edge)
        for field in ("handoff_manifest", "policy_shadow"):
            raw = value.get(field)
            if raw:
                artifact = Path(str(raw)).expanduser()
                if not artifact.is_absolute():
                    artifact = registry_root / artifact
                value[field] = str(artifact.resolve())
        return value

    changed_from_rollback = [
        key
        for key in rollback_by_key
        if resolved_record(rollback_by_key[key], ROLLBACK.parent)
        != resolved_record(after_by_key[key], ROOT)
    ]
    unrelated_changed = [
        key
        for key in changed_from_rollback
        if not any(operator.startswith("T10.") for operator in key)
    ]
    if unrelated_changed:
        raise RuntimeError(f"non-T10 edge changed from v28: {unrelated_changed}")
    if not 21 <= len(changed_from_rollback) <= 34 or KEY not in changed_from_rollback:
        raise RuntimeError(
            f"unexpected T10 replacement scope: {changed_from_rollback}"
        )
    after_counts = _status_counts(edges)
    if after_counts != {
        FLEXIBLE_SEMANTIC_CANDIDATE: 46,
        FLEXIBLE_VERIFIED: 183,
    }:
        raise RuntimeError(f"unexpected final v29 status counts: {after_counts}")

    contract = dict(base.get("selection_contract", {}))
    contract.update(
        {
            "source_catalog": str(CATALOG.resolve()),
            "source_catalog_sha256": _sha256(CATALOG),
            "policy_replacement_release_id": (
                "a0509_v29_t10_1_zyz_positive_b_replacement_20260914"
            ),
            "policy_replacement_scope": ["T10"],
            "policy_replacement_offline_revalidated_edge_count": 21,
            "policy_replacement_physical_revalidation_required": True,
            "legacy_policy_evidence_executable": False,
            "drawer_to_left_floor_exact_entry_selection": {
                "source_operator": SOURCE,
                "successor_operator": SUCCESSOR,
                "source_phase": 1.0,
                "successor_phase": 0.0,
                "selected_rank": 0,
                "total_length_mm": manifest.semantic_local_total_length_mm,
                "runtime_successor_phase_gate": False,
            },
            "regression_registry": str(ROLLBACK.resolve()),
            "regression_registry_sha256": _sha256(ROLLBACK),
            "regression_ready": True,
            "robot_commands_published": 0,
            "physical_validation_performed": False,
        }
    )
    result = {
        **base,
        "composition_id": COMPOSITION_ID,
        "selection_contract": contract,
        "edges": edges,
    }
    _write(OUTPUT, result, force=args.force)
    loaded = EdgeRuntimeRegistry.load(OUTPUT)
    if len(loaded.edges) != 229:
        raise RuntimeError("EdgeRuntimeRegistry reload count differs")

    audit = {
        "schema_version": "a0509.t10_1_v29_finalize_audit.v1",
        "base_registry": str(BASE.resolve()),
        "base_registry_sha256": _sha256(BASE),
        "output_registry": str(OUTPUT.resolve()),
        "output_registry_sha256": _sha256(OUTPUT),
        "catalog": str(CATALOG.resolve()),
        "catalog_sha256": _sha256(CATALOG),
        "rollback_registry": str(ROLLBACK.resolve()),
        "rollback_registry_sha256": _sha256(ROLLBACK),
        "changed_edge_count_from_v28": len(changed_from_rollback),
        "changed_edges_from_v28": [list(key) for key in changed_from_rollback],
        "unrelated_edge_changes_from_v28": [list(key) for key in unrelated_changed],
        "changed_edge_count_from_semantic_refresh": len(changed_from_refresh),
        "special_edge_changed_from_semantic_refresh": KEY in changed_from_refresh,
        "rollback_status_counts": _status_counts(rollback_value["edges"]),
        "before_status_counts": _status_counts(before_edges),
        "after_status_counts": after_counts,
        "special_edge": {
            "source_operator": SOURCE,
            "successor_operator": SUCCESSOR,
            "handoff_id": manifest.handoff_id,
            "source_segment": manifest.source.segment,
            "source_phase": manifest.source.phase,
            "successor_segment": manifest.successor.segment,
            "successor_phase": manifest.successor.phase,
            "semantic_local_total_length_mm": manifest.semantic_local_total_length_mm,
            "shadow_timing_admission": validated["timing"],
        },
        "operator_ids_changed": False,
        "dijkstra_operator_cost_changed": False,
        "runtime_safety_changed": False,
        "robot_commands_published": 0,
        "physical_validation_performed": False,
    }
    _write(AUDIT, audit, force=args.force)
    print(
        "T10_1_V29_REGISTRY_READY "
        f"verified={after_counts[FLEXIBLE_VERIFIED]} "
        f"candidates={after_counts[FLEXIBLE_SEMANTIC_CANDIDATE]} "
        f"output={OUTPUT} robot_commands_published=0"
    )


if __name__ == "__main__":
    main()
