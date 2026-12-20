#!/usr/bin/env python3
"""Extract deterministic replacement-edge witnesses from a full compile audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))


def _write(path: Path, value: Any, *, force: bool) -> None:
    output = path.expanduser().resolve()
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parse_edge(value: str) -> tuple[str, str]:
    parts = value.split("->", 1)
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise argparse.ArgumentTypeError("edge must be SOURCE->SUCCESSOR")
    return parts[0].strip(), parts[1].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--compile-audit", type=Path, required=True)
    parser.add_argument("--edge", type=_parse_edge, action="append", required=True)
    parser.add_argument("--forbidden-checkpoint", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    catalog = _load(args.catalog)
    registry = _load(args.registry)
    compile_audit = _load(args.compile_audit)
    registry_by_key = {
        (str(item["source_operator"]), str(item["successor_operator"])): item
        for item in registry["edges"]
    }
    compiled_by_key = {
        (str(item["source_operator"]), str(item["successor_operator"])): item
        for item in compile_audit["edges"]
    }
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for source, successor in args.edge:
        key = (source, successor)
        try:
            edge = registry_by_key[key]
            compiled = compiled_by_key[key]
            if edge.get("admission_status") != "flexible_verified":
                raise RuntimeError("edge is not flexible_verified")
            policies = list(dict.fromkeys((source.split(".", 1)[0], successor.split(".", 1)[0])))
            checkpoints = {
                task_id: str(catalog["tasks"][task_id]["checkpoint"])
                for task_id in policies
            }
            for checkpoint in checkpoints.values():
                path = Path(checkpoint)
                if not (path / "model.safetensors").is_file():
                    raise FileNotFoundError(f"checkpoint missing: {path}")
                if (path / "DEPRECATED_DO_NOT_RUN.json").exists():
                    raise RuntimeError(f"active checkpoint is deprecated: {path}")
            records.append(
                {
                    "case": f"{source}__to__{successor}",
                    "source_operator": source,
                    "successor_operator": successor,
                    "policy_sequence": policies,
                    "policy_checkpoints": checkpoints,
                    "source_reference_mode": compiled.get("source_reference_mode"),
                    "runtime_command_profile_id": compile_audit.get(
                        "runtime_command_profile_id"
                    ),
                    "runtime_compilable": True,
                    "evidence": "full_verified_edge_multi_v2_compile_audit",
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "source_operator": source,
                    "successor_operator": successor,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    active_text = json.dumps({"catalog": catalog, "registry": registry}, sort_keys=True)
    forbidden_hits = [value for value in args.forbidden_checkpoint if value in active_text]
    report = {
        "schema_version": "a0509.positive_b_representative_compile_evidence.v1",
        "catalog": str(args.catalog.expanduser().resolve()),
        "registry": str(args.registry.expanduser().resolve()),
        "compile_audit": str(args.compile_audit.expanduser().resolve()),
        "cases": records,
        "failures": failures,
        "forbidden_checkpoint_hits": forbidden_hits,
        "old_checkpoint_referenced": bool(forbidden_hits),
        "all_cases_runtime_compilable": (
            len(records) == len(args.edge) and not failures and not forbidden_hits
        ),
        "robot_commands_published": 0,
        "motion_enabled": False,
        "physical_validation_performed": False,
    }
    _write(args.output, report, force=args.force)
    print(
        "REPLACEMENT_EDGE_COMPILE_EVIDENCE_COMPLETE "
        f"passed={len(records)}/{len(args.edge)} failures={len(failures)} "
        f"forbidden_hits={len(forbidden_hits)} output={args.output.expanduser().resolve()}"
    )
    if not report["all_cases_runtime_compilable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
