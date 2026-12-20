#!/usr/bin/env python3
"""Build T10 semantic-only V3 evidence for the T10_1 replacement.

The recording was resumed with one task string that differs only by a space
before the final period. This wrapper accepts exactly those two recorded
strings as aliases, presents the canonical T10 sentence to the unchanged V3
semantic analyzer, and never modifies the source dataset.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from offline_tools.semantic_segmentation import analyze_a0509_semantic_only_v3 as base


PROJECT = Path(__file__).resolve().parents[1]
DATASET = Path(
    "external/datasets/"
    "a0509_blue_block_t10_1_zyz_positive_b_v1_20260914"
)
CHECKPOINT = Path(
    "external/checkpoints/"
    "act_a0509_blue_block_t10_1_zyz_positive_b_v1_bs32_40k_20260914/"
    "040000/pretrained_model"
)
OUTPUT = PROJECT / "docs/artifacts/t10_1_semantic_only_graph_v3_2026-09-14"
CANONICAL_DESCRIPTION = (
    "Pick up the blue block from the black table and place it on the left floor."
)
RECORDED_DESCRIPTIONS = (
    CANONICAL_DESCRIPTION,
    "Pick up the blue block from the black table and place it on the left floor .",
)


def _write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase-points", type=int, default=101)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"refusing to overwrite semantic artifact: {output}")
    if args.phase_points != 101:
        raise ValueError("active catalog requires exactly 101 semantic phase points")

    spec = dataclasses.replace(
        base._t10_spec(),
        dataset_root=DATASET,
        dataset_repo_id="local/a0509_blue_block_t10_1_zyz_positive_b_v1_20260914",
        associated_model_path=CHECKPOINT,
        task_description=CANONICAL_DESCRIPTION,
    )
    original_loader = base.load_lerobot_trajectories
    observed: list[str] = []

    def alias_checked_loader(root: Path, label: str):
        trajectories, info = original_loader(root, label)
        observed.extend(str(item) for item in info.get("task_descriptions", ()))
        if tuple(observed) != RECORDED_DESCRIPTIONS:
            raise ValueError(
                "T10_1 recorded TASK_DESCRIPTION aliases differ: "
                f"{tuple(observed)!r}"
            )
        canonical_info = dict(info)
        canonical_info["task_descriptions"] = [CANONICAL_DESCRIPTION]
        return trajectories, canonical_info

    base.load_lerobot_trajectories = alias_checked_loader
    try:
        manifest = base.analyze_task(spec, output, args.phase_points)
    finally:
        base.load_lerobot_trajectories = original_loader

    alias_audit = {
        "schema_version": "a0509.t10_1_task_description_alias_audit.v1",
        "canonical_description": CANONICAL_DESCRIPTION,
        "recorded_descriptions": observed,
        "accepted_aliases": [RECORDED_DESCRIPTIONS[1]],
        "alias_difference": "whitespace_before_terminal_period_only",
        "source_dataset_modified": False,
        "semantic_algorithm": (
            "offline_tools.semantic_segmentation."
            "analyze_a0509_semantic_only_v3.analyze_task"
        ),
        "task_id_preserved": manifest["task_id"],
        "segment_ids": [segment.segment_id for segment in spec.segments],
    }
    _write(output / "task_description_alias_audit.json", alias_audit)
    base._checksums(output)
    print(
        "T10_1_SEMANTIC_READY "
        f"episodes={manifest['episode_count']} segments={len(manifest['segments'])} "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
