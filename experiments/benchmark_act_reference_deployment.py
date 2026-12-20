#!/usr/bin/env python3
"""ACT reference CLI that requires the production inference CPU affinity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from composact_cost.act_benchmark import run_session
from composact_cost.common import write_json
from composact_cost.paths import T2_CHECKPOINT, T2_DATASET


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    expected = {9, 10, 11, 12}
    actual = set(os.sched_getaffinity(0))
    if actual != expected:
        raise RuntimeError(f"ACT benchmark affinity {sorted(actual)} != deployment {sorted(expected)}")
    metadata = run_session(
        output_dir=args.output_dir, session=args.session, seed=args.seed,
        checkpoint=T2_CHECKPOINT, dataset_root=T2_DATASET,
        repo_id="a0509_blue_block_t2_table", warmup=args.warmup,
        samples=args.samples, device="cuda",
    )
    metadata["actual_process_affinity"] = sorted(actual)
    metadata["deployment_affinity_match"] = True
    metadata["clock_power_monitor"] = str((args.output_dir / "tegrastats.log").resolve())
    write_json(args.output_dir / f"act_reference_session_{args.session}.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
