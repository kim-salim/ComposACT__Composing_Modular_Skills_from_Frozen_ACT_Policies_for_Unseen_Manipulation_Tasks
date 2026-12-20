#!/usr/bin/env python3
"""Atomically set metadata read by the next Multi-V2 runtime process."""

from __future__ import annotations

import argparse
from pathlib import Path

from composact_cost.common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-file", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--trial-id")
    args = parser.parse_args()
    trial_id = args.trial_id or f"round{args.round:02d}_{args.task_id}_attempt{args.attempt:02d}"
    write_json(
        args.context_file,
        {
            "schema_version": "a0509.composact.live_trial_context.v1",
            "task_id": args.task_id,
            "round": args.round,
            "attempt": args.attempt,
            "trial_id": trial_id,
        },
    )
    print(trial_id)


if __name__ == "__main__":
    main()
