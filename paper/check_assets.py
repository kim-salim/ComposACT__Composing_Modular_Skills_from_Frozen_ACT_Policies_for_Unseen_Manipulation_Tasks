"""Check external datasets and frozen checkpoints against the v29 policy ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_files(folder, checks):
    for name, expected in checks.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if digest(path) != expected:
            raise ValueError(f"Content differs from the frozen policy set: {path}")


def verify(datasets, checkpoints):
    ledger = json.loads((ROOT / "paper/policies.json").read_bytes())
    for pid, policy in ledger.items():
        data = next((root / policy["dataset"] for root in datasets
                     if (root / policy["dataset"]).is_dir()), None)
        if data is None:
            raise FileNotFoundError(f"{pid}: expected dataset {policy['dataset']}")
        model = checkpoints / policy["model"] / f"{policy['training_steps']:06d}" / "pretrained_model"
        if (model / "DEPRECATED_DO_NOT_RUN.json").exists():
            raise ValueError(f"{pid}: deprecated model in {model}")
        check_files(model, policy["experiment_sha256"])
        check_files(model, policy["additional_checkpoint_sha256"])
        check_files(data, policy["dataset_sha256"])
        chunks = {p.relative_to(data).as_posix() for p in data.glob("data/chunk-*/file-*.parquet")}
        expected = {p for p in policy["dataset_sha256"] if p.startswith("data/")}
        if chunks != expected:
            raise ValueError(f"{pid}: unexpected set of trajectory chunks")
        training = json.loads((model / "train_config.json").read_bytes())
        if (Path(training["dataset"]["root"]).name != data.name
                or training["steps"] != policy["training_steps"]):
            raise ValueError(f"{pid}: training dataset or checkpoint step mismatch")
        print(f"{pid:>3}  {policy['training_steps']:>5}  {data.name}  OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, action="append",
                        help="Dataset parent directory. Repeat for multiple storage roots.")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "external/checkpoints")
    args = parser.parse_args()
    verify(args.datasets or [ROOT / "external/datasets"], args.checkpoints)
