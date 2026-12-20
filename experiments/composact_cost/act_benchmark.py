"""Command-free fresh ACT chunk reference benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from .common import sha256_file, write_csv, write_json
from .paths import EXPERIMENT_ROOT, PROJECT_ROOT, T2_CHECKPOINT, T2_DATASET, add_project_import_paths


OBSERVATIONS = ((0, 150), (7, 300), (15, 450), (23, 600), (30, 750))
FIELDS = (
    "schema_version", "session", "seed", "sample_index", "warmup",
    "episode", "frame", "global_index", "dataset_timestamp_s",
    "start_ns", "end_ns", "latency_ns", "latency_ms", "cuda_event_ms",
    "status", "error", "output_shape", "output_dtype", "output_device",
    "fresh_chunk", "batch_size", "chunk_steps", "action_dim",
)


def _load_inputs(dataset_root: Path, repo_id: str) -> tuple[list[Any], list[dict[str, Any]]]:
    from offline_tools.task_c_bridge_v0.lerobot_act_backend import load_recorded_observation

    observations = []
    provenance = []
    for episode, frame in OBSERVATIONS:
        item = load_recorded_observation(
            dataset_root,
            episode=episode,
            frame=frame,
            repo_id=repo_id,
        )
        observations.append(item)
        provenance.append(
            {
                "episode": item.episode,
                "frame": item.frame,
                "global_index": item.global_index,
                "timestamp_s": item.timestamp_s,
                "input_shapes": {key: list(value.shape) for key, value in item.policy_input.items()},
            }
        )
    return observations, provenance


def run_session(
    *,
    output_dir: Path,
    session: int,
    seed: int,
    checkpoint: Path,
    dataset_root: Path,
    repo_id: str,
    warmup: int,
    samples: int,
    device: str,
) -> dict[str, Any]:
    add_project_import_paths()
    import numpy as np
    import torch
    from offline_tools.task_c_bridge_v0.lerobot_act_backend import LeRobotACTBackend

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the deployment-reference ACT benchmark")

    recorded, input_provenance = _load_inputs(dataset_root, repo_id)
    backend = LeRobotACTBackend(checkpoint, device=device)
    prepared = []
    for item in recorded:
        raw = backend._validate_raw_observation(item.policy_input)
        batch = backend.preprocessor(raw)
        if tuple(batch["observation.state"].shape) != (1, 13):
            raise RuntimeError(f"unexpected preprocessed state shape: {batch['observation.state'].shape}")
        prepared.append(batch)
    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)

    rng = random.Random(seed)
    warm_schedule = [rng.randrange(len(prepared)) for _ in range(warmup)]
    measured_schedule = [rng.randrange(len(prepared)) for _ in range(samples)]
    rows: list[dict[str, Any]] = []

    def one(index: int, sample_index: int, is_warmup: bool) -> None:
        item = recorded[index]
        batch = prepared[index]
        # Reset is intentionally outside the timing boundary. ACT has no cached
        # image feature path; predict_action_chunk executes backbone + transformer.
        backend.policy.reset()
        if backend.device.type == "cuda":
            torch.cuda.synchronize(backend.device)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
        else:
            event_start = event_end = None
        started_ns = time.perf_counter_ns()
        try:
            if event_start is not None:
                event_start.record()
            with torch.inference_mode():
                output = backend.policy.predict_action_chunk(batch)
            if event_end is not None:
                event_end.record()
                torch.cuda.synchronize(backend.device)
            ended_ns = time.perf_counter_ns()
            event_ms = None if event_start is None else float(event_start.elapsed_time(event_end))
            shape = tuple(int(value) for value in output.shape)
            expected = (1, int(backend.config.chunk_size), backend.action_dim)
            if shape != expected or not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(f"invalid fresh chunk shape/values: {shape}, expected {expected}")
            status = "ok"
            error = None
            output_dtype = str(output.dtype)
            output_device = str(output.device)
        except BaseException as exc:
            if backend.device.type == "cuda":
                torch.cuda.synchronize(backend.device)
            ended_ns = time.perf_counter_ns()
            event_ms = None
            shape = None
            output_dtype = None
            output_device = None
            status = "exception"
            error = f"{type(exc).__name__}: {exc}"
        latency_ns = ended_ns - started_ns
        rows.append(
            {
                "schema_version": "a0509.composact.act_reference_sample.v1",
                "session": session,
                "seed": seed,
                "sample_index": sample_index,
                "warmup": is_warmup,
                "episode": item.episode,
                "frame": item.frame,
                "global_index": item.global_index,
                "dataset_timestamp_s": item.timestamp_s,
                "start_ns": started_ns,
                "end_ns": ended_ns,
                "latency_ns": latency_ns,
                "latency_ms": latency_ns / 1e6,
                "cuda_event_ms": event_ms,
                "status": status,
                "error": error,
                "output_shape": shape,
                "output_dtype": output_dtype,
                "output_device": output_device,
                "fresh_chunk": True,
                "batch_size": 1,
                "chunk_steps": backend.config.chunk_size,
                "action_dim": backend.action_dim,
            }
        )

    for sample_index, input_index in enumerate(warm_schedule):
        one(input_index, sample_index, True)
    for sample_index, input_index in enumerate(measured_schedule):
        one(input_index, sample_index, False)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"act_reference_samples_session_{session}.csv"
    write_csv(csv_path, rows, FIELDS)
    measured = [row for row in rows if not row["warmup"]]
    metadata = {
        "schema_version": "a0509.composact.act_reference_session.v1",
        "session": session,
        "seed": seed,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_config_sha256": sha256_file(checkpoint / "config.json"),
        "checkpoint_model_sha256": sha256_file(checkpoint / "model.safetensors"),
        "dataset_root": str(dataset_root.resolve()),
        "repo_id": repo_id,
        "selected_observations": input_provenance,
        "device": str(backend.device),
        "gpu_name": torch.cuda.get_device_name(backend.device) if backend.device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "precision": "checkpoint/runtime float32; config.use_amp=false",
        "batch_size": 1,
        "state_shape": list(backend.config.robot_state_feature.shape),
        "image_shapes": {key: list(feature.shape) for key, feature in backend.config.image_features.items()},
        "action_shape": list(backend.config.action_feature.shape),
        "chunk_size": int(backend.config.chunk_size),
        "n_action_steps": int(backend.config.n_action_steps),
        "n_obs_steps": int(backend.config.n_obs_steps),
        "parameter_count": sum(int(parameter.numel()) for parameter in backend.policy.parameters()),
        "warmup_n": warmup,
        "measurement_n": samples,
        "successful_n": sum(row["status"] == "ok" for row in measured),
        "failed_n": sum(row["status"] != "ok" for row in measured),
        "timer": "time.perf_counter_ns with torch.cuda.synchronize before/after; CUDA Event also recorded",
        "timer_boundary": "preprocessed GPU-resident input immediately before predict_action_chunk through full CUDA completion",
        "included": ["image backbones", "ACT transformer", "full 100-action fresh chunk"],
        "excluded": ["model load", "dataset read/decode", "validation", "preprocessing", "host-to-GPU transfer", "policy reset", "postprocessing", "queue pop", "file I/O", "warmup"],
        "csv": str(csv_path),
    }
    write_json(output_dir / f"act_reference_session_{session}.json", metadata)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=T2_CHECKPOINT)
    parser.add_argument("--dataset-root", type=Path, default=T2_DATASET)
    parser.add_argument("--repo-id", default="a0509_blue_block_t2_table")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = run_session(
        output_dir=args.output_dir,
        session=args.session,
        seed=args.seed,
        checkpoint=args.checkpoint,
        dataset_root=args.dataset_root,
        repo_id=args.repo_id,
        warmup=args.warmup,
        samples=args.samples,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
