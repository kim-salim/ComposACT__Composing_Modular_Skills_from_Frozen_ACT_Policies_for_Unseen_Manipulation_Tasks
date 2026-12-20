#!/usr/bin/env python3
"""Create a non-destructive LeRobot dataset with canonical Doosan ZYZ labels.

Doosan can encode one physical orientation using two equivalent intrinsic-ZYZ
families::

    [A, B, C] == [A + 180 deg, -B, C + 180 deg]

Component-wise regression must not be trained on both families.  This tool
copies a LeRobot v3 dataset, maps TCP orientations in ``action`` and
``observation.state`` to the positive-B family through quaternions, and
rebuilds the affected per-episode and dataset-wide statistics.  Videos and all
other numeric fields are copied byte-for-byte/value-for-value.

The source dataset is never modified.  An incomplete marker remains in the
output directory if conversion or validation fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for value in (
    REPOSITORY_ROOT,
    REPOSITORY_ROOT / "src/quest_a0509_teleop",
):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from lerobot.datasets.compute_stats import (  # noqa: E402
    aggregate_stats,
    compute_episode_stats,
)
from quest_a0509_teleop.doosan_orientation import (  # noqa: E402
    doosan_zyz_deg_to_quaternion,
    quaternion_angle_deg,
    quaternion_to_doosan_zyz_deg,
)


INCOMPLETE_MARKER = "A0509_ZYZ_CANONICALIZATION_INCOMPLETE"
PROVENANCE_FILE = "a0509_zyz_canonicalization.json"
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
FEATURE_ORIENTATION_SLICES = {
    "action": slice(3, 6),
    "observation.state": slice(9, 12),
}


def canonicalize_positive_b_zyz(orientation_deg: Any) -> tuple[float, float, float]:
    """Return the quaternion-equivalent, principal positive-B ZYZ family."""

    values = tuple(float(value) for value in orientation_deg)
    if len(values) != 3 or any(not math.isfinite(value) for value in values):
        raise ValueError(f"orientation must contain three finite values: {values}")
    canonical = quaternion_to_doosan_zyz_deg(
        doosan_zyz_deg_to_quaternion(values)
    )
    if not -1.0e-7 <= canonical[1] <= 180.0 + 1.0e-7:
        raise RuntimeError(f"canonical positive-B conversion failed: {values} -> {canonical}")
    return tuple(float(value) for value in canonical)


def canonicalize_pose_matrix(
    matrix: np.ndarray,
    orientation_slice: slice,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Canonicalize one orientation slice while preserving every other value."""

    source = np.asarray(matrix)
    if source.ndim != 2:
        raise ValueError(f"expected a rank-2 matrix, got shape={source.shape}")
    indices = list(range(*orientation_slice.indices(source.shape[1])))
    if len(indices) != 3:
        raise ValueError(f"orientation_slice must select exactly three values: {orientation_slice}")

    output = source.astype(np.float32, copy=True)
    original_orientation = source[:, indices].astype(np.float64, copy=False)
    negative_b_count = int(np.count_nonzero(original_orientation[:, 1] < 0.0))
    max_quaternion_error_deg = 0.0
    component_changed_count = 0

    for row_index, original in enumerate(original_orientation):
        canonical = np.asarray(canonicalize_positive_b_zyz(original), dtype=np.float32)
        output[row_index, indices] = canonical
        if np.max(np.abs(canonical.astype(np.float64) - original)) > 1.0e-5:
            component_changed_count += 1
        error = quaternion_angle_deg(
            doosan_zyz_deg_to_quaternion(original),
            doosan_zyz_deg_to_quaternion(canonical),
        )
        max_quaternion_error_deg = max(max_quaternion_error_deg, float(error))

    return output, {
        "rows": int(len(output)),
        "negative_b_rows_before": negative_b_count,
        "component_changed_rows": component_changed_count,
        "max_quaternion_error_deg": max_quaternion_error_deg,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _list_array_like_field(matrix: np.ndarray, field: pa.Field) -> pa.Array:
    """Rebuild a pose column while preserving its source Arrow list schema."""
    if matrix.ndim != 2:
        raise ValueError(f"{field.name} must be a rank-2 matrix, got shape={matrix.shape}")

    if pa.types.is_fixed_size_list(field.type):
        if matrix.shape[1] != field.type.list_size:
            raise ValueError(
                f"{field.name} has width {matrix.shape[1]}, expected {field.type.list_size}"
            )
        flat = pa.array(matrix.reshape(-1), type=field.type.value_type)
        return pa.FixedSizeListArray.from_arrays(flat, field.type.list_size)

    if pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
        return pa.array(matrix.tolist(), type=field.type)

    raise TypeError(f"{field.name} must be a list column, got {field.type}")


def _write_parquet_like_source(table: pa.Table, source_path: Path, output_path: Path) -> None:
    metadata = pq.read_metadata(source_path)
    row_group_size = max(metadata.row_group(index).num_rows for index in range(metadata.num_row_groups))
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    pq.write_table(
        table,
        temporary,
        compression="snappy",
        row_group_size=row_group_size,
    )
    temporary.replace(output_path)


def _orientation_summary(
    values: np.ndarray,
    orientation_slice: slice,
    episode_indices: np.ndarray,
) -> dict[str, Any]:
    orientations = np.asarray(values[:, orientation_slice], dtype=np.float64)
    negative_b_count = int(np.count_nonzero(orientations[:, 1] < 0.0))
    max_adjacent_quaternion_deg = 0.0
    max_from_episode_start_deg = 0.0
    max_adjacent_component_deg = np.zeros(3, dtype=np.float64)

    for episode_index in np.unique(episode_indices):
        episode_orientation = orientations[episode_indices == episode_index]
        if len(episode_orientation) == 0:
            continue
        start_quaternion = doosan_zyz_deg_to_quaternion(episode_orientation[0])
        for index, orientation in enumerate(episode_orientation):
            quaternion = doosan_zyz_deg_to_quaternion(orientation)
            max_from_episode_start_deg = max(
                max_from_episode_start_deg,
                quaternion_angle_deg(start_quaternion, quaternion),
            )
            if index == 0:
                continue
            previous = episode_orientation[index - 1]
            max_adjacent_quaternion_deg = max(
                max_adjacent_quaternion_deg,
                quaternion_angle_deg(
                    doosan_zyz_deg_to_quaternion(previous),
                    quaternion,
                ),
            )
            max_adjacent_component_deg = np.maximum(
                max_adjacent_component_deg,
                np.abs(orientation - previous),
            )

    return {
        "rows": int(len(orientations)),
        "negative_b_rows": negative_b_count,
        "orientation_min_deg": orientations.min(axis=0).tolist(),
        "orientation_max_deg": orientations.max(axis=0).tolist(),
        "orientation_mean_deg": orientations.mean(axis=0).tolist(),
        "orientation_std_deg": orientations.std(axis=0).tolist(),
        "max_adjacent_quaternion_deg": float(max_adjacent_quaternion_deg),
        "max_from_episode_start_deg": float(max_from_episode_start_deg),
        "max_adjacent_component_deg": max_adjacent_component_deg.tolist(),
    }


def _transform_data_files(
    source: Path,
    output: Path,
) -> tuple[
    dict[int, list[tuple[int, np.ndarray, np.ndarray]]],
    dict[str, Any],
]:
    episode_rows: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    report: dict[str, Any] = {
        "files": [],
        "features": {
            feature: {
                "rows": 0,
                "negative_b_rows_before": 0,
                "component_changed_rows": 0,
                "max_quaternion_error_deg": 0.0,
            }
            for feature in FEATURE_ORIENTATION_SLICES
        },
    }

    source_files = sorted((source / "data").glob("*/*.parquet"))
    if not source_files:
        raise FileNotFoundError(f"no parquet data files under {source / 'data'}")

    for source_path in source_files:
        relative = source_path.relative_to(source)
        output_path = output / relative
        table = pq.read_table(source_path)
        matrices: dict[str, np.ndarray] = {}
        transformed: dict[str, np.ndarray] = {}

        for feature, orientation_slice in FEATURE_ORIENTATION_SLICES.items():
            if feature not in table.column_names:
                raise KeyError(f"{source_path} is missing required feature {feature!r}")
            matrices[feature] = np.asarray(table.column(feature).to_pylist(), dtype=np.float32)
            transformed[feature], metrics = canonicalize_pose_matrix(
                matrices[feature],
                orientation_slice,
            )
            aggregate = report["features"][feature]
            aggregate["rows"] += int(metrics["rows"])
            aggregate["negative_b_rows_before"] += int(metrics["negative_b_rows_before"])
            aggregate["component_changed_rows"] += int(metrics["component_changed_rows"])
            aggregate["max_quaternion_error_deg"] = max(
                float(aggregate["max_quaternion_error_deg"]),
                float(metrics["max_quaternion_error_deg"]),
            )

            column_index = table.schema.get_field_index(feature)
            field = table.schema.field(column_index)
            table = table.set_column(
                column_index,
                field,
                _list_array_like_field(transformed[feature], field),
            )

        episode_indices = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
        frame_indices = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64)
        for row_index, (episode_index, frame_index) in enumerate(
            zip(episode_indices, frame_indices, strict=True)
        ):
            episode_rows[int(episode_index)].append(
                (
                    int(frame_index),
                    transformed["action"][row_index].copy(),
                    transformed["observation.state"][row_index].copy(),
                )
            )

        _write_parquet_like_source(table, source_path, output_path)
        report["files"].append(
            {
                "relative_path": str(relative),
                "rows": int(table.num_rows),
                "source_sha256": _sha256(source_path),
                "output_sha256": _sha256(output_path),
            }
        )

    return episode_rows, report


def _compute_numeric_episode_stats(
    episode_rows: dict[int, list[tuple[int, np.ndarray, np.ndarray]]],
    features: dict[str, Any],
) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    selected_features = {
        feature: features[feature] for feature in FEATURE_ORIENTATION_SLICES
    }
    output: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for episode_index, rows in sorted(episode_rows.items()):
        ordered = sorted(rows, key=lambda row: row[0])
        frame_indices = [row[0] for row in ordered]
        if len(frame_indices) != len(set(frame_indices)):
            raise RuntimeError(f"episode {episode_index} contains duplicate frame indices")
        episode_data = {
            "action": np.stack([row[1] for row in ordered]),
            "observation.state": np.stack([row[2] for row in ordered]),
        }
        output[episode_index] = compute_episode_stats(
            episode_data,
            selected_features,
        )
    return output


def _update_episode_metadata(
    source: Path,
    output: Path,
    episode_stats: dict[int, dict[str, dict[str, np.ndarray]]],
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    seen: set[int] = set()
    source_files = sorted((source / "meta" / "episodes").glob("*/*.parquet"))
    if not source_files:
        raise FileNotFoundError(f"no episode metadata under {source / 'meta/episodes'}")

    for source_path in source_files:
        relative = source_path.relative_to(source)
        output_path = output / relative
        table = pq.read_table(output_path)
        columns = table.to_pydict()
        for row_index, raw_episode_index in enumerate(columns["episode_index"]):
            episode_index = int(raw_episode_index)
            if episode_index not in episode_stats:
                raise KeyError(f"metadata references missing episode {episode_index}")
            seen.add(episode_index)
            for feature, stats in episode_stats[episode_index].items():
                for stat_name, value in stats.items():
                    column_name = f"stats/{feature}/{stat_name}"
                    if column_name not in columns:
                        raise KeyError(f"episode metadata is missing {column_name!r}")
                    columns[column_name][row_index] = _jsonable(value)

        updated = pa.Table.from_pydict(columns, schema=table.schema)
        _write_parquet_like_source(updated, source_path, output_path)
        reports.append(
            {
                "relative_path": str(relative),
                "rows": int(updated.num_rows),
                "source_sha256": _sha256(source_path),
                "output_sha256": _sha256(output_path),
            }
        )

    missing = sorted(set(episode_stats) - seen)
    if missing:
        raise RuntimeError(f"episode metadata is missing episodes: {missing}")
    return reports


def _update_global_stats(
    output: Path,
    episode_stats: dict[int, dict[str, dict[str, np.ndarray]]],
) -> dict[str, Any]:
    aggregated = aggregate_stats([episode_stats[index] for index in sorted(episode_stats)])
    stats_path = output / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for feature in FEATURE_ORIENTATION_SLICES:
        stats[feature] = _jsonable(aggregated[feature])
    stats_path.write_text(
        json.dumps(stats, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {feature: _jsonable(aggregated[feature]) for feature in FEATURE_ORIENTATION_SLICES}


def _collect_output_numeric(output: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    feature_chunks: dict[str, list[np.ndarray]] = {
        feature: [] for feature in FEATURE_ORIENTATION_SLICES
    }
    episode_chunks: list[np.ndarray] = []
    for path in sorted((output / "data").glob("*/*.parquet")):
        table = pq.read_table(path)
        for feature in FEATURE_ORIENTATION_SLICES:
            feature_chunks[feature].append(
                np.asarray(table.column(feature).to_pylist(), dtype=np.float32)
            )
        episode_chunks.append(
            np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
        )
    return (
        {feature: np.concatenate(chunks) for feature, chunks in feature_chunks.items()},
        np.concatenate(episode_chunks),
    )


def _copy_validation(source: Path, output: Path) -> dict[str, Any]:
    video_reports = []
    for source_path in sorted((source / "videos").rglob("*.mp4")):
        output_path = output / source_path.relative_to(source)
        source_hash = _sha256(source_path)
        output_hash = _sha256(output_path)
        if source_hash != output_hash:
            raise RuntimeError(f"video changed during copy: {source_path}")
        video_reports.append(
            {
                "relative_path": str(source_path.relative_to(source)),
                "bytes": source_path.stat().st_size,
                "sha256": source_hash,
            }
        )
    return {
        "video_files": video_reports,
        "video_bytes": sum(item["bytes"] for item in video_reports),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-quaternion-error-deg",
        type=float,
        default=1.0e-3,
        help="Fail if float32 canonicalization changes a physical orientation by more than this.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    info_path = source / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"source is not a LeRobot dataset: {source}")
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    if source == output or source in output.parents:
        raise SystemExit("output must not be the source or a child of the source dataset")
    if not math.isfinite(args.max_quaternion_error_deg) or args.max_quaternion_error_deg <= 0.0:
        raise SystemExit("--max-quaternion-error-deg must be finite and positive")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise SystemExit(f"expected LeRobot v3.0, got {info.get('codebase_version')!r}")
    for feature in FEATURE_ORIENTATION_SLICES:
        if feature not in info.get("features", {}):
            raise SystemExit(f"source dataset is missing feature {feature!r}")

    source_key_paths = [
        *(sorted((source / "data").glob("*/*.parquet"))),
        *(sorted((source / "meta" / "episodes").glob("*/*.parquet"))),
        source / "meta" / "stats.json",
    ]
    source_hashes_before = {str(path.relative_to(source)): _sha256(path) for path in source_key_paths}

    print(f"Copying immutable source dataset: {source} -> {output}", flush=True)
    shutil.copytree(source, output, copy_function=shutil.copy2)
    marker = output / INCOMPLETE_MARKER
    marker.write_text(
        "Canonicalization is incomplete. Do not train from this directory.\n",
        encoding="utf-8",
    )

    episode_rows, transform_report = _transform_data_files(source, output)
    if len(episode_rows) != int(info["total_episodes"]):
        raise RuntimeError(
            f"episode count changed: expected={info['total_episodes']} actual={len(episode_rows)}"
        )
    total_rows = sum(len(rows) for rows in episode_rows.values())
    if total_rows != int(info["total_frames"]):
        raise RuntimeError(
            f"frame count changed: expected={info['total_frames']} actual={total_rows}"
        )

    episode_stats = _compute_numeric_episode_stats(episode_rows, info["features"])
    episode_metadata_report = _update_episode_metadata(
        source,
        output,
        episode_stats,
    )
    global_stats = _update_global_stats(output, episode_stats)

    output_numeric, episode_indices = _collect_output_numeric(output)
    summaries = {
        feature: _orientation_summary(
            values,
            FEATURE_ORIENTATION_SLICES[feature],
            episode_indices,
        )
        for feature, values in output_numeric.items()
    }
    for feature, summary in summaries.items():
        if summary["negative_b_rows"] != 0:
            raise RuntimeError(f"{feature} still contains negative-B rows: {summary}")
        error = float(transform_report["features"][feature]["max_quaternion_error_deg"])
        if error > args.max_quaternion_error_deg:
            raise RuntimeError(
                f"{feature} quaternion error {error:.9f} deg exceeds "
                f"{args.max_quaternion_error_deg:.9f} deg"
            )

    source_hashes_after = {str(path.relative_to(source)): _sha256(path) for path in source_key_paths}
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("source dataset changed during canonicalization")

    copy_report = _copy_validation(source, output)
    provenance = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_dataset": str(source),
        "output_dataset": str(output),
        "transform_id": "a0509_doosan_zyz_positive_b_quaternion_v1",
        "transform": (
            "action[3:6] and observation.state[9:12] are converted ZYZ -> quaternion -> "
            "principal positive-B ZYZ; physical orientation is preserved"
        ),
        "source_preserved": True,
        "total_episodes": int(info["total_episodes"]),
        "total_frames": int(info["total_frames"]),
        "transform_report": transform_report,
        "output_orientation_summary": summaries,
        "global_numeric_stats": global_stats,
        "episode_metadata_files": episode_metadata_report,
        "copy_validation": copy_report,
        "source_key_file_sha256": source_hashes_before,
        "validation": {
            "all_output_b_nonnegative": True,
            "max_allowed_quaternion_error_deg": args.max_quaternion_error_deg,
            "source_key_files_unchanged": True,
            "videos_byte_identical": True,
        },
    }
    provenance_path = output / "meta" / PROVENANCE_FILE
    provenance_path.write_text(
        json.dumps(_jsonable(provenance), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    marker.unlink()

    print(f"Canonical dataset ready: {output}", flush=True)
    print(f"Provenance: {provenance_path}", flush=True)
    for feature in FEATURE_ORIENTATION_SLICES:
        metrics = transform_report["features"][feature]
        summary = summaries[feature]
        print(
            f"{feature}: rows={metrics['rows']} "
            f"negative_b_before={metrics['negative_b_rows_before']} "
            f"negative_b_after={summary['negative_b_rows']} "
            f"max_quaternion_error_deg={metrics['max_quaternion_error_deg']:.9f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
