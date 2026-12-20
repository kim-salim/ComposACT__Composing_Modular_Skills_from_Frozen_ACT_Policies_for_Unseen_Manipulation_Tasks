# Frozen policy versions

The release uses the v29 catalog and transition registry from September 14, 2026, together with the September 15 experiment configuration. Each row below refers to an entire ACT policy. The planner can use individual operators from that policy.

| Policy | Demonstrated skill | Training data | Steps | Episodes | Weight SHA-256 prefix |
| --- | --- | --- | ---: | ---: | --- |
| T1 | Open the white container and dispose of the block | Original | 50,000 | 30 | `858c2a19fe` |
| T2 | Left floor to table | Original | 40,000 | 31 | `da57e3cf06` |
| T3 | Table to right floor | Original | 40,000 | 30 | `a277edaed4` |
| T4 | Open the drawer, put the block inside and close it | Positive-B | 80,000 | 30 | `7b6e088abc` |
| T5 | Open the drawer, take the block out and close it | Positive-B | 80,000 | 30 | `7c59be53a0` |
| T6 | Stack the block on another block | Original | 50,000 | 30 | `e7d2ac63fa` |
| T7 | Drawer top to table | Positive-B | 40,000 | 30 | `92664d6d50` |
| T8 | Top of stack to table | Positive-B | 50,000 | 30 | `18461eda90` |
| T9 | Table to drawer top | Positive-B | 50,000 | 30 | `262780ce4b` |
| T10 | Table to left floor | **T10_1, Positive-B** | 40,000 | 30 | `756f1cea2a` |
| T11 | Right floor to table | Original | 40,000 | 30 | `0891d34412` |

Positive-B denotes the ZYZ representation obtained through quaternion conversion. The preprocessing step chooses a consistent Euler-angle representation while preserving physical orientation. The [replacement manifest](../config/interior_policy/a0509_t10_1_v29_replacement.json) keeps the previous T10 identifiers for comparison. The active catalog selects T10_1. Its two operators keep their original T10 names.

## How the versions were checked

- The September experiment recorded SHA-256 digests for each model, configuration, preprocessor and postprocessor. All 44 files matched. The export also records the remaining three checkpoint files per policy for subsequent comparison.
- The training configurations select the same dataset names and training steps as the catalog. All 13 trajectory chunks from the six canonicalized datasets matched their conversion records on both the input and output sides.
- The source audit covered 331 episodes and 357,899 frames. All 11 semantic graphs and all 11 phase support files matched their original checksums.
- For each policy, the most recent multi-stage plan with a saved runtime trace referenced the same checkpoint. T4 and T11 last appeared in plans from the preceding catalog. Their checkpoints stayed unchanged in v29. A plan reference alone does not establish a successful physical trial.

[Policy file digests](../paper/policies.json) identify the original checkpoint and dataset files. [Provenance](../paper/provenance.json) separates the historical experiment digests from the exported paths and digests. The release uses relative paths, configurable hardware identifiers and an offline reader for previously validated metadata. The search, compilation, Bridge and handoff implementations retain their original source hashes. Older records inside the evidence files may refer to historical paths, intermediate registries and original file digests.

## Verify separate assets

The code release excludes raw data and weights. For a full asset check, place the policy directories under the following roots. Use the dataset and model directory names from the policy file digests.

```text
external/datasets/<dataset>/meta/
external/datasets/<dataset>/data/
external/checkpoints/<model>/<six-digit-step>/pretrained_model/
```

Run `python -m paper.check_assets` from the repository root. To check existing files without moving them, supply one or more dataset roots.

```bash
python -m paper.check_assets --datasets /path/to/originals \
  --datasets /path/to/canonicalized --checkpoints /path/to/models
```

The check covers the recorded training and processing files, dataset metadata and trajectory Parquet chunks. Video bytes are outside this check. The offline planner reads [task metadata](../paper/task_audit.json) and the semantic evidence directly. The deployment loader still requires actual dataset and model files.

## Hardware integration scope

The A0509 integration code in `src/` requires a separately configured ROS 2 workspace, including the Doosan driver and the dependencies in the package manifests. The original workspace referenced [the driver revision](https://github.com/kim-salim/doosan-robot2/tree/ecfe31e8fe86fc4230580020b4a52b3058adc7c8). The host-specific settings are `A0509_HOST`, `A0509_RT_HOST`, `A0509_FRONT_CAMERA` and `A0509_SIDE_CAMERA`. The paper configuration uses the v20 endpoint-consensus transition procedure with the v18 command profile. These version numbers refer to different components of v29.

The deployment source requires a site-specific review of the robot, tooling, cameras, workspace and control configuration before physical use. The CPU replay does not check reachability, collision avoidance or task success. The ROS integration and real robot were outside the release test.
