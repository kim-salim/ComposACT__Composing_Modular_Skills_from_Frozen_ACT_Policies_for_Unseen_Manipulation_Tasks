# ComposACT

**Composing Modular Skills from Frozen ACT Policies for Unseen Manipulation Tasks**

ComposACT turns segments of trained Action Chunking Transformer (ACT) policies into reusable manipulation skills. A uniform-cost search selects a sequence of skills for a given initial state and goal. A transition compiler checks each policy switch against recorded evidence before producing a multi-stage plan.

For example, the robot can move a block from the right floor to the left floor by taking the pickup from T11 and the placement from T10. The planner skips the intermediate placement on the table. In this release, the T10 operator uses the replacement **T10_1** policy.

[Policy versions](docs/policies.md) · [Paper tasks](experiments/task_manifest_38.json) · [한국어 안내](docs/README.ko.md)

## Run an offline example

Use Python 3.12 from the repository root. The example runs on a CPU with NumPy. It uses the archived semantic graphs and task metadata, so it needs no cameras, GPUs, ROS installation, datasets or trained weights.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m paper.replay --task E020
```

Expected plan

```text
T11.acquire_from_right_floor -> T10.deliver_to_left_floor
```

Each operator costs 1.0 and a policy switch adds 0.25. This plan costs 2.25. Forward-only search prevents a policy from jumping back to an earlier segment. The default configuration disallows intermediate releases.

## Reproduce the planning results

```bash
python -m paper.replay --verify
python -m pytest -q tests
```

The verifier checks the release files, recomputes the plans and compares their operator sequences and costs to the recorded results. It reconstructs 228 reference banks from 28 shared episode sets and writes approximately 360 MiB of ignored files under `docs/artifacts/`. It compiles each expanded input in a temporary directory and parses the resulting plan. These checks issue no robot commands.

| Scope | What the replay checks |
| --- | --- |
| 11 frozen policies | 27 semantic operators with recorded episode and phase support |
| 229 policy transitions | 183 verified transitions with command-free validation records. The compiler excludes 46 candidates. |
| 38 paper tasks | The experiment manifest selects 30 single-switch and 8 multi-switch tasks. |
| 52 GUI scenarios | The full inventory expands to 120 inputs across drawer and container states. |

The 38-task benchmark is a subset of the 52 scenarios. The other 14 are multi-switch scenarios starting from the drawer. Offline compilation establishes that the planner found a path with recorded transition evidence. Physical success, collision checking and robot timing require separate evaluation.

## Inspect and measure

Run the static viewer with `bash gui/start_static_gui.sh 8765` and open [the local planner](http://127.0.0.1:8765/). The viewer uses a Korean interface. It reads the bundled snapshot and runs in the browser. The Python planner provides the reference results.

Run a short CPU timing trial with the 38 benchmark requests.

```bash
python experiments/benchmark_planner.py --session 1 --seed 20260915 \
  --warmup-per-task 1 --samples-per-task 5 --output-dir outputs/planner
```

The benchmark times search after loading the catalog and preparing the requests. [Recorded transition timings](experiments/results/strict_combined_samples.csv) measure a different interval, from the last source command to the first Bridge command. The [summary](experiments/results/realtime_33ms_summary.json) covers 31 completed transitions across 30 runs. The tests recompute the timing statistics from those samples.

## Code map

| Component | Entry point |
| --- | --- |
| Semantic segmentation | [Phase and gripper events](offline_tools/semantic_segmentation/semantic_phase_core.py) |
| Skill definitions | [v29 operator catalog](config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json) |
| Search | [Uniform-cost planner](src/lerobot_robot_doosan_a0509/lerobot_robot_doosan_a0509/interior_policy/planner.py) |
| Transition admission | [Level-2 search and multi-stage compiler](src/lerobot_robot_doosan_a0509/lerobot_robot_doosan_a0509/interior_policy/multi_v2_compiler.py) |
| Bridge generation | [Flexible Bridge](src/lerobot_robot_doosan_a0509/lerobot_robot_doosan_a0509/task_c_handoff/flexible_bridge.py) and [handoff coordinator](src/lerobot_robot_doosan_a0509/lerobot_robot_doosan_a0509/task_c_handoff/coordinator.py) |
| Policy preparation | [ZYZ canonicalization](scripts/prepare_a0509_zyz_canonical_dataset.py) and [ACT training](docker/lerobot_training/train_act.sh) |
| Evaluation | [Benchmark code](experiments/composact_cost) and [offline replay](paper/replay.py) |

## Data and deployment

This v29 code release includes semantic evidence, derived reference samples, policy identifiers, checksums and aggregate measurements. The original videos, raw LeRobot datasets, ACT weights and raw robot logs stay outside Git. [The policy guide](docs/policies.md) explains how to check separately obtained assets. The archived acquisition and registry generation utilities can reference historical intermediate files outside the release.

The hardware integration was developed for a Doosan A0509 with ROS 2 Jazzy, a JRT gripper and LeRobot 0.6.0. The control server and hardware launchers require external drivers, local device configuration, trained policies and an independently validated setup. The offline examples above use neither the control server nor the hardware launchers.
