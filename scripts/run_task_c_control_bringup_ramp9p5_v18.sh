#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export TASK_C_STREAM_RAMP_LINEAR_MM_PER_TICK=9.5
export TASK_C_STREAM_RAMP_CARTESIAN_MM_PER_TICK=10.0
export TASK_C_STREAM_RAMP_ROT_DEG_PER_TICK=1.25

echo "Task-C command profile: a0509_ramp9p5_ack_span2_cart300_v1"
echo "Axis ramp=9.5 mm/tick; final Cartesian ramp=10.0 mm/tick; rotation=1.25 deg/tick."
exec "${project_root}/scripts/run_task_c_control_bringup.sh" "$@"
