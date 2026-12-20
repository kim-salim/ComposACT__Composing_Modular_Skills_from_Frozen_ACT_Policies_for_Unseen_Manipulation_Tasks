#!/usr/bin/env bash
set -euo pipefail

gui_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
port="${1:-8765}"
motion_arg=()

if [[ "${2:-}" == "--enable-motion" || "${A0509_WEB_ENABLE_MOTION:-0}" == "1" ]]; then
    motion_arg+=(--enable-motion)
fi

python_bin="${VIRTUAL_ENV:-${gui_root}/../.venv}/bin/python"
if [[ ! -x "${python_bin}" ]]; then
    python_bin="python3"
fi

project_root="${A0509_PROJECT_ROOT:-${gui_root}/..}"
semantic_artifact_root="${project_root}/docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14"
registry_artifact_root="${semantic_artifact_root}"
default_catalog="${project_root}/config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json"
default_result="${semantic_artifact_root}/symbolic_probe_result_v29.json"
default_inventory="${semantic_artifact_root}/level1_edge_inventory_52_scope_v29.json"
default_registry="${registry_artifact_root}/edge_registry_level2_spatial_v29.json"
catalog="${A0509_OPERATOR_CATALOG:-${default_catalog}}"
symbolic_result="${A0509_SYMBOLIC_RESULT:-${default_result}}"
level1_inventory="${A0509_LEVEL1_INVENTORY:-${default_inventory}}"
registry="${A0509_EDGE_REGISTRY:-${default_registry}}"
snapshot_output="${gui_root}/data/semantic_snapshot.json"

require_file() {
    local label="$1"
    local path="$2"
    if [[ ! -f "${path}" ]]; then
        echo "ERROR: ${label} is missing: ${path}" >&2
        exit 2
    fi
}

require_file "operator catalog" "${catalog}"
require_file "symbolic probe result" "${symbolic_result}"
require_file "Level-1 inventory" "${level1_inventory}"
require_file "Level-2 registry" "${registry}"

export A0509_OPERATOR_CATALOG="${catalog}"
export A0509_EDGE_REGISTRY="${registry}"

"${python_bin}" "${gui_root}/tools/build_snapshot.py" \
    --project-root "${project_root}" \
    --catalog "${catalog}" \
    --symbolic-result "${symbolic_result}" \
    --level1-inventory "${level1_inventory}" \
    --edge-registry "${registry}" \
    --output "${snapshot_output}"
if [[ -n "${A0509_SCENARIO_INVENTORY:-}" ]]; then
    require_file "task scenario inventory" "${A0509_SCENARIO_INVENTORY}"
    "${python_bin}" "${gui_root}/tools/apply_task_scenario_inventory.py" \
        --snapshot "${snapshot_output}" \
        --inventory "${A0509_SCENARIO_INVENTORY}"
fi
echo "Snapshot catalog synchronized: ${catalog}"
echo "Snapshot registry synchronized: ${registry}"

set +u
source /opt/ros/jazzy/setup.bash
source "${project_root}/install/setup.bash"
set -u
export PYTHONPATH="${project_root}/src/lerobot_robot_doosan_a0509:${project_root}/src/quest_a0509_teleop:${project_root}:${PYTHONPATH:-}"
# Prefer the reviewed source tree so a stale colcon build cannot silently
# remove a newly cataloged policy such as T11 from the backend contract.


cd "${gui_root}"
echo "A0509 Semantic Dijkstra Control Supervisor"
echo "O URL: http://127.0.0.1:${port}/control.html"
echo "W URL: http://127.0.0.1:${port}/whole-policy.html"
if [[ ${#motion_arg[@]} -eq 1 ]]; then
    echo "Robot control endpoints: ENABLED (still requires plan/prep/preflight/authorization)"
else
    echo "Robot control endpoints: DISABLED (planning/compile only)"
    echo "Enable explicitly: ./start_control_gui.sh ${port} --enable-motion"
fi
exec "${python_bin}" "${gui_root}/server.py" --port "${port}" "${motion_arg[@]}"
