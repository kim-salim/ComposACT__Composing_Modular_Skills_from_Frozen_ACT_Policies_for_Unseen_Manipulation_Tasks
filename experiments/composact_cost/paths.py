"""Immutable paths resolved from the active v29 launcher."""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_ROOT.parent
GUI_ROOT = PROJECT_ROOT / "gui"
VENV_ROOT = Path(sys.prefix)
HOME = Path.home()
LAUNCHER = GUI_ROOT / "start_control_gui_v29_t10_1_replacement.sh"
CATALOG = (
    PROJECT_ROOT
    / "config/interior_policy/a0509_t1_t11_operator_catalog_v6_t10_1_zyz_positive_b.json"
)
ARTIFACT_ROOT = (
    PROJECT_ROOT
    / "docs/artifacts/t1_t11_52_task_level2_v29_t10_1_replacement_2026-09-14"
)
REGISTRY = ARTIFACT_ROOT / "edge_registry_level2_spatial_v29.json"
LEVEL1_INVENTORY = ARTIFACT_ROOT / "level1_edge_inventory_52_scope_v29.json"
SYMBOLIC_SNAPSHOT = ARTIFACT_ROOT / "symbolic_probe_result_v29.json"
TASK_INVENTORY = ARTIFACT_ROOT / "task_inventory_52_v29.json"
GUI_SNAPSHOT = GUI_ROOT / "data/semantic_snapshot.json"
T2_CHECKPOINT = (
    PROJECT_ROOT
    / "external/checkpoints/act_a0509_blue_block_t2_table_bs32_40k_20260821/040000/pretrained_model"
)
T2_DATASET = PROJECT_ROOT / "external/datasets/a0509_blue_block_t2_table"

ACTIVE_PATHS = {
    "project_root": PROJECT_ROOT,
    "gui_root": GUI_ROOT,
    "venv_root": VENV_ROOT,
    "launcher": LAUNCHER,
    "catalog": CATALOG,
    "registry": REGISTRY,
    "level1_inventory": LEVEL1_INVENTORY,
    "symbolic_snapshot": SYMBOLIC_SNAPSHOT,
    "task_inventory": TASK_INVENTORY,
    "gui_snapshot": GUI_SNAPSHOT,
    "representative_checkpoint": T2_CHECKPOINT,
    "representative_dataset": T2_DATASET,
}


def add_project_import_paths() -> None:
    """Add source paths without importing ROS or mutating either project."""

    import sys

    values = (
        PROJECT_ROOT / "src/lerobot_robot_doosan_a0509",
        PROJECT_ROOT / "src/quest_a0509_teleop",
        PROJECT_ROOT,
    )
    for value in reversed(values):
        text = str(value)
        if text not in sys.path:
            sys.path.insert(0, text)
