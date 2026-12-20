import csv
import statistics
from collections import Counter

import pytest

from paper.offline import (
    CATALOG, INVENTORY, PAPER_TASKS, REGISTRY, ROOT, EdgeRuntimeRegistry,
    load_planning_catalog, read, sha256,
)
from paper.replay import plan, verify_edges, verify_files


def test_release_files():
    verify_files()
    for record in read(PAPER_TASKS)["inputs"].values():
        assert sha256(ROOT / record["path"]) == record["sha256"]


def test_policy_bindings():
    ledger = read(ROOT / "paper/policies.json")
    catalog = read(CATALOG)
    assert set(ledger) == set(catalog["tasks"]) == {f"T{i}" for i in range(1, 12)}
    assert sum(p["episodes"] for p in ledger.values()) == 331
    assert sum(p["frames"] for p in ledger.values()) == 357899
    assert {k for k, p in ledger.items() if p["canonicalization"]} == {
        "T4", "T5", "T7", "T8", "T9", "T10",
    }
    assert ledger["T10"]["source_dataset"] == "a0509_blue_block_t10_1"
    assert ledger["T10"]["experiment_sha256"]["model.safetensors"] == (
        "756f1cea2abf8f7ebf5a908cc0d4aa5740467b167f7935f9cce2bf928fd4b394"
    )
    for pid, row in ledger.items():
        assert len(row["experiment_sha256"]) == 4
        assert catalog["tasks"][pid]["dataset_root"] == "external/datasets/" + row["dataset"]
        assert catalog["tasks"][pid]["checkpoint"] == (
            f"external/checkpoints/{row['model']}/{row['training_steps']:06d}/pretrained_model"
        )


def test_paper_plans():
    catalog = load_planning_catalog()
    registry = EdgeRuntimeRegistry.load(REGISTRY)
    verify_edges(registry)
    scenarios = {row["audit_id"]: row for row in read(INVENTORY)["scenarios"]}
    assert len(scenarios) == 52
    rows = read(PAPER_TASKS)["tasks"]
    assert Counter(row["level"] for row in rows) == {"L1": 30, "L2": 8}
    for row in rows:
        scenario = scenarios[row["audit_id"]]
        decision = plan(catalog, registry, scenario["initial_state"], scenario)
        assert decision.runtime_compilable
        assert list(decision.selected_plan.operator_ids) == row["operator_path"]
        assert decision.selected_plan.total_cost == row["total_cost"]


def test_recorded_transition_statistics():
    results = ROOT / "experiments/results"
    with (results / "strict_combined_samples.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    summary = read(results / "realtime_33ms_summary.json")
    gaps = [float(row["boundary_interval_ms"]) for row in rows]
    period = 1000 / 30
    assert len(rows) == 31
    assert len({row["run_id"] for row in rows}) == 30
    assert len({(row["source_operator"], row["successor_operator"]) for row in rows}) == 9
    assert statistics.mean(gaps) == pytest.approx(summary["boundary_interval_ms"]["mean"])
    assert statistics.stdev(gaps) == pytest.approx(summary["boundary_interval_ms"]["sample_sd"])
    assert statistics.mean(gaps) - period == pytest.approx(summary["control_period_overrun_ms"]["mean"])
    assert sum(v > period for v in gaps) == 29
    assert sum(v >= 2 * period for v in gaps) == 0
