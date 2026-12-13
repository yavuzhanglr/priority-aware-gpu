import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main


def small_jobs():
    return pd.DataFrame({
        "job_name": [1, 2, 3, 4],
        "gpu_model": ["A10"] * 4,
        "gpu_total": [2.0, 2.0, 1.0, 1.0],
        "cpu_total": [8.0, 8.0, 4.0, 4.0],
        "gpu_hours": [10.0, 8.0, 5.0, 4.0],
        "remaining_gpu_hours": [10.0, 8.0, 5.0, 4.0],
        "remaining_seconds": [18000.0, 14400.0, 18000.0, 14400.0],
        "job_type": ["HP", "HP", "SPOT", "SPOT"],
        "submit_time": [0.0, 1.0, 2.0, 3.0],
        "duration": [18000.0, 14400.0, 18000.0, 14400.0],
    })


def test_two_phase_milp_preserves_hp_optimum_and_capacity():
    capacity = {"A10": {"gpu_capacity": 4.0, "cpu_capacity": 16.0, "node_count": 1}}
    jobs = small_jobs()
    selected, info = main.solve_priority_first_milp(jobs, capacity)
    accepted = jobs.loc[selected.astype(bool)]
    hp_value = accepted.loc[accepted.job_type == "HP", "remaining_gpu_hours"].sum()
    spot_value = accepted.loc[accepted.job_type == "SPOT", "remaining_gpu_hours"].sum()
    assert abs(hp_value - info["hp_remaining_gpu_hours_optimum"]) <= 1e-5
    assert spot_value == info["spot_remaining_gpu_hours"]
    assert accepted.gpu_total.sum() <= 4.0 + 1e-6
    assert accepted.cpu_total.sum() <= 16.0 + 1e-6
    assert info["stage1_mip_gap"] <= 1e-5
    assert info["stage2_mip_gap"] <= 1e-5


def test_priority_fifo_admits_hp_before_spot():
    capacity = {"A10": {"gpu_capacity": 2.0, "cpu_capacity": 8.0, "node_count": 1}}
    jobs = pd.DataFrame({
        "job_name": [1, 2], "gpu_model": ["A10", "A10"],
        "gpu_total": [2.0, 2.0], "cpu_total": [8.0, 8.0],
        "gpu_hours": [10.0, 10.0], "remaining_gpu_hours": [10.0, 10.0],
        "remaining_seconds": [18000.0, 18000.0], "job_type": ["SPOT", "HP"],
        "submit_time": [0.0, 10.0], "duration": [18000.0, 18000.0],
    })
    selected = main.greedy(jobs, capacity, "hp_first_fifo")
    assert selected.tolist() == [0, 1]


def test_active_snapshot_uses_observed_interval():
    jobs = pd.DataFrame({
        "job_name": [1, 2, 3], "submit_time": [0.0, 10.0, 20.0],
        "duration": [10.0, 20.0, 1.0], "gpu_total": [1.0, 1.0, 1.0],
    })
    active = main.snapshot_candidates_at(jobs, 15.0)
    assert active.job_name.tolist() == [2]


def test_scaled_capacity_is_proportional():
    cap = {"A10": {"gpu_capacity": 100.0, "cpu_capacity": 200.0, "node_count": 2.0}}
    scaled = main.scaled_capacity(cap, 0.8)
    assert scaled["A10"]["gpu_capacity"] == 80.0
    assert scaled["A10"]["cpu_capacity"] == 160.0
    assert scaled["A10"]["node_count"] == 2.0


def test_uploaded_dataset_schema_and_counts():
    nodes, jobs = main.load_data()
    assert len(nodes) == 4278
    assert len(jobs) == 466867
    assert nodes.gpu_model.nunique() == 6
    assert set(jobs.job_type.unique()) == {"HP", "SPOT"}


def test_saved_summary_values():
    """Check saved outputs separately from the live solver tests."""
    summary = pd.read_csv(ROOT / "results" / "summary.csv").set_index("policy")
    assert abs(summary.loc["fifo", "mean_hp_remaining_gpu_hour_admission_pct"] - 87.668568) < 0.01
    assert abs(summary.loc["fifo", "mean_spot_remaining_gpu_hour_admission_pct"] - 79.932884) < 0.01
    assert abs(summary.loc["two_phase_milp", "mean_hp_remaining_gpu_hour_admission_pct"] - 97.188877) < 0.01
    assert abs(summary.loc["two_phase_milp", "mean_spot_remaining_gpu_hour_admission_pct"] - 68.431510) < 0.01
    assert abs(summary.loc["two_phase_milp", "mean_hp_remaining_gpu_hours"] - 5560508.816) < 1.0
    assert abs(summary.loc["hp_first_longest", "mean_hp_remaining_gpu_hours"] - 5560467.831) < 1.0


def limits(gpu, cpu):
    return {"A10": {"gpu_capacity": gpu, "cpu_capacity": cpu, "node_count": 1}}


def test_greedy_returns_positional_decisions():
    for policy in main.POLICIES[:-1]:
        jobs = small_jobs()
        expected = main.greedy(jobs, limits(3, 12), policy)
        jobs.index = [47, 8, 47, 2]
        np.testing.assert_array_equal(main.greedy(jobs, limits(3, 12), policy), expected)


def test_hp_tie_releases_capacity_for_spot():
    # Both HP jobs are worth 10. Only the one-GPU job leaves room for Spot.
    jobs = small_jobs().iloc[:3].copy()
    jobs["gpu_total"] = [2, 1, 1]
    jobs["cpu_total"] = [2, 2, 1]
    jobs["remaining_gpu_hours"] = [10, 10, 5]
    for frame in (jobs, jobs.iloc[::-1]):
        x, info = main.solve_priority_first_milp(frame, limits(2, 3))
        assert set(frame.job_name[x.astype(bool)]) == {2, 3}
        assert info["hp_final"] == 10 and info["spot_remaining_gpu_hours"] == 5
    # Force an adverse but optimal phase-one tie break. Phase two must
    # replace the large HP job even if HiGHS normally chooses the small one.
    from unittest.mock import patch
    from types import SimpleNamespace
    import optimization
    real_solver = optimization.milp
    def adverse_tie(**kwargs):
        if len(kwargs["c"]) == 2:
            return SimpleNamespace(success=True, x=np.array([1., 0.]),
                                   message="forced HP tie", mip_gap=0.0)
        return real_solver(**kwargs)
    with patch.object(optimization, "milp", side_effect=adverse_tie):
        x, info = main.solve_priority_first_milp(jobs, limits(2, 3))
        assert x.tolist() == [0, 1, 1] and info["hp_bits_changed"] == 2
    jobs["remaining_gpu_hours"] = [10.001, 10, 50000]
    x, _ = main.solve_priority_first_milp(jobs, limits(2, 3))
    assert x.tolist() == [1, 0, 0]


def test_empty_infeasible_and_single_resource_limits():
    jobs = small_jobs()
    x, _ = main.solve_priority_first_milp(jobs.iloc[:0], {})
    assert x.size == 0
    for cap in (limits(0, 100), limits(100, 0), limits(0.5, 3)):
        x, _ = main.solve_priority_first_milp(jobs, cap)
        assert not x.any()
    for cap in (limits(2, 100), limits(100, 8)):
        x, _ = main.solve_priority_first_milp(jobs, cap)
        assert x.tolist() == [1, 0, 0, 0]


def test_against_exhaustive_search():
    from itertools import product
    rng = np.random.default_rng(23)
    for case in range(80):
        n = int(rng.integers(1, 9))
        gpu = rng.integers(1, 9, n) / 4
        cpu = rng.integers(1, 6, n)
        hp = rng.random(n) < 0.5
        values = rng.integers(1, 7, n)
        jobs = pd.DataFrame(dict(gpu_model="A10", gpu_total=gpu, cpu_total=cpu,
                                 job_type=np.where(hp, "HP", "SPOT"),
                                 remaining_gpu_hours=values))
        G, C = rng.integers(1, 7), rng.integers(1, 14)
        combos = np.array(list(product((0, 1), repeat=n)))
        feasible = combos[(combos @ gpu <= G) & (combos @ cpu <= C)]
        objective = np.column_stack((values * hp, values * ~hp))
        best = max(map(tuple, feasible @ objective))
        x, _ = main.solve_priority_first_milp(jobs, limits(G, C))
        assert x @ gpu <= G and x @ cpu <= C
        assert tuple(x @ objective) == best, case


def test_separate_pools():
    jobs = small_jobs()
    jobs["gpu_model"] = ["A10", "B", "A10", "B"]
    cap = limits(1, 8)
    cap["B"] = limits(2, 8)["A10"]
    x, _ = main.solve_priority_first_milp(jobs, cap)
    assert x.tolist() == [0, 1, 1, 0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
