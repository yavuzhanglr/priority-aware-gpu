"""Two-phase admission for independent GPU models."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HP_TOL = 1e-7  # GPU-hours per model


def solve_binary(values, constraints, time_limit):
    """Choose whole jobs. SciPy minimizes, so negate the work values."""
    result = milp(
        c=-values,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.rint(result.x).astype(int), result.mip_gap


def solve_priority_first_milp(jobs, capacity, time_limit=120.0):
    """Maximize HP work first, then Spot work with the HP value protected."""
    selected = np.zeros(len(jobs), dtype=int)
    target = final_hp = final_spot = 0.0
    changed = 0
    gap1 = gap2 = 0.0

    for model, positions in jobs.groupby("gpu_model").indices.items():
        group = jobs.iloc[positions]
        hp = group.job_type.to_numpy() == "HP"
        work = group.remaining_gpu_hours.to_numpy(dtype=float)
        resources = group[["gpu_total", "cpu_total"]].to_numpy(dtype=float).T
        limits = [capacity[model]["gpu_capacity"], capacity[model]["cpu_capacity"]]

        # Phase 1 uses only the HP jobs. Record the best amount of work.
        choice = np.zeros(len(group), dtype=int)
        if hp.any():
            hp_limits = LinearConstraint(resources[:, hp], -np.inf, limits)
            choice[hp], gap = solve_binary(work[hp], [hp_limits], time_limit)
            gap1 = max(gap1, gap)
        best_hp = work[hp] @ choice[hp]
        target += best_hp

        # Phase 2 can choose any jobs as long as the HP target is met.
        if (~hp).any():
            constraints = [
                LinearConstraint(resources, -np.inf, limits),
                LinearConstraint(work * hp, best_hp - HP_TOL, np.inf),
            ]
            new_choice, gap = solve_binary(work * ~hp, constraints, time_limit)
            gap2 = max(gap2, gap)
            changed += int(np.count_nonzero(choice[hp] != new_choice[hp]))
            choice = new_choice

        hp_work = work[hp] @ choice[hp]
        if abs(hp_work - best_hp) > HP_TOL + 1e-8:
            raise RuntimeError(f"HP target missed for {model}")
        if np.any(resources @ choice - limits > 1e-6):
            raise RuntimeError(f"Capacity exceeded for {model}")
        final_hp += hp_work
        final_spot += work[~hp] @ choice[~hp]
        selected[positions] = choice

    return selected, {
        "stage1_status": "optimal" if not jobs.empty and (jobs.job_type == "HP").any() else "empty",
        "stage2_status": "optimal" if not jobs.empty and (jobs.job_type == "SPOT").any() else "empty",
        "stage1_mip_gap": gap1,
        "stage2_mip_gap": gap2,
        "hp_remaining_gpu_hours_optimum": target,
        "hp_final": final_hp,
        "spot_remaining_gpu_hours": final_spot,
        "hp_bits_changed": changed,
        "hp_tolerance_per_pool": HP_TOL,
    }
