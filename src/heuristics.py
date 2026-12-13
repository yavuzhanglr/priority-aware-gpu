"""Sequential admission policies."""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict

Capacity = Dict[str, Dict[str, float]]


def greedy(jobs: pd.DataFrame, capacity: Capacity, policy: str) -> np.ndarray:
    """Sequential feasible admission policies used as heuristic baselines."""
    if jobs.empty:
        return np.zeros(0, dtype=int)
    frame = jobs.reset_index(drop=True)
    remaining = {
        model: [float(capacity[model]["gpu_capacity"]), float(capacity[model]["cpu_capacity"])]
        for model in set(jobs.gpu_model)
    }
    chosen = np.zeros(len(jobs), dtype=int)
    if policy == "fifo":
        ordered = frame.sort_values(["submit_time", "job_name"]).index.tolist()
    elif policy == "hp_first_fifo":
        frame["_priority"] = (frame.job_type != "HP").astype(int)
        ordered = frame.sort_values(["_priority", "submit_time", "job_name"]).index.tolist()
    elif policy == "hp_first_longest":
        frame["_priority"] = (frame.job_type != "HP").astype(int)
        ordered = frame.sort_values(
            ["_priority", "remaining_seconds", "submit_time", "job_name"],
            ascending=[True, False, True, True],
        ).index.tolist()
    else:
        raise ValueError(f"Unknown baseline policy: {policy}")

    columns = ["gpu_model", "gpu_total", "cpu_total"]
    for idx, model, gpu_request, cpu_request in frame.loc[ordered, columns].itertuples(name=None):
        if (
            gpu_request <= remaining[model][0] + 1e-9
            and cpu_request <= remaining[model][1] + 1e-9
        ):
            chosen[idx] = 1
            remaining[model][0] -= gpu_request
            remaining[model][1] -= cpu_request
    return chosen


