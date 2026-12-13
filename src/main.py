"""Trace-driven two-phase priority-aware GPU admission-control experiments.

Run from the repository root:
    python src/main.py

The model is an offline snapshot benchmark. It reconstructs concurrently active
jobs from observed submission times and durations, then selects a feasible
subset under pooled per-GPU-model GPU and CPU capacities.
"""
from __future__ import annotations

import hashlib
from time import perf_counter
import json
import platform
import urllib.request
from pathlib import Path
from typing import Dict, Mapping, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import pandas as pd
if __package__:
    from .optimization import solve_priority_first_milp
    from .heuristics import greedy
else:
    from optimization import solve_priority_first_milp
    from heuristics import greedy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BASE_URL = "https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-v2026-spot-gpu/"
DATA_FILES = {
    "node_info_df.csv": BASE_URL + "node_info_df.csv",
    "job_info_df.csv": BASE_URL + "job_info_df.csv",
}
SNAPSHOT_QUANTILES = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
POLICIES = ["fifo", "hp_first_fifo", "hp_first_longest", "two_phase_milp"]

Capacity = Dict[str, Dict[str, float]]


def ensure_data() -> None:
    """Download source CSVs only when they are not already present."""
    DATA.mkdir(parents=True, exist_ok=True)
    for filename, url in DATA_FILES.items():
        path = DATA / filename
        if not path.exists():
            print(f"Downloading {filename} from Alibaba ClusterData...")
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as exc:  # pragma: no cover - network fallback
                raise RuntimeError(
                    f"Could not download {filename}. Place it in {DATA} and rerun."
                ) from exc
        if path.stat().st_size == 0:
            raise RuntimeError(f"Dataset file is empty: {path}")


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_data()
    nodes = pd.read_csv(DATA / "node_info_df.csv")
    jobs = pd.read_csv(DATA / "job_info_df.csv")

    required_nodes = {"gpu_model", "gpu_capacity_num", "cpu_num", "node_name"}
    required_jobs = {
        "job_name", "gpu_model", "cpu_request", "gpu_request", "worker_num",
        "submit_time", "duration", "job_type",
    }
    if not required_nodes.issubset(nodes.columns):
        raise ValueError(f"Node CSV is missing columns: {sorted(required_nodes - set(nodes.columns))}")
    if not required_jobs.issubset(jobs.columns):
        raise ValueError(f"Job CSV is missing columns: {sorted(required_jobs - set(jobs.columns))}")

    for col in ["gpu_capacity_num", "cpu_num"]:
        nodes[col] = pd.to_numeric(nodes[col], errors="coerce")
    for col in ["cpu_request", "gpu_request", "worker_num", "submit_time", "duration"]:
        jobs[col] = pd.to_numeric(jobs[col], errors="coerce")

    nodes = nodes.dropna(subset=["gpu_model", "gpu_capacity_num", "cpu_num", "node_name"]).copy()
    nodes = nodes[(nodes.gpu_capacity_num > 0) & (nodes.cpu_num >= 0)].copy()
    jobs = jobs.dropna(subset=list(required_jobs)).copy()
    jobs["job_type"] = jobs.job_type.astype(str).str.strip().str.upper()
    jobs = jobs[jobs.job_type.isin(["HP", "SPOT"])].copy()
    jobs["gpu_total"] = jobs.gpu_request * jobs.worker_num
    jobs["cpu_total"] = jobs.cpu_request * jobs.worker_num
    jobs["gpu_hours"] = jobs.gpu_total * jobs.duration / 3600.0
    jobs = jobs[
        (jobs.gpu_total > 0)
        & (jobs.cpu_total >= 0)
        & (jobs.submit_time >= 0)
        & (jobs.duration > 0)
    ].copy()
    jobs = jobs.reset_index(drop=True)

    unknown_models = sorted(set(jobs.gpu_model) - set(nodes.gpu_model))
    if unknown_models:
        raise ValueError(f"Jobs request GPU models absent from node inventory: {unknown_models}")
    if nodes.node_name.duplicated().any():
        raise ValueError("Node inventory contains duplicate node_name values.")
    if jobs.job_name.duplicated().any():
        raise ValueError("Job trace contains duplicate job_name values.")
    return nodes, jobs


def cluster_capacity(nodes: pd.DataFrame) -> Capacity:
    """Pool node GPU/CPU capacities by exact GPU model."""
    grouped = nodes.groupby("gpu_model", as_index=False).agg(
        gpu_capacity=("gpu_capacity_num", "sum"),
        cpu_capacity=("cpu_num", "sum"),
        node_count=("node_name", "count"),
    )
    return {
        row.gpu_model: {
            "gpu_capacity": float(row.gpu_capacity),
            "cpu_capacity": float(row.cpu_capacity),
            "node_count": float(row.node_count),
        }
        for row in grouped.itertuples(index=False)
    }


def snapshot_candidates_at(jobs: pd.DataFrame, timestamp: float) -> pd.DataFrame:
    """Build nominal snapshot candidates using a zero-queue proxy.

    The trace reports request submission time and job duration, but not actual
    execution start time. We therefore assume start_time == submit_time for
    this offline counterfactual and retain jobs with submit_time <= t <
    submit_time + duration. These are proxy candidates, not verified active
    jobs in the production scheduler.
    """
    candidates = jobs[
        (jobs.submit_time <= timestamp)
        & ((jobs.submit_time + jobs.duration) > timestamp)
    ].copy()
    candidates = candidates.sort_values(["submit_time", "job_name"]).reset_index(drop=True)
    candidates["remaining_seconds"] = candidates.submit_time + candidates.duration - float(timestamp)
    candidates["remaining_gpu_hours"] = candidates.gpu_total * candidates.remaining_seconds / 3600.0
    return candidates


def snapshot_times(jobs: pd.DataFrame) -> list[tuple[float, float]]:
    """Use interior submission-time quantiles to avoid empty trace endpoints."""
    return [
        (q, float(jobs.submit_time.quantile(q)))
        for q in SNAPSHOT_QUANTILES
    ]


def scaled_capacity(capacity: Capacity, scale: float) -> Capacity:
    if not (0 < scale <= 1):
        raise ValueError("Capacity scale must be in (0, 1].")
    return {
        model: {
            **values,
            "gpu_capacity": values["gpu_capacity"] * scale,
            "cpu_capacity": values["cpu_capacity"] * scale,
        }
        for model, values in capacity.items()
    }


def capacity_without_node(nodes: pd.DataFrame, capacity: Capacity, node_name: int | str) -> Capacity:
    row = nodes.loc[nodes.node_name == node_name]
    if len(row) != 1:
        raise ValueError(f"Expected exactly one inventory row for failed node {node_name}.")
    node = row.iloc[0]
    result = {m: dict(v) for m, v in capacity.items()}
    model = str(node.gpu_model)
    result[model]["gpu_capacity"] -= float(node.gpu_capacity_num)
    result[model]["cpu_capacity"] -= float(node.cpu_num)
    result[model]["node_count"] -= 1
    if result[model]["gpu_capacity"] < 0 or result[model]["cpu_capacity"] < 0:
        raise ValueError("Node removal caused negative pooled capacity.")
    return result


def evaluate_policy(
    jobs: pd.DataFrame,
    chosen: np.ndarray,
    policy: str,
    timestamp: float,
    capacity: Capacity,
    scenario: str = "observed_capacity",
) -> dict:
    accepted = jobs.loc[np.asarray(chosen, dtype=bool)]
    hp = jobs[jobs.job_type == "HP"]
    spot = jobs[jobs.job_type == "SPOT"]
    hp_acc = accepted[accepted.job_type == "HP"]
    spot_acc = accepted[accepted.job_type == "SPOT"]
    total_gpu_capacity = sum(v["gpu_capacity"] for v in capacity.values())
    total_cpu_capacity = sum(v["cpu_capacity"] for v in capacity.values())
    accepted_gpu = float(accepted.gpu_total.sum()) if len(accepted) else 0.0
    accepted_cpu = float(accepted.cpu_total.sum()) if len(accepted) else 0.0
    hp_demand_hours = float(hp.remaining_gpu_hours.sum()) if len(hp) else 0.0
    spot_demand_hours = float(spot.remaining_gpu_hours.sum()) if len(spot) else 0.0
    hp_admitted_hours = float(hp_acc.remaining_gpu_hours.sum()) if len(hp_acc) else 0.0
    spot_admitted_hours = float(spot_acc.remaining_gpu_hours.sum()) if len(spot_acc) else 0.0
    return {
        "snapshot_seconds": float(timestamp),
        "snapshot_hours": float(timestamp / 3600.0),
        "scenario": scenario,
        "policy": policy,
        "candidate_jobs": int(len(jobs)),
        "accepted_jobs": int(len(accepted)),
        "hp_candidates": int(len(hp)),
        "hp_accepted": int(len(hp_acc)),
        "spot_candidates": int(len(spot)),
        "spot_accepted": int(len(spot_acc)),
        "hp_job_acceptance_pct": 100.0 * len(hp_acc) / len(hp) if len(hp) else 0.0,
        "spot_job_acceptance_pct": 100.0 * len(spot_acc) / len(spot) if len(spot) else 0.0,
        "hp_remaining_gpu_hours_demand": hp_demand_hours,
        "hp_remaining_gpu_hours_admitted": hp_admitted_hours,
        "hp_remaining_gpu_hour_admission_pct": 100.0 * hp_admitted_hours / hp_demand_hours if hp_demand_hours else 0.0,
        "spot_remaining_gpu_hours_demand": spot_demand_hours,
        "spot_remaining_gpu_hours_admitted": spot_admitted_hours,
        "spot_remaining_gpu_hour_admission_pct": 100.0 * spot_admitted_hours / spot_demand_hours if spot_demand_hours else 0.0,
        "accepted_gpu_requests": accepted_gpu,
        "accepted_cpu_requests": accepted_cpu,
        "admitted_gpu_capacity_pct": 100.0 * accepted_gpu / total_gpu_capacity if total_gpu_capacity else 0.0,
        "admitted_cpu_capacity_pct": 100.0 * accepted_cpu / total_cpu_capacity if total_cpu_capacity else 0.0,
        "total_gpu_capacity": total_gpu_capacity,
        "total_cpu_capacity": total_cpu_capacity,
    }


def per_model_demand(jobs: pd.DataFrame, capacity: Capacity, q: float, timestamp: float) -> pd.DataFrame:
    rows = []
    for model, c in capacity.items():
        subset = jobs[jobs.gpu_model == model]
        rows.append({
            "snapshot_quantile": q,
            "snapshot_seconds": timestamp,
            "gpu_model": model,
            "candidate_jobs": len(subset),
            "hp_jobs": int((subset.job_type == "HP").sum()),
            "spot_jobs": int((subset.job_type == "SPOT").sum()),
            "gpu_demand": float(subset.gpu_total.sum()),
            "gpu_capacity": c["gpu_capacity"],
            "gpu_demand_pct_of_capacity": 100 * float(subset.gpu_total.sum()) / c["gpu_capacity"],
            "cpu_demand": float(subset.cpu_total.sum()),
            "cpu_capacity": c["cpu_capacity"],
            "cpu_demand_pct_of_capacity": 100 * float(subset.cpu_total.sum()) / c["cpu_capacity"] if c["cpu_capacity"] else 0.0,
        })
    return pd.DataFrame(rows)


def run_experiments(nodes: pd.DataFrame, jobs: pd.DataFrame, capacity: Capacity) -> dict[str, pd.DataFrame]:
    main_rows, decision_rows, demand_rows, solver_rows = [], [], [], []
    def measure(frame, cap, policy, q, scenario):
        print(f"q={q:.2f}  {scenario}  {policy}", flush=True)
        start = perf_counter()
        if policy == "two_phase_milp":
            selected, info = solve_priority_first_milp(frame, cap)
        else:
            selected = greedy(frame, cap, policy)
        elapsed = perf_counter() - start
        if policy == "two_phase_milp":
            solver_rows.append(dict(snapshot_quantile=q, scenario=scenario, runtime_s=elapsed, **info))
        return selected, elapsed

    snapshots = []
    for index, (quantile, timestamp) in enumerate(snapshot_times(jobs), start=1):
        active = snapshot_candidates_at(jobs, timestamp)
        if active.empty:
            continue
        snapshots.append((quantile, timestamp, active))
        demand_rows.append(per_model_demand(active, capacity, quantile, timestamp))
        for policy in POLICIES:
            selected, elapsed = measure(active, capacity, policy, quantile, "main")
            if policy == "two_phase_milp":
                detail = active[[
                    "job_name", "gpu_model", "job_type", "gpu_total", "cpu_total", "remaining_gpu_hours", "remaining_seconds", "submit_time", "duration"
                ]].copy()
                detail["accepted"] = selected
                detail["snapshot_quantile"] = quantile
                detail["snapshot_seconds"] = timestamp
                decision_rows.append(detail)
            main_rows.append(dict(evaluate_policy(active, selected, policy, timestamp, capacity), runtime_s=elapsed))

    main = pd.DataFrame(main_rows)
    decisions = pd.concat(decision_rows, ignore_index=True) if decision_rows else pd.DataFrame()
    demand = pd.concat(demand_rows, ignore_index=True) if demand_rows else pd.DataFrame()


    # Capacity-scaling experiment on the 80th-percentile workload snapshot.
    stress_rows = []
    stress_q, stress_t, stress_jobs = next(s for s in snapshots if abs(s[0] - 0.80) < 1e-9)
    for scale in [1.0, 0.95, 0.9, 0.85, 0.8]:
        cap_s = scaled_capacity(capacity, scale)
        for policy in ["hp_first_fifo", "hp_first_longest", "two_phase_milp"]:
            selected, elapsed = measure(stress_jobs, cap_s, policy, stress_q, f"capacity_{int(scale*100)}pct")
            row = evaluate_policy(stress_jobs, selected, policy, stress_t, cap_s, scenario=f"capacity_{int(scale*100)}pct")
            row["runtime_s"] = elapsed
            row["capacity_scale_pct"] = scale * 100
            stress_rows.append(row)
    stress = pd.DataFrame(stress_rows)

    # Six sensitivity cases: fail the largest node of each GPU model at q=0.80.
    failure_rows = []
    for model in sorted(capacity):
        model_nodes = nodes[nodes.gpu_model == model].sort_values(
            ["gpu_capacity_num", "cpu_num"], ascending=[False, False]
        )
        failed_node = model_nodes.iloc[0]
        cap_f = capacity_without_node(nodes, capacity, failed_node.node_name)
        for policy in ["hp_first_fifo", "two_phase_milp"]:
            selected, elapsed = measure(stress_jobs, cap_f, policy, stress_q, f"failed_node_{model}")
            row = evaluate_policy(
                stress_jobs, selected, policy, stress_t, cap_f,
                scenario=f"failed_node_{model}",
            )
            row.update({
                "runtime_s": elapsed,
                "failed_gpu_model": model,
                "failed_node_name": str(failed_node.node_name),
                "failed_node_gpu_capacity": float(failed_node.gpu_capacity_num),
                "failed_node_cpu_capacity": float(failed_node.cpu_num),
                "failed_gpu_capacity_share_pct": 100.0 * float(failed_node.gpu_capacity_num) / capacity[model]["gpu_capacity"],
                "failed_cpu_capacity_share_pct": 100.0 * float(failed_node.cpu_num) / capacity[model]["cpu_capacity"],
            })
            failure_rows.append(row)
    failures = pd.DataFrame(failure_rows)

    solver = pd.DataFrame(solver_rows)
    summary = main.groupby("policy", as_index=False).agg(
        mean_runtime_s=("runtime_s", "mean"),
        snapshots=("snapshot_seconds", "nunique"),
        mean_accepted_jobs=("accepted_jobs", "mean"),
        mean_hp_accepted_jobs=("hp_accepted", "mean"),
        mean_spot_accepted_jobs=("spot_accepted", "mean"),
        mean_hp_remaining_gpu_hours=("hp_remaining_gpu_hours_admitted", "mean"),
        mean_spot_remaining_gpu_hours=("spot_remaining_gpu_hours_admitted", "mean"),
        mean_hp_remaining_gpu_hour_admission_pct=("hp_remaining_gpu_hour_admission_pct", "mean"),
        mean_spot_remaining_gpu_hour_admission_pct=("spot_remaining_gpu_hour_admission_pct", "mean"),
        mean_admitted_gpu_capacity_pct=("admitted_gpu_capacity_pct", "mean"),
        mean_admitted_cpu_capacity_pct=("admitted_cpu_capacity_pct", "mean"),
    )
    summary.to_csv(RESULTS / "summary.csv", index=False)
    main.to_csv(RESULTS / "policy_comparison.csv", index=False)
    decisions.to_csv(RESULTS / "milp_job_decisions.csv", index=False)
    demand.to_csv(RESULTS / "snapshot_demand_by_gpu_model.csv", index=False)
    solver.to_csv(RESULTS / "solver_diagnostics.csv", index=False)
    stress.to_csv(RESULTS / "capacity_stress.csv", index=False)
    failures.to_csv(RESULTS / "single_node_failure_analysis.csv", index=False)
    pd.DataFrame([
        {"gpu_model": model, **values} for model, values in capacity.items()
    ]).to_csv(RESULTS / "cluster_capacity_by_gpu_model.csv", index=False)

    input_hashes = {}
    for filename in DATA_FILES:
        file_path = DATA / filename
        digest = hashlib.sha256()
        with file_path.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
        input_hashes[filename] = {"sha256": digest.hexdigest(), "bytes": file_path.stat().st_size}

    metadata = {
        "dataset": "Alibaba ClusterData cluster-trace-v2026-spot-gpu",
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "input_files": input_hashes,
        "source_url": "https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu",
        "node_rows": int(len(nodes)),
        "job_rows": int(len(jobs)),
        "job_type_counts": jobs.job_type.value_counts().to_dict(),
        "gpu_models": sorted(capacity),
        "total_gpu_capacity": sum(v["gpu_capacity"] for v in capacity.values()),
        "total_cpu_capacity": sum(v["cpu_capacity"] for v in capacity.values()),
        "snapshot_quantiles": SNAPSHOT_QUANTILES,
        "snapshot_count": int(main.snapshot_seconds.nunique()),
        "snapshot_candidate_jobs": [int(len(s[2])) for s in snapshots],
        "candidate_sampling": "none; every job reconstructed as active at each selected timestamp is included",
        "snapshot_rule": "submit_time <= t < submit_time + observed duration; t is the selected submit_time quantile",
        "execution_start_assumption": "zero queueing delay: execution is assumed to start at submit_time because actual start times are not present in the supplied job table; snapshot candidate sets are counterfactual proxies, not verified active-job lists",
        "remaining_work_proxy": "gpu_request * worker_num * max(submit_time + duration - snapshot_time, 0) / 3600 GPU-hours",
        "snapshot_timestamps_hours": {str(q): float(t / 3600.0) for q, t in snapshot_times(jobs)},
        "capacity_abstraction": "pooled GPU and CPU capacity by exact GPU model; per-server fragmentation and topology are not modelled",
        "optimization": "two-phase priority-first binary MILP: maximize admitted remaining HP GPU-hours in Phase 1, then maximize Spot remaining GPU-hours over all HP choices within 1e-7 GPU-hours of each pool optimum in Phase 2",
        "baselines": ["FIFO", "HP-first FIFO", "HP-first longest-duration"],
        "stress_experiment": "80th-percentile snapshot with 100%, 95%, 90%, 85%, and 80% of measured pooled capacity",
        "failure_experiment": "remove the largest node (by GPU count, then CPU count) in each of six GPU-model pools at the 80th-percentile snapshot",
        "hp_tolerance_gpu_hours_per_pool": 1e-7,
        "timing": "One perf_counter call interval per policy and scenario, excluding data preparation, metrics and file IO",
        "solver": "SciPy milp / HiGHS; independent GPU-model subproblems; relative MIP gap tolerance 0.0; lexicographic HP then Spot",
        "status": "results generated from the uploaded CSV files from the official Alibaba ClusterData repository",
        "solver_optimality_summary": {
            "maximum_phase1_relative_mip_gap": float(solver.stage1_mip_gap.max()) if len(solver) else 0.0,
            "maximum_phase2_relative_mip_gap": float(solver.stage2_mip_gap.max()) if len(solver) else 0.0,
            "requested_relative_mip_gap": 0.0,
        },
        "limitations": [
            "offline snapshot reconstruction and remaining-work valuation use observed job completion times; this is an oracle benchmark, not an online policy",
            "pooled per-GPU-model capacity ignores per-server fragmentation and topology",
            "no preemption, checkpointing, queueing delay, SLO violation, or online duration prediction",
            "capacity scaling is a synthetic stress test, not a separate production trace",
            "single-node failures remove pooled node capacity and do not simulate network or placement effects",
        ],
    }
    (RESULTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    make_figures(summary, main, stress, failures, demand)
    return {
        "main": main, "summary": summary, "decisions": decisions,
        "demand": demand, "solver": solver, "stress": stress, "failures": failures,
    }


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)


def make_figures(summary: pd.DataFrame, main: pd.DataFrame, stress: pd.DataFrame,
                 failures: pd.DataFrame, demand: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    labels = {
        "fifo": "FIFO",
        "hp_first_fifo": "HP-first FIFO",
        "hp_first_longest": "HP-first longest-remaining-time",
        "two_phase_milp": "Two-phase MILP",
    }
    order = [p for p in POLICIES if p in set(summary.policy)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    s = summary.set_index("policy").loc[order]
    y_labels = [labels[p] for p in order]
    hp_bars = axes[0].barh(y_labels, s.mean_hp_remaining_gpu_hours / 1e6, color="#315a8a")
    axes[0].set_xlabel("Million remaining GPU-hours")
    axes[0].set_title("High-priority work retained")
    axes[0].bar_label(hp_bars, fmt="%.3f", padding=3, fontsize=8)
    spot_bars = axes[1].barh(y_labels, s.mean_spot_remaining_gpu_hours / 1e3, color="#d18b36")
    axes[1].set_xlabel("Thousand remaining GPU-hours")
    axes[1].set_title("Spot work admitted")
    axes[1].bar_label(spot_bars, fmt="%.3f", padding=3, fontsize=8)
    for ax in axes:
        ax.invert_yaxis()
        ax.margins(x=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.22, linewidth=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "policy_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    milp_rows = main[main.policy == "two_phase_milp"].sort_values("snapshot_hours")
    ax.plot(milp_rows.snapshot_hours, milp_rows.hp_remaining_gpu_hour_admission_pct,
            marker="o", linewidth=2, label="HP GPU-hour admission")
    ax.plot(milp_rows.snapshot_hours, milp_rows.spot_remaining_gpu_hour_admission_pct,
            marker="s", linewidth=2, label="Spot GPU-hour admission")
    ax.set_xlabel("Snapshot time (hours from trace start)")
    ax.set_ylabel("Admitted remaining GPU-hours / demand (%)")
    ax.set_title("Priority-aware admission across proxy snapshots")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "admission_across_snapshots.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for policy in ["hp_first_fifo", "hp_first_longest", "two_phase_milp"]:
        group = stress[stress.policy == policy].sort_values("capacity_scale_pct")
        ax.plot(group.capacity_scale_pct, group.spot_remaining_gpu_hours_admitted,
                marker="o", linewidth=2, label=labels[policy])
    ax.set_xlabel("Available GPU and CPU capacity (% of measured inventory)")
    ax.set_ylabel("Admitted remaining Spot GPU-hours")
    ax.set_title("Capacity stress test at the 80th-percentile snapshot")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "capacity_stress.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    milp_fail = failures[failures.policy == "two_phase_milp"].copy()
    ax.barh(milp_fail.failed_gpu_model, milp_fail.failed_gpu_capacity_share_pct, color="#688c73")
    ax.set_xlabel("Share of that GPU-model pool removed (%)")
    ax.set_title("Largest-node capacity loss by GPU-model pool")
    ax.invert_yaxis()
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "single_node_failure.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Capacity-demand heatmap for all models and snapshots, saved as a compact figure.
    pivot = demand.pivot(index="gpu_model", columns="snapshot_quantile", values="gpu_demand_pct_of_capacity")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    image = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xticks(range(len(pivot.columns)), [f"{int(q*100)}%" for q in pivot.columns])
    ax.set_xlabel("Submission-time quantile")
    ax.set_title("Nominal GPU request pressure by model and snapshot")
    fig.colorbar(image, ax=ax, label="Demand / capacity (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "gpu_model_demand_heatmap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    nodes, jobs = load_data()
    capacity = cluster_capacity(nodes)
    outputs = run_experiments(nodes, jobs, capacity)
    summary = outputs["summary"].set_index("policy")
    solver = outputs["solver"]
    milp = summary.loc["two_phase_milp"]
    fifo = summary.loc["fifo"]
    longest = summary.loc["hp_first_longest"]
    hp_delta = milp.mean_hp_remaining_gpu_hours - fifo.mean_hp_remaining_gpu_hours
    spot_delta = milp.mean_spot_remaining_gpu_hours - fifo.mean_spot_remaining_gpu_hours
    hp_heuristic_delta = milp.mean_hp_remaining_gpu_hours - longest.mean_hp_remaining_gpu_hours
    candidate_counts = outputs["main"].query("policy == 'two_phase_milp'").candidate_jobs
    report = [
        "PRIORITY-AWARE GPU ADMISSION CONTROL - EXPERIMENT REPORT",
        "==========================================================",
        f"Loaded {len(nodes):,} GPU nodes and {len(jobs):,} job records.",
        f"Inventory: {sum(v['gpu_capacity'] for v in capacity.values()):,.0f} GPUs, "
        f"{sum(v['cpu_capacity'] for v in capacity.values()):,.0f} vCPUs, "
        f"{len(capacity)} exact GPU models.",
        f"Job classes: {int((jobs.job_type == 'HP').sum()):,} HP, "
        f"{int((jobs.job_type == 'SPOT').sum()):,} Spot.",
        f"Eight proxy snapshots; {candidate_counts.min():,}-{candidate_counts.max():,} candidates each; no sampling.",
        "Assumption: zero queueing delay (submit_time is used as proxy execution start).",
        "",
        "Mean admission results across eight snapshots (unweighted mean):",
        outputs["summary"][[
            "policy", "mean_hp_remaining_gpu_hour_admission_pct",
            "mean_spot_remaining_gpu_hour_admission_pct",
            "mean_hp_remaining_gpu_hours", "mean_spot_remaining_gpu_hours",
            "mean_accepted_jobs", "mean_runtime_s"
        ]].to_string(index=False, float_format=lambda value: f"{value:,.3f}"),
        "",
        f"Two-phase MILP vs FIFO: HP work {hp_delta:+,.1f} GPU-h "
        f"({hp_delta / fifo.mean_hp_remaining_gpu_hours * 100:+.2f}%); "
        f"Spot work {spot_delta:+,.1f} GPU-h "
        f"({spot_delta / fifo.mean_spot_remaining_gpu_hours * 100:+.2f}%).",
        f"Two-phase MILP vs HP-first longest-remaining-time: "
        f"{hp_heuristic_delta:+,.2f} HP GPU-h ({hp_heuristic_delta / longest.mean_hp_remaining_gpu_hours * 100:+.5f}%).",
        f"Maximum solver relative MIP gaps: Phase 1 {solver.stage1_mip_gap.max():.8g}; "
        f"Phase 2 {solver.stage2_mip_gap.max():.8g}; requested tolerance 0.0.",
        "",
        "Generated results/ CSV and JSON files plus figures/ PNG files.",
    ]
    report_text = "\n".join(report)
    print(report_text)
    (RESULTS / "console_output.txt").write_text(report_text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
