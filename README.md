# Priority-Aware GPU Admission Control in Heterogeneous AI Clusters

**Project:** *Priority-Aware Admission Control for Spot GPU Workloads in Heterogeneous AI Clusters: A Trace-Driven Two-Phase MILP Study*

This repository contains a trace-driven mixed-integer optimization study using Alibaba's public `cluster-trace-v2026-spot-gpu` dataset. It compares FIFO and priority-aware admission heuristics with a two-phase, per-GPU-model MILP for selecting high-priority (HP) and opportunistic Spot jobs under GPU and CPU capacity limits.

## Main finding

Across eight selected trace-time snapshots, the two-phase MILP admitted **97.19% of HP remaining-GPU-hour proxy demand**, compared with **87.67% for FIFO**. This improvement came with lower Spot admission: **68.43% versus 79.93%** for FIFO. Most importantly, a simple HP-first, longest-remaining-time heuristic achieved **97.188%** HP admission, within approximately **0.0007% relative** of the MILP's admitted HP GPU-hours. The longest-remaining-time baseline comes within 40.99 HP GPU-hours of the MILP on average.

All percentages are unweighted arithmetic means across the eight snapshots. "Remaining GPU-hours" is a proxy computed from the supplied submission time and duration fields; it is not measured GPU utilization or a scheduler-reported remaining-runtime metric.

## Reproduce the experiments

The following versions were used for the experiments. The solver runs on the CPU.

| Component | Verified version |
|---|---:|
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| Matplotlib | 3.10.8 |


Run these commands from the repository root.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python src/main.py
```

The two source CSVs are included in `data/raw/`, so the run does not need an internet connection. If either file is absent, `src/main.py` attempts to download it from the official Alibaba ClusterData GitHub repository.

Run the tests **after** the main experiment. They check the generated summary, the HP tie case and the comparison with exhaustive search on 80 small instances reported in the paper.

```bash
python tests/test_model.py
```

The main script creates `results/` and `figures/` on each fresh checkout. Start with `results/summary.csv` for the comparison in Table II. The run metadata records the input CSV SHA-256 hashes and the Python/package versions used. No random sampling or random-number generation is used by the experiment.

## Dataset

Source: [Alibaba ClusterData - Traces for AI jobs leveraging spot GPU resources](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu).

The supplied CSV files contain:

- `node_info_df.csv`: 4,278 GPU nodes, six exact GPU models, 10,412 GPUs, and 632,636 vCPUs in aggregate.
- `job_info_df.csv`: 466,867 job records: 415,713 HP and 51,154 Spot.
- Job resource requests are aggregated as `gpu_request * worker_num` and `cpu_request * worker_num`, assuming each worker requests the listed quantities.

The original files are retained in `data/raw/`. Their source schema and field definitions are described in the official dataset README.

## Important modelling assumption: submission time is not execution start time

The public job table provides `submit_time` (the time a job requests resources) and `duration`, but it does **not** provide an observed execution start time in the fields used here. To construct repeatable snapshot candidate sets, this project makes a **zero-queueing-delay assumption** and treats `submit_time` as a proxy start time. At snapshot time `t`, a record is included when

```text
submit_time <= t < submit_time + duration
```

The nominal remaining time is `submit_time + duration - t`. This creates an **offline counterfactual snapshot benchmark**, not a verified reconstruction of which jobs were actually running in the production cluster. The duration is known retrospectively, so the method is an oracle-style benchmark and is not an online scheduler.

Eight timestamps are selected at the 20th, 30th, ..., 90th percentiles of the job submission-time distribution. Every job satisfying the proxy interval is included; there is **no job subsampling or per-snapshot candidate cap**. Each snapshot contains 5,349 to 6,445 candidate jobs.

## Optimization model

Jobs are indivisible binary admission decisions. GPU and CPU capacities are pooled separately for each exact GPU model; a job cannot consume capacity from another model.

For job `i`:

- `g_i = gpu_request_i * worker_num_i`
- `c_i = cpu_request_i * worker_num_i`
- `h_i = g_i * nominal_remaining_seconds_i / 3600`
- `x_i = 1` if the job is selected, otherwise `0`.

For each GPU model, the two-phase method is:

1. **HP phase:** maximize the sum of HP `h_i` subject to the model's pooled GPU and CPU capacities.
2. **Spot phase.** Maximize Spot work under the same CPU and GPU constraints, allowing both classes to change. Each pool must retain at least its phase-one objective minus 0.0000001 GPU-hours. A post-solve check allows an additional 0.00000001 for floating-point arithmetic.

The two objectives are ordered lexicographically. GPU models have independent capacities, so each can be solved separately. SciPy calls HiGHS with a zero relative MIP gap target and a 120-second limit per solve. A failed solve raises an error.

In `src/optimization.py`, the first solve uses HP jobs only. The second solve includes all jobs, with zero objective weight for HP jobs. A separate constraint protects the HP total. SciPy minimizes the negative of each objective.

For example, two HP jobs worth 10 each may require two GPUs and one GPU respectively. With two GPUs available, choosing the smaller job leaves one GPU for Spot at the same HP value. The tests check this case in both input orders and compare 80 seeded small instances against exhaustive enumeration.

## Baselines and experiments

Baselines use the same candidate sets and model-specific capacities:

- **FIFO:** all jobs ordered by submission time.
- **HP-first FIFO:** HP jobs before Spot jobs, then FIFO within each class.
- **HP-first longest-remaining-time:** HP jobs before Spot jobs; within each class, jobs are ordered by descending nominal remaining time.

The experiment suite includes:

1. Main policy comparison across eight snapshots.
2. Capacity stress at the 80th-percentile snapshot with both GPU and CPU capacity scaled to 100%, 95%, 90%, 85%, and 80% of inventory.
3. A pooled-capacity sensitivity test that removes the largest node from each of the six GPU-model pools in turn.
4. GPU-model request-pressure summaries across snapshots.

## Results at a glance

| Policy | HP remaining-GPU-hour demand admitted | Spot remaining-GPU-hour demand admitted | Mean jobs selected |
|---|---:|---:|---:|
| FIFO | 87.67% | 79.93% | 4,643.3 |
| HP-first FIFO | 87.69% | 68.42% | 4,643.5 |
| HP-first longest-remaining-time | 97.188% | 68.43% | 4,650.6 |
| Two-phase MILP | **97.189%** | 68.43% | 4,648.5 |

The MILP improved HP remaining GPU-hours over FIFO by 580,140 GPU-hours on average (+11.65%), while Spot remaining GPU-hours fell by 743 GPU-hours (-17.96%). The HP-first longest-remaining-time heuristic was nearly indistinguishable from the MILP on the HP objective.

At 80% of measured capacity in the 80th-percentile snapshot, the MILP admitted 95.13% of HP remaining GPU-hour demand and 46.26% of Spot remaining GPU-hour demand.

## Runtime and verification

`runtime_s` measures a single policy call with `time.perf_counter()`, including sorting or model construction and solving. Snapshot construction, reporting and file writes are excluded. Compare the median and individual snapshots alongside the mean because a single difficult solve can dominate it. Timings vary across runs.

`src/main.py` prepares the trace, runs the scenarios and plots the results. The greedy policies live in `src/heuristics.py`. Diagnostics include per-stage statuses, maximum gaps, final HP work, the HP target and the count of HP admission decisions changed in phase two. All five capacity scenarios and six node-loss scenarios use the 80th-percentile snapshot.

In the first run, median runtime was 736.63 ms for the MILP and 3.50 ms for HP-first longest. The solver reported zero gaps for optimal solves. The tie test checks that Phase 2 can switch HP jobs to admit additional Spot work.

The two input tables for the runtime comparison in Table III are archived in `reference/first_run.csv` and `reference/verification_run.csv`. The published verification run used Debian 13 on an AMD EPYC 9V45 with 9 logical CPUs and 9.73 GiB RAM visible to the operating system. The following Python snippet prints runtime statistics in milliseconds for each archived run.

```python
import pandas as pd
for name in ["first_run", "verification_run"]:
    df = pd.read_csv(f"reference/{name}.csv")
    print(df.groupby("policy").runtime_s.agg(["median", "mean", "max"]) * 1000)
```

## Output files

`python src/main.py` regenerates:

### `results/`

- `summary.csv`: unweighted mean policy metrics across snapshots.
- `policy_comparison.csv`: every policy's result at each snapshot.
- `milp_job_decisions.csv`: per-job MILP selection decisions by snapshot.
- `snapshot_demand_by_gpu_model.csv`: nominal requests relative to GPU-model capacity.
- `solver_diagnostics.csv`: solver status and MIP gaps for both phases.
- `capacity_stress.csv`: 100%, 95%, 90%, 85%, and 80% capacity scenarios.
- `single_node_failure_analysis.csv`: largest-node capacity-loss sensitivity.
- `cluster_capacity_by_gpu_model.csv`: GPU and CPU inventory totals.
- `run_metadata.json`: data, snapshot, solver, and limitation metadata.
- `console_output.txt`: concise run summary.

### `figures/`

- `policy_comparison.png`
- `admission_across_snapshots.png`
- `capacity_stress.png`
- `single_node_failure.png`
- `gpu_model_demand_heatmap.png`

The IEEE manuscript and graphical abstract are separate submission artifacts and are not part of this code repository.

## Limitations

- Submission time is used as a proxy execution start because actual start times are unavailable in the selected job table. The candidate snapshots are counterfactual and rely on a zero-queue assumption.
- Observed durations are used to estimate nominal remaining GPU-hours, introducing future information; the results are offline/oracle-style.
- GPU and CPU capacity is pooled by exact GPU model. Per-server fragmentation, placement, memory, interconnect, topology, and multi-node feasibility are not modelled.
- The model admits or rejects whole jobs; it does not model preemption, checkpointing, queueing delay, deadlines, measured SLO violations, or duration prediction.
- Capacity scaling is synthetic. Node-loss scenarios subtract node capacity from a pooled model rather than rescheduling onto explicit surviving servers.
- GPU-hour admission measures the amount of nominal GPU-work selected by the model; it is not a measurement of real GPU utilization, execution throughput, or SLO compliance.

## Citation

Please cite the Alibaba dataset and its associated research when using the trace. The associated GFS paper studies predictive Spot-instance management and preemption-aware scheduling; this repository is a separate, deliberately simplified admission-control optimization benchmark.

- Alibaba ClusterData, [Spot GPU trace README](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu).
- J. Duan et al., "GFS: A Preemption-aware Scheduling Framework for GPU Clusters with Predictive Spot Instance Management," *Proc. ACM ASPLOS 2026*, vol. 1, pp. 117-131, doi: [10.1145/3760250.3762231](https://doi.org/10.1145/3760250.3762231).
- SciPy documentation, [`scipy.optimize.milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).

## Generative AI use

The author formulated the mathematical model and ran the Python implementation locally on the project dataset. Generative AI tools assisted with the lexicographic extension, Python implementation and debugging, and manuscript drafting and formatting. The implementation generated the reported numerical results and experimental figures. The author takes responsibility for the final methodology, implementation, results, and conclusions.
