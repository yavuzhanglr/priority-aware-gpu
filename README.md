# Priority-aware GPU admission control

This Optimization Theory project compares three scheduling rules with a two-phase mixed-integer linear program (MILP). Using Alibaba's Spot GPU trace, it asks how much high-priority (HP) work a cluster can admit and how much Spot work still fits under its GPU and CPU limits.

## Run the experiments

**Only `src/main.py` needs to be run.** It imports the other two source files, runs all experiments and generates the tables and figures.

Use Python 3.12 (tested with 3.12.16). Open a terminal in the extracted repository folder containing `requirements.txt`. A Python virtual environment is recommended. Install the dependencies once per environment.

```bash
python -m pip install -r requirements.txt
```

To run the full experiment, execute this command from the same folder.

```bash
python src/main.py
```

The solver runs on the CPU through SciPy and HiGHS. Both input CSVs are included, so once the dependencies are installed you can run offline. If an input file is missing, the script tries to download it from Alibaba's repository.

The terminal shows progress for each policy and scenario. Some MILP solves take longer than others. The 120-second time limit applies to each solver call. A timeout stops the run with an error.

### Where to find the results

The first run creates `results/` and `figures/`. Later runs overwrite the generated files. The repository excludes both folders from Git.

| Output | Contents |
|---|---|
| `results/summary.csv` | Mean results for all four policies, corresponding to Table II |
| `results/policy_comparison.csv` | Per-snapshot admission metrics and runtimes in seconds |
| `results/milp_job_decisions.csv` | Individual MILP admission decisions |
| `results/solver_diagnostics.csv` | Solver status, MIP gaps and HP objective checks |
| `results/cluster_capacity_by_gpu_model.csv` | Inventory totals for Table I |
| `results/snapshot_demand_by_gpu_model.csv` | Demand by GPU model and snapshot |
| `results/capacity_stress.csv` | Results at 100%, 95%, 90%, 85% and 80% capacity |
| `results/single_node_failure_analysis.csv` | Results after removing the largest node in each pool in turn |
| `results/run_metadata.json` | Input hashes, software versions and experiment settings |
| `results/console_output.txt` | Summary printed at the end of the run |
| `figures/` | Five PNG plots covering policies, snapshots, GPU demand, capacity scaling and node loss |

### Optional tests

After the main run finishes, run the following command. One test reads the generated `results/summary.csv`, so the order matters.

```bash
python tests/test_model.py
```

The 11 tests include a case where changing HP jobs allows more Spot work and a comparison against exhaustive search on 80 small instances.

## Expected results

The percentages below are the mean shares of remaining GPU-hour demand admitted across eight snapshots. Each snapshot has equal weight.

| Policy | HP work admitted | Spot work admitted |
|---|---:|---:|
| FIFO | 87.669% | 79.933% |
| HP-first FIFO | 87.690% | 68.416% |
| HP-first longest remaining time | 97.188% | 68.432% |
| Two-phase MILP | 97.189% | 68.432% |

Compared with FIFO, the MILP admitted **11.65% more HP GPU-hours** and **17.96% fewer Spot GPU-hours** on average. The HP-first longest-remaining-time rule came within 40.99 HP GPU-hours of the MILP on average.

### Reproduce the runtime comparison

Table III reports the desktop run on an AMD Ryzen 7 7800X3D with 32 GB of RAM. Median runtime was 908.99 ms for the MILP and 5.31 ms for HP-first longest remaining time. The original desktop CSV is preserved in `reference/desktop_run.csv`. The optimizer never reads this file. After running the experiment, compare your output with Table III using the following Python snippet.

```python
import pandas as pd

for path in ["reference/desktop_run.csv", "results/policy_comparison.csv"]:
    df = pd.read_csv(path)
    print(path)
    print((df.groupby("policy").runtime_s.agg(["median", "mean", "max"]) * 1000).round(2))
```

The output is in milliseconds. Timing includes policy sorting or model construction and solving. It excludes data preparation, evaluation and file output. Runtime varies by machine and run.

## How the model works

- [main.py](src/main.py) reads the [raw data](data/raw/), builds eight snapshots at submission-time percentiles 20 through 90 in steps of 10, runs the experiments and plots the results.
- [heuristics.py](src/heuristics.py) implements FIFO, HP-first FIFO and HP-first longest remaining time. Each policy accepts a job if both resource requests fit.
- [optimization.py](src/optimization.py) solves each GPU model's admission problem independently. Phase 1 maximizes HP work. Phase 2 maximizes Spot work while keeping the HP total within 0.0000001 GPU-hours of the best value for that pool. The specific HP jobs may change.

The [dataset](data/README.md) contains 466,867 jobs and 4,278 nodes with 10,412 GPUs across six models. The model assumes that each worker requests the listed GPU and CPU quantities. It multiplies each request by the worker count and admits or rejects the entire job.

The experiment assumes jobs start at submission and uses recorded durations to estimate remaining work. A job's value equals its requested GPU count times its remaining hours. The results describe offline admission decisions. They do not measure actual GPU utilization or throughput. Pooling capacity by GPU model also leaves out individual server placement and fragmentation.

## Citation

Please cite the Alibaba dataset and its associated research when using the trace. The associated GFS paper studies predictive Spot-instance management and preemption-aware scheduling; this repository is a separate, deliberately simplified admission-control optimization benchmark.

- Alibaba ClusterData, [Spot GPU trace README](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu).
- J. Duan et al., "GFS: A Preemption-aware Scheduling Framework for GPU Clusters with Predictive Spot Instance Management," *Proc. ACM ASPLOS 2026*, vol. 1, pp. 117-131, doi: [10.1145/3760250.3762231](https://doi.org/10.1145/3760250.3762231).
- SciPy documentation, [`scipy.optimize.milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).

## Generative AI use

The author formulated the mathematical model and ran the Python implementation locally on the project dataset. Generative AI tools assisted with the lexicographic extension, Python implementation and debugging, and manuscript drafting and formatting. The implementation generated the reported numerical results and experimental figures. The author takes responsibility for the final methodology, implementation, results, and conclusions.
