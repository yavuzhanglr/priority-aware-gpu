# Dataset files

The CSV files in `raw/` are from Alibaba ClusterData's public `cluster-trace-v2026-spot-gpu` dataset:

- `node_info_df.csv`
- `job_info_df.csv`

Official source and schema: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu

The selected job columns define `cpu_request` and `gpu_request` per job request and `worker_num` as the number of requested instances. This project calculates total resource requests by multiplying each per-job request by `worker_num`.

The public job table includes request submission timestamps and durations, but the fields used here do not provide actual execution start timestamps. Accordingly, the project makes an explicitly labelled zero-queueing-delay assumption when constructing nominal snapshot candidates.


## Redistribution and attribution

The two original CSV files are included in this repository to make the experiment reproducible without an additional download. They are provided as copies of the public Alibaba ClusterData release; this project does not claim ownership of or grant a separate license to the dataset. Consult the official source for its current terms and updates, and cite the associated GFS paper when using the trace:

J. Duan et al., “GFS: A Preemption-aware Scheduling Framework for GPU Clusters with Predictive Spot Instance Management,” *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS 2026)*, 2026, doi: 10.1145/3760250.3762231.
