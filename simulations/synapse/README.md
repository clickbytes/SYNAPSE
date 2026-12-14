# SYNAPSE simulation model

Scope: derive physically constrained performance bounds for inference and progress to independently calibrated models. No completed simulator or validated architecture exists yet.

Start with the standard-library reference function in ../../synapse.py (`estimate`): dense batch-1 decode, one full read of packed weights per output token, decimal GB, chosen sustainable bandwidth utilization. It omits KV cache, metadata, compute limits, latency, host overhead, interconnect and quality. It is an upper bound *only for the stated memory traffic model*, not a universal bound on alternative architectures. The smoke fixture checks arithmetic, not hardware.

Next implement typed genome, workload trace, L0 traffic and compute bounds, L1 queues/memory/interconnect, calibrated error model. Prefer adapters over reimplementing proven tools. Each model documents question, inputs, units, command, source and checks. Separate simulated results from empirical support and use sensitivity/holdout tests. See ../../docs/SYNAPSE-RESEARCH.md.
