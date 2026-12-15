# Dependency-ordered research graph

Milestones below are planning labels, not reserved ResearchGraph IDs or promises of positive results. Allocate native IDs only when creating records; one question per scientific iteration. Initial formulation is the existing Q-0001/T-0001 after native initialization.

| Milestone | Depends on | Output and gate |
|---|---|---|
| M00 Setup / literature | none | Clean named clone, approved scope, source records and [candidate reference systems](SYNAPSE-REFERENCES.md). Novelty remains a separate research question. |
| M01 Physical reference | M00 | Frozen manifest; repeat CPU/GPU prefill, decode, memory and latency benchmarks; record capability, failures, measurement uncertainty |
| M02 Analytical bounds | M01 | Roofline and traffic bounds cross-checked against synthetic fixtures; measured vs modeled separated |
| M03 Reference simulator | M02 | Reproduce an external published case (LLMCompass or alternative), pin version; compare held-out CPU/GPU traces, publish residuals |
| M04 Genome / legal space | M02,M03 | Typed components, compatibility/area/power/bandwidth constraints; deterministic canonical candidate IDs; invalid candidates rejected |
| M05 Random baseline | M04 | Budgeted seeded random search, candidate archive, reference Pareto set |
| M06 Evolution/Bayesian | M05 | Same workload, legal space and evaluation/time budget; multiple seeds, report cost of optimization |
| M07 RL | M05 | State/action/reward, action masks, terminal constraints, training cost; compare against M06 and M05 |
| M08 Co-design | M05 | Test scheduling, quantization, prefill/decode sharing or separation, KV residency, MoE/sparsity/speculative decode |
| M09 Memory / interconnect | M04,M08 | Compare conventional vs PIM/near-memory, contention, scaling, ECC, power and cost |
| M10 Physics/economics | M03,M09 | Area/energy/thermal and BOM/NRE/yield sensitivity; common technology assumptions |
| M11 Independent review | M06,M07,M10 | Frozen holdout workloads, independent model, uncertainty propagation, ablation, red-team reward hacking |
| M12 Pareto decision | M11 | Accept/reject/refine bounded hypothesis; no architecture declared universally optimal |
| M13 RTL/FPGA | M12 | Validate only promising components; separately measure FPGA, estimate ASIC with explicit limits |
| M14 Report | all relevant | Reproducible artifacts, positive and negative findings, author-approved release |

M06 and M07 are experiments rather than mandatory implementation paths. RL may lose. At M03 register calibration targets (e.g. latency median relative error <=10%, energy <=20% where measured) and held-out selection before fitting. Treat thresholds as proposals until approved. Do not extrapolate calibrated error to unseen architectures. Use wall time and number of high-fidelity evaluations as separate search budgets. Reserve compute and disk budgets before running.

## Candidate tool boundaries

| Candidate | Reproduction or integration question | Evidence needed before use for SYNAPSE |
|---|---|---|
| LLMCompass | Can the external decode figure and its full result grid be reproduced? | Pinned dependencies, resource budget and expected numerical or figure comparison. Match the simulator's workload and target to a separately measured reference before local calibration. [S-0010](../sources/S-0010.md) |
| Timeloop and Accelergy | Can one mapping exercise reproduce execution and access accounting and compare modeled energy inputs? | Compatible simulator and plugin versions, pinned mapping search budget and independently checked outputs. [S-0011](../sources/S-0011.md) |
| Ramulator | Can the DRAM command sequence for a controlled case meet the registered timing rules? | Suitable request stream, memory technology and validation target. A local bandwidth observation alone cannot identify the model's address mapping or queue behavior. [S-0012](../sources/S-0012.md) |
| Accel-Sim | Can one GPU trace and its matching configuration reproduce a kernel-level result? | Exact trace, binary, target configuration and toolchain. Evaluate the available Linux trace environment and distinguish the RTX 3070 example from the workstation's RTX 3070 Ti. [S-0013](../sources/S-0013.md) |
| ArchGym | Does a common interface improve a comparison of search methods enough to justify integration? | First establish a cost model, legal space and independently counted evaluation budget. Verify the consumed trace and preserve raw history and optimizer overhead. [S-0014](../sources/S-0014.md) |
| gem5 | Will CPU or memory-hierarchy timing detail change a decision after analytical and physical checks? | Start with a pinned integration case, then justify the CPU and memory model and calibrate it on held-out workloads. The documented AMD GPU configuration does not establish a model of the local NVIDIA GPU. [S-0015](../sources/S-0015.md) |

For each iteration: question -> prediction and falsifier -> commit preregistration -> run -> retain raw data -> independent review -> record claims and decision -> regenerate and validate -> author release approval. If local GPU/NPU or wall power measurement is unavailable, mark the capability missing rather than fabricating a baseline.
