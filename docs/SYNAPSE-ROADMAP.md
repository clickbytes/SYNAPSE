# Dependency-ordered research graph

Milestones below are planning labels, not reserved ResearchGraph IDs or promises of positive results. Allocate native IDs only when creating records; one question per scientific iteration. Initial formulation is the existing Q-0001/T-0001 after native initialization.

| Milestone | Depends on | Output and gate |
|---|---|---|
| M00 Setup / literature | none | Clean named clone, approved scope, source records and competitor map; no claims of novelty |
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

For each iteration: question -> prediction and falsifier -> commit preregistration -> run -> retain raw data -> independent review -> record claims and decision -> regenerate and validate -> author release approval. If local GPU/NPU or wall power measurement is unavailable, mark the capability missing rather than fabricating a baseline.
