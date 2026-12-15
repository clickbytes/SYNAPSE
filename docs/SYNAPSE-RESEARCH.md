# SYNAPSE research charter

**Mission:** discover physically plausible and economically relevant alternatives for consumer AI inference, beginning with reproducible CPU/GPU measurements and proceeding through hardware/software co-design, calibrated simulation and multiobjective design-space exploration. The output may be a novel architecture, a simpler existing design, or a documented negative result.

## Scientific architecture

```mermaid
flowchart TD
  A[Physical CPU / GPU baselines] --> C[Calibrate and validate]
  B[Workload traces and quality tests] --> C
  D[Hardware genome and constraints] --> E[Multi-fidelity simulator]
  C --> E
  E --> F[Random / evolutionary / Bayesian / RL search]
  F --> G[Candidate archive]
  G --> E
  G --> H[Independent holdout and uncertainty]
  H --> I[Pareto set]
  I --> J[RTL / FPGA validation]
  H --> K[Reject or refine]
  J --> L[ResearchGraph evidence and decisions]
  K --> L
  L --> B
```

## Domain boundaries

| Area | Responsibility |
|---|---|
| benchmarks/ | Host inventory, CPU/GPU operators, LLM prefill/decode, power measurements |
| simulations/synapse/ | Analytical, event, cycle models and external simulator adapters |
| optimization/ | Legal architecture generation, random/evolutionary/Bayesian/RL policies and Pareto selection |
| experiments/ | Frozen manifests, evaluation budgets, schemas, run provenance |
| analysis/ | Reproducible statistics, tables and figures tied to records |
| data/ | Input provenance and checksums, small approved datasets |
| proofs/ | Formal derivations and counterexamples |
| ResearchGraph | Stable scientific records, review, versioning, release and publication |

## Hardware design space

Factor architecture into composable, compatible dimensions: scalar/vector/tensor execution; systolic/SIMT/dataflow; SRAM/DDR/LPDDR/GDDR/HBM/near-memory/PIM; static/dynamic graph schedules; ring/mesh/crossbar/hierarchy; monolithic/chiplets/modules; quantization and accumulation formats; power domains and clocking. Include standard CPU/GPU/SoC and non-PIM designs as controls. Never equate an unlimited parameter range with physically buildable hardware. Each component has technology-specific limits and provenance. Distinguish storage capacity, sustainable bandwidth and internal traffic at every hierarchy. Include serial dependencies, queueing, contention, synchronization, conversion, ECC, DMA and host overhead.

Search objectives: latency (TTFT, TPOT and tail latency), throughput, joules/token at consistent measurement boundary, cost including NRE amortization and yield assumptions, volume, acoustic/thermal limits, memory capacity, quality and flexibility. Use hard constraints for correctness, capacity and physical feasibility before scalar rewards. Pareto comparisons must use uncertainty intervals and a fixed workload mix.

## Architecture and workload controls

Prefill and decode can compete for time on a shared device, and a shared scheduler can limit that interference by admitting bounded prefill chunks into batches with ongoing decodes. A split can provision the phases independently and introduces a handoff for model state. Begin by testing whether mixed requests materially delay observed token delivery on the selected reference. Replay a frozen arrival trace for an optimized shared scheduler and its bounded-chunk alternative, holding the model, precision, output-quality rule and hardware budget fixed. Keep an isolated-request control to expose effects that also occur without interference. Retain every offered request, including failures, and use the same attainment rule for queueing, client TTFT, individual delivery intervals where observable and end-to-end goodput. A later split comparison must also account for retained state, duplicated weights, handoff and energy. Record where handoff occurs relative to first delivery and subsequent token gaps. [DistServe](../sources/S-0031.md) [Sarathi-Serve](../sources/S-0032.md)

Static stream scheduling is a separate candidate mechanism. The first-generation Tensor Streaming Processor provides a reported silicon example in which SRAM placement and producer-consumer timing affect a fixed image workload. A future control can keep arithmetic and numerical quality fixed while holding out workload shapes and increasing active state past local memory capacity. Include schedule generation, movement and synchronization at their declared boundaries before transferring a locality result to LLM inference. [S-0029](../sources/S-0029.md)

The CENT study provides a PIM/near-memory and CXL design to examine. Its modeled internal bank bandwidth and its physical A100 reference's external memory bandwidth describe different interfaces. A fair comparison must account for the selected operation, batch and precision as well as local bank activity, host work and inter-device communication. A targeted test could hold the model and quality fixed while reducing bytes across one chosen interface. If the reduced traffic does not improve the preregistered latency or energy objective after synchronization, communication and control costs, the proposed movement advantage remains unsupported for that workload. CENT's full published artifact workflow exceeds the current short working block. [S-0026](../sources/S-0026.md)

The draft reference workload includes a dense grouped-query candidate. Preserve a model of state size and access pattern that can later express other choices. Latent attention can store a compressed KV representation plus a positional key, changing the per-token state slope. A selective state space recurrence can update fixed-size state at fixed model dimensions without accessing a growing table of past keys and values. Treat these as separate model families. Compare hardware within each family at matched model dimensions, precision, workload and measurement boundaries, with verified model quality. Use a held-out family to test whether a finding survives a change in state layout before generalizing it. [Grouped-query attention](../sources/S-0017.md) [Latent attention](../sources/S-0027.md) [Selective state spaces](../sources/S-0028.md)

## Fidelity ladder

L0 analytical bounds; L1 discrete-event/trace model; L2 detailed memory/network/cycle simulation; L3 RTL/synthesis/area/timing/power estimates; L4 physical FPGA component validation. Label every output with fidelity and evidence type. FPGA does not by itself establish ASIC cost or power.

## External tools — candidates, not mandatory dependencies

- llama.cpp: https://github.com/ggml-org/llama.cpp — physical model benchmark.
- LLMCompass: https://github.com/PrincetonUniversity/LLMCompass — architecture model reference/reproduction candidate.
- ArchGym: https://arxiv.org/abs/2306.08888 — search methodology.
- Timeloop/Accelergy: https://timeloop.csail.mit.edu/ — dataflow/energy candidate.
- Ramulator 2: https://github.com/CMU-SAFARI/ramulator2 — memory candidate.
- Accel-Sim: https://accel-sim.github.io/ and gem5: https://www.gem5.org/ — optional detailed reference models.
- CENT: https://arxiv.org/abs/2502.07578 — GPU-free PIM research comparator.
- MLPerf Client: https://mlcommons.org/benchmarks/client/ — benchmark methodology comparator.

These links are starting leads, not verified claims of current compatibility, read full text or source code and record reading level, license, exact revision and limits before relying on them. Do not import every dependency upfront. Prefer minimal Python orchestration and a standard-library bootstrap, C++/CUDA only when profiled bottlenecks justify them, Parquet/DuckDB for later large data, and SystemVerilog/Verilator/Yosys/OpenROAD for selected prototype work.

## Stop conditions

Stop or narrow an experiment when calibration fails, a comparator cannot be matched, a physically necessary input is missing, a policy finds simulator exploits, or the registered evaluation/time budget expires. Record failed trials and alternative explanations. Do not spend resources on RL until simple random search and legal candidate generation are correct. Independent review precedes research release.
