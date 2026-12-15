# SYNAPSE: one-hour coordination plan

**Status:** historical engineering coordination record. For the later author-delegated synthetic studies and the current dependency plan, see the [December 15 research session](SYNAPSE-RESEARCH-SESSION-2026-12-15.md). T-0001 still governs adoption of the programme hypothesis and selection of the first formal iteration.

## Starting point of the working block

- Branch `version/0.1` is active. Benchmark-run provenance capture is in `a9c57db`; committed-manifest and clean-tree enforcement is in `3d2f73b`.
- The named SYNAPSE setup, workstation inventory, manifest-gated runner and descriptive JSON analyzer are committed.
- `T-0001`, `T-0002` and `Q-0001` remain blocked on the author. The proposed hypothesis has not been adopted.
- The host inventory is recorded in [`experiments/inventory/host-2026-12-14.json`](../experiments/inventory/host-2026-12-14.json).
- `llama-bench` and a selected, licensed GGUF model are not available in the checkout. The next measurement therefore depends on the author's model/tool choice and a frozen manifest.
- There are no SYNAPSE performance claims or physical benchmark results.

## Earlier engineering checkpoint

- `python build.py --check` and `python research.py validate` passed. `python build.py --test` passed all suites: 222 tests total, 219 passed and 3 skipped at the earlier checkpoint. The focused benchmark-runner suite passed 14 tests. These validate project tooling and synthetic fixtures; they are not physical performance evidence.
- The runner records the project commit and worktree state, hashes and embeds the existing host inventory, retains fresh `synapse.py doctor` output, and refuses to start unless the exact manifest is committed at `HEAD` and the tree is clean. The gate is covered by targeted tests and the full suite; see 3d2f73b.
- The output budget prevents over-budget stdout/stderr from being written as raw artifacts and stops later commands, but output is buffered until each process exits. It therefore does not bound peak process memory. The initial local matrix is designed to emit JSON; its actual output size remains unmeasured. Revisit this limitation before using the runner with potentially verbose or untrusted commands.
- Intel's product page identifies the i5-12600K as 6 P-cores plus 4 E-cores and 16 threads ([S-0006](../sources/S-0006.md)). The M01 thread sweep is therefore revised to 6, 10 and 16 threads as separate paired CPU/CUDA cells; `-t` alone does not establish core placement.
- ResearchGraph now has 11 records, 6 sources, 0 claims and 0 iterations. `T-0001` and `Q-0001` need the author's formulation and first-question choice; `T-0002` records the separate model/build/budget decision. No physical benchmark, simulator calibration or architecture search was run in this checkpoint.

## Adaptive graph for a one-hour block

Start the clock when work resumes. The coordinator reviews each new artifact immediately and updates the ledger at most ten minutes later. Time boxes guide priorities. Only the proposed work queue can change during review. Preserve registered methods, failed attempts and original predictions.

```mermaid
flowchart TD
  A[Read start, handoff and working tree] --> B{Author chose hypothesis and M01?}
  B -->|Pending| C[Review runner, source extracts and fixtures]
  C --> D[Log defect, alternative explanation and next check]
  D --> E{New evidence or decision?}
  E -->|Yes| B
  E -->|No| W{Time and independent work available?}
  W -->|Yes| V[Advance the highest-priority unblocked preparation]
  V --> D
  W -->|No| Z[Record remaining gaps and hand off]
  B -->|Yes| F[Record assumptions, decision and first question]
  F --> G{T-0002 resources agreed?}
  G -->|Pending| C
  G -->|Yes| H[Pin build and model, verify hashes and CLI]
  H --> I[Open iteration and commit prediction alone]
  I --> J[Commit manifest, order, quality rules and caps]
  J --> K{Time and prerequisites sufficient?}
  K -->|No| Z
  K -->|Yes| L[Check quality, placement and VRAM under protocol]
  L -->|Failed or unknown| X[Preserve artifacts and flag incomplete comparison]
  L -->|Passed| M[Run paired CPU and CUDA cells]
  M -->|Failure or cap| X
  M -->|Complete| N[Validate rows and challenge interpretation]
  X --> N
  N --> O[Record decision, uncertainty and next question]
  O --> Z
  O --> P{M01 memory, latency and repeatability covered?}
  P -->|No| Q[Schedule missing reference work]
  P -->|Yes| R[M02 analytical bounds]
  R --> S[M03 held-out validation]
  S --> T[M04 feasible genome]
  T --> U[M05 seeded random search]
```

If approval arrives mid-block, resume at the earliest unmet dependency. If the author chooses a different first question, archive this proposal and replan around that question. Never shorten a registered run to fit the hour. Reserve the final ten minutes for review. A 30-minute run must start by minute 20 with all setup complete, otherwise defer it.

## Checkpoint after local preparation

The coordinator assigned larger independent implementation and audit tasks to Terra and short review passes to Luna with high reasoning. The coordinator integrated changes, exercised failure paths and revised the queue after identifying risks to scientific interpretation.

| Workstream | Completed preparation | Remaining dependency |
| --- | --- | --- |
| Hypothesis and first question | Reviewed the draft thresholds and separated baseline feasibility from architecture advantage. | Author formulation and choice under [T-0001](../tasks/T-0001.md) and [Q-0001](../questions/Q-0001.md). |
| Paired inference reference | Draft fixed-token quality gate, balanced fresh-process plan, manifest/package binding and separate artifact review. | Author model, exact build and budget under [T-0002](../tasks/T-0002.md). Establish placement, quality and fit in the registered preflight. |
| CPU memory control | Single-pass collector, manifest-gated launcher and offline replay. Verified partial-capture logic with synthetic processes. Windows affinity passed a timing-free check. | If selected, freeze footprints, logical CPU, sample history, process order, interpretation rule and budget. [CPU memory proposal](SYNAPSE-M01-MEMORY.md) |
| GPU environment | Activated x64 compiler and enumerated the local GPU through the CUDA runtime. Retained version differences and failure controls. | Select an exact workload tool and test its numerical and placement properties under the registered method. [CUDA inventory](../experiments/inventory/host-cuda-2026-12-15.json) |

The next dependency is the choice of a first question. The paired prefill/decode baseline directly addresses the inference reference. The CPU memory control would answer a narrower question about effective read rates across footprint sizes. Its completed engineering can be reused whichever experiment is selected first.

If the author selects the inference reference, decide whether the first result should cover the full matrix or prioritize fresh-process repeatability. At ten internal samples per backend and cell, one full matrix is 12 paired cells, 24 measurement processes and 240 internal samples. Two full blocks are 48 processes and 480 samples. These counts exclude preflight and warm-up. A smaller proposed pilot selects one prefill and one decode cell at a fixed thread setting before registration and repeats both cells in two blocks with reversed backend order. That is eight measurement processes and 80 internal samples under the same per-process count. It provides two descriptive measurements per backend per selected cell, while leaving the other cells untested. The resource caps remain proposals until the author chooses the question, breadth and budget. [Repeatability proposal](SYNAPSE-M01-REPEATABILITY.md)

Matched host-thread settings isolate a design choice within each pair. A conclusion about optimized CPU and GPU references requires a separate tuning protocol. Let each backend use its own eligible configuration under equal tuning budgets, keep the same workload and quality requirements, and evaluate the frozen selections on held-out executions. The initial paired comparison has a narrower feasibility target.

| Status | Evidence at handoff |
| --- | --- |
| GREEN | ResearchGraph validation passed at 15 records, with 8 source extracts. The validator and tools suite ran 282 tests with 3 skips. The CUDA metadata probe and Windows timing-free CPU checks passed. |
| YELLOW | The author has yet to select the hypothesis and first question. Model, exact workload build, placement, numerical gate and resource budget remain open. Linux CPU affinity has synthetic coverage for command mapping; the native backend was not exercised locally. |
| GRAY | Physical CPU and GPU throughput, latency, controlled energy and alternative architectures remain unmeasured. |
| RED | No architecture family or scientific hypothesis was rejected in this working block. |

### Starting status

- **GREEN:** project initialization, synthetic smoke check, ResearchGraph validation and benchmark-runner manifest checks passed in their tested conditions.
- **YELLOW:** hypothesis adoption, M01 scope, model choice, pinned llama.cpp build and preregistration are unresolved.
- **GRAY:** physical CPU/GPU performance, whole-system energy, simulator calibration and alternative architectures have not been investigated.
- **RED:** no architecture or research hypothesis has been rejected.

Current operational findings: the workstation has CUDA-capable hardware and a CUDA compiler but lacks `llama-bench` and a selected model, so M01 cannot run. Nsight Compute is available, while Nsight Systems is not in the current `PATH` ([toolchain inventory](../experiments/inventory/host-toolchain-2026-12-14.json)); kernel profiling can be prepared, but no whole-process trace or inference measurement exists. Microsoft documents WMI's `Speed` and `ConfiguredClockSpeed` properties in different units ([S-0005](../sources/S-0005.md)); the follow-up audit [retains the raw values and corrects their interpretation](../experiments/inventory/host-inventory-review-2026-12-14.json). Two single GPU telemetry reads showed nonzero utilization, so neither is an idle-power measure. These findings do not establish memory bandwidth, CPU/GPU performance or anything about the architecture hypothesis.

### Hypothesis adoption review

The [draft formulation](SYNAPSE-HYPOTHESIS.md) remains unadopted. Its `1.5x` tokens-per-joule and `0.9x` decode-throughput thresholds are design targets, not measured support. M01 as currently proposed can establish local CPU/CUDA reference behavior at the selected `llama-bench` timing boundary; it cannot establish a Pareto improvement by a new architecture or test the energy threshold, because no alternative architecture or integrated whole-system energy measurement is in scope. The author still needs to choose the first question and confirm or revise the target and comparison scope before the first scientific iteration is created.

## Rolling agenda

| Minutes | Work available immediately | Review and change of direction |
| --- | --- | --- |
| 0–10 | Compare the current graph, plan and runner. Check T-0001 and T-0002. | List contradictions with file and revision. Prioritize any error that could turn failure into apparent evidence. |
| 10–20 | Review the four workloads, thread pairs and timing boundary. Inspect revision and ID checks. | If ready, start the registered protocol by minute 20. Otherwise follow the preparation column below. |
| 20–30 | Trace synthetic missing rows, nonzero exits and malformed output through capture and analysis. | For a live run monitor failures and caps. Record the first mismatch and preserve raw bytes. |
| 30–40 | Draft a balanced order for 12 pairs and review confounding by order, scheduling and temperature. | For a live run compare actual order with registration. Never reorder based on speed. |
| 40–50 | Review the fixed-input quality rule, placement evidence and missing reference workloads. | For a live run reconcile planned and completed cells. Separate missing results from observed failures. |
| 50–60 | Challenge the strongest reading, update native records, regenerate views, validate and hand off. | Record one next question, its decision criterion and required artifact. Flag independent review as pending until performed. |

### Review ledger for this revision

| Observation and basis | Interpretation to challenge | Action and evidence needed |
| --- | --- | --- |
| T-0002 at 2416df4 required a manifest before obtaining the executable whose hash it needs. | Setup and measurement have the same prerequisites. | Move approved setup before freezing hashes. Perform physical checks only after preregistration. |
| [T-0003](../tasks/T-0003.md) covers a failed measurement after warm-up and malformed stdout with zero exits. | A completed process implies usable data. | Stop on nonzero exit. Require a separate artifact review even on success. |
| At 22bc1a2 the runner checked both ID fields with the same pattern and accepted a nonempty revision string. T-0004 adds typed IDs and a full source hash. | Passing syntax validation proves an active linked iteration and binary provenance. | Review native record existence, linkage and committed predictions, and verify the build independently before M01. |
| The proposal has one process per backend per paired cell. | Ten samples establish repeatability across launches. | Limit this design to within-process dispersion. For repeatability propose independent launches in reversed order and re-budget before registration. |
| A candidate at 0.9 times reference throughput could meet the provisional floor. | Passing both design targets proves Pareto dominance. | If throughput is an objective, any real loss violates dominance. Keep feasibility and dominance decisions separate. |

Append each review with elapsed minute, artifact or commit, evidence class, alternative explanation, decision, owner and next check. Use native records for significant findings. If the next check changes scope, request the author's decision. If it changes a registered method, preserve the original and register a new attempt before collecting further evidence.

## M01 protocol proposal

This proposal is subject to author approval and exact-build review.

Proposed question: Can both paths produce a complete, quality-matched reference at the specified timing boundary? Predict 12 usable pairs with 10 valid samples per side. Require matching workload metadata, a successful fixed-input check and independently confirmed placement for every pair. A verified quality or placement failure rejects that configuration. Missing evidence or a time cap leaves the comparison inconclusive. Freeze the input checksum, numerical tolerance and placement check before registration.

Draft order for review: traverse thread counts 6, 10, 16. Within each group visit prefill 128, decode at depth 128, prefill 512 and decode at depth 512. For 6 and 16 threads the starting backends in this workload order are CPU, CUDA, CPU, CUDA. For 10 threads they are CUDA, CPU, CUDA, CPU. This gives six CPU-first and six CUDA-first pairs. Thread count remains confounded with time. Reverse the group order and backend order in a separate registered block before attributing differences to thread count.

- One permitted dense decoder-only GGUF that fits fully in the RTX 3070 Ti's 8 GiB VRAM, including context and runtime allocations. CPU and CUDA runs use the same file, tokenizer and quantization; record the SHA-256.
- Separate prompt-processing cells at 128 and 512 tokens. Separate generation cells of 64 tokens at context depths 128 and 512. Treat request concurrency as one; record llama.cpp evaluation batch and microbatch settings separately.
- Use thread-matched CPU/CUDA cells; register 6-, 10- and 16-thread settings as separate paired cells. Intel specifies 6 P-cores, 4 E-cores and 16 threads for the i5-12600K ([S-0006](../sources/S-0006.md)); the `-t` count does not prove which core types execute the workers. Record available affinity and placement details and treat uncontrolled OS scheduling as a limitation. CUDA requests all model layers on the GPU. Confirm placement from the exact build's output and runtime telemetry; a requested offload count alone is not proof of residency.
- Use the exact same pinned llama.cpp build for both paths. Run each benchmark cell with 10 repetitions and JSON output; register command order and any thread variants. Preserve individual samples when the pinned JSON format provides them.
- Decide what input identity the first performance result requires. The candidate stock benchmark synthesizes token IDs internally. Matching model and flags supports a matched-shape synthetic workload. Exact token equality requires retaining what both timed processes consumed, including any depth state setup. Choose and register a tool that can establish this identity if the first question requires it. [Preflight protocol](SYNAPSE-M01-PREFLIGHT.md)
- Use llama-bench's built-in warm-up (`protocol.warmup: 0`; no separate warm-up commands and no `--no-warmup`) unless the pinned build's review justifies another method. Keep prefill and decode results separate. These are benchmark throughput measurements, not end-to-end application latency; llama-bench documentation says its timing excludes tokenization and sampling. Add an independent fixed-input correctness check before treating backend speed as quality-matched.
- Use Nsight Systems to propose a phase-aligned CUDA timeline and Nsight Compute for selected kernel memory metrics, with diagnostic runs separate from the throughput baseline. The Windows x64 Nsight Systems CLI starts by absolute path. Capture and counter permissions remain untested. Register phase boundaries, metric names, and the handling of overlapping activity and unavailable counters. [Local profiler inventory](../experiments/inventory/host-profiler-2026-12-15.json) [CUDA GPU trace fields](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#cuda-gpu-trace-nvtx-name-base-mangled-cuda-gpu-trace) [Kernel profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- Do not report joules/token without integrated energy at a declared whole-system boundary. The current NVIDIA telemetry is instantaneous component power only.
- Proposed initial cap: 30 minutes of benchmark execution and 1 GiB of raw output. No downloads or build start until the author approves the model/tool path and cap.

With four workload cells, two backends and three thread counts, this proposal produces 24 measurement commands at 10 repetitions each, before warm-up work. The proposed 30-minute cap is still provisional: per-cell runtime cannot be estimated from the current inventory, and a capped run may be partial. Revisit the cap when the model and exact build are selected; do not treat an unmeasured runtime estimate as evidence.

The current upstream documentation extract is recorded as [S-0001](../sources/S-0001.md). It documents `-r` repetitions, JSON output with individual samples, prompt processing, generation and context-depth controls; it states that tokenization and sampling are outside its timing boundary. The root license reports MIT for the repository at the accessed `master` state. The output implementation extract is [S-0004](../sources/S-0004.md): `backends` is registered-backend metadata and `samples_ts` is derived from sample durations and token counts. Both were inspected on mutable `master` without capturing its commit, so verify documentation, code behavior, license and CLI help at the exact pinned revision before preregistration.

### Model candidate for author review

The pinned Qwen3-4B-GGUF repository revision is recorded in [S-0002](../sources/S-0002.md), and its license extract is [S-0003](../sources/S-0003.md). The revision's README lists 4.0B parameters and native 32,768-token context. Its Q4_K_M artifact page reports 2.5 GB and remote SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`. The repository marks Apache-2.0; this is a source extract, not legal advice. This is only a traceable candidate for author review: no model is selected, no file was downloaded, no local hash or VRAM-fit test exists, and no numerical-quality equivalence is established. Weight size alone does not demonstrate full 8 GiB GPU-resident fit.

The initial JSON checker is [analyze_llama_bench_json.py](../benchmarks/analyze_llama_bench_json.py). It keeps every output row separate, verifies sample counts and numeric fields, and emits only descriptive summaries with the raw-input hash. This avoids treating the JSON `backends` metadata as proof of the execution device or treating repetitions from a single process as independent runs. Its fixture tests are synthetic.

## Review ledger

At the end of the hour, the coordinator will classify each outcome as:

- **Measured:** observations from the approved, frozen physical run, with raw artifacts and provenance.
- **Reported:** statements from reviewed external documentation, with revision and reading limits.
- **Derived:** calculations from explicit inputs and assumptions.
- **Synthetic:** fixture or test output, excluded from hardware findings.
- **Missing:** uncollected power, model quality, placement, bandwidth or other required information.

No architecture is promoted because the CPU/GPU baseline ran successfully. M01 can establish benchmark capability and reference measurements only. Novel architectures remain untested until a legal candidate space and independently calibrated evaluation exist.
