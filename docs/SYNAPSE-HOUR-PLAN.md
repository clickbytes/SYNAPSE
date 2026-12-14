# SYNAPSE: one-hour coordination plan

**Status:** coordination record for a 60-minute working block. This is not a ResearchGraph iteration, prediction, preregistration, or finding. No new scientific IDs are allocated until the author chooses the formulation and first question.

## Current starting point

- Branch `version/0.1` is active. Benchmark-run provenance capture is in `a9c57db`; committed-manifest and clean-tree enforcement is in `3d2f73b`.
- The named SYNAPSE setup, workstation inventory, manifest-gated runner and descriptive JSON analyzer are committed.
- `T-0001`, `T-0002` and `Q-0001` remain blocked on the author. The proposed hypothesis has not been adopted.
- The host inventory is recorded in [`experiments/inventory/host-2026-12-14.json`](../experiments/inventory/host-2026-12-14.json).
- `llama-bench` and a selected, licensed GGUF model are not available in the checkout. The next measurement therefore depends on the author's model/tool choice and a frozen manifest.
- There are no SYNAPSE performance claims or physical benchmark results.

## Completed engineering checkpoint

- `python build.py --check` and `python research.py validate` passed. `python build.py --test` passed all suites: 222 tests passed, 3 skipped. The focused benchmark-runner suite passed 14 tests. These validate project tooling and synthetic fixtures; they are not physical performance evidence.
- The runner records the project commit and worktree state, hashes and embeds the existing host inventory, retains fresh `synapse.py doctor` output, and refuses to start unless the exact manifest is committed at `HEAD` and the tree is clean. The gate is covered by targeted tests and the full suite; see the latest commit on this branch.
- The output budget prevents over-budget stdout/stderr from being written as raw artifacts and stops later commands, but output is buffered until each process exits. It therefore does not bound peak process memory. The initial local matrix is designed to emit JSON; its actual output size remains unmeasured. Revisit this limitation before using the runner with potentially verbose or untrusted commands.
- Intel's product page identifies the i5-12600K as 6 P-cores plus 4 E-cores and 16 threads ([S-0006](../sources/S-0006.md)). The M01 thread sweep is therefore revised to 6, 10 and 16 threads as separate paired CPU/CUDA cells; `-t` alone does not establish core placement.
- ResearchGraph now has 10 records, 6 sources, 0 claims and 0 iterations. `T-0001` and `Q-0001` need the author's formulation and first-question choice; `T-0002` records the separate model/build/budget decision. No physical benchmark, simulator calibration or architecture search was run in this checkpoint.

## Dependency graph

```mermaid
flowchart TD
  A[Author approves bounded hypothesis] --> B[Record assumptions and adoption decision]
  A --> C[Author selects M01 question and constraints]
  B --> D[Review pinned llama.cpp source, license and CLI]
  C --> E[T-0002: choose model, build and resource cap]
  D --> F[Build or locate pinned CPU/CUDA binary; verify CLI and executable hash]
  E --> F
  E --> G[Select permitted model; verify checksum, quality gate and VRAM fit]
  F --> H[Create M01 iteration and write prediction]
  G --> H
  H --> I[Complete paired manifest and correctness gate]
  I --> J[Commit prediction and manifest before benchmark execution]
  J --> K[Run frozen physical baseline]
  K --> L[Validate raw output, placement, repeatability and missing fields]
  L --> L2[Summarize JSON samples descriptively, preserving each row]
  L2 --> M[Independent challenge and uncertainty analysis]
  M --> N[Record result, decision and next question]
  N --> O[M02 analytical bounds]
  O --> P[M03 reference simulator and held-out calibration]
  P --> Q[M04 legal hardware genome]
  Q --> R[M05 seeded random-search baseline]
```

The one-hour block is centered on M01 readiness and, if its prerequisites are ready, the first bounded physical run. M02–M05 are dependency order, not work promised for this hour.

## Coordination and inference loop

At each 10-minute checkpoint, the coordinator will:

1. Compare new observations with the current question and registered prediction.
2. Separate observation from interpretation and label evidence as measured, reported, derived, synthetic or missing.
3. Challenge the strongest alternative explanation before proposing a conclusion.
4. Choose the next action by which blocker or uncertainty it removes, and keep architecture search out of the hour unless M01 prerequisites have passed.
5. Promote a conclusion only when its scope, denominator, method and uncertainty are clear. Inventory and passing software tests establish capability, not processor superiority.

### Starting status

- **GREEN:** project initialization, synthetic smoke check, ResearchGraph validation and benchmark-runner manifest checks passed in their tested conditions.
- **YELLOW:** hypothesis adoption, M01 scope, model choice, pinned llama.cpp build and preregistration are unresolved.
- **GRAY:** physical CPU/GPU performance, whole-system energy, simulator calibration and alternative architectures have not been investigated.
- **RED:** no architecture or research hypothesis has been rejected.

Current operational findings: the workstation has CUDA-capable hardware and a CUDA compiler but lacks `llama-bench` and a selected model, so M01 cannot run. Nsight Compute is available, while Nsight Systems is not in the current `PATH` ([toolchain inventory](../experiments/inventory/host-toolchain-2026-12-14.json)); kernel profiling can be prepared, but no whole-process trace or inference measurement exists. Microsoft documents WMI's `Speed` and `ConfiguredClockSpeed` properties in different units ([S-0005](../sources/S-0005.md)); the follow-up audit [retains the raw values and corrects their interpretation](../experiments/inventory/host-inventory-review-2026-12-14.json). Two single GPU telemetry reads showed nonzero utilization, so neither is an idle-power measure. These findings do not establish memory bandwidth, CPU/GPU performance or anything about the architecture hypothesis.

### Hypothesis adoption review

The [draft formulation](SYNAPSE-HYPOTHESIS.md) remains unadopted. Its `1.5x` tokens-per-joule and `0.9x` decode-throughput thresholds are design targets, not measured support. M01 as currently proposed can establish local CPU/CUDA reference behavior at the selected `llama-bench` timing boundary; it cannot establish a Pareto improvement by a new architecture or test the energy threshold, because no alternative architecture or integrated whole-system energy measurement is in scope. The author still needs to choose the first question and confirm or revise the target and comparison scope before the first scientific iteration is created.

## Time-boxed work block

| Minutes | Work and review | Output / stop condition |
| --- | --- | --- |
| 0–10 | Resolve `T-0001` and `Q-0001`: approve or revise the bounded hypothesis, choose M01, and set model/software permissions and runtime cap. | Record the author decision. If it is not supplied, continue only with source and protocol preparation. |
| 10–20 | Review the pinned llama.cpp benchmark documentation and license; verify flags against the exact build's `llama-bench --help`. Review whether its measurement boundary matches the chosen question. | Pin an exact source revision and build identity. If the binary or source cannot be identified, do not preregister its options. |
| 20–30 | Identify the permitted GGUF model, tokenizer, quantization and checksum; confirm full GPU placement can fit with runtime buffers and the chosen context. | Complete only from a user-provided model or an explicitly approved model choice. Missing license, checksum or fit evidence blocks the run. |
| 30–40 | Freeze workload cells, CPU and CUDA settings, correctness rule, repetition count, command order, measurement boundary, stopping rule and execution/storage budget in the manifest. Add the native iteration and write its prediction. | `run_frozen_matrix.py` validates manifest structure. Commit the preregistered prediction, method and manifest before executing any performance command; keep results out of that commit. |
| 40–55 | If the pinned CPU/CUDA build and model are available and the run is authorized, execute only the frozen matrix within its cap. Otherwise verify the build plan, manifest and explicit blockers without installing or downloading anything. | Keep raw stdout/stderr, exit codes, model/build hashes and placement evidence. Missing power remains null. Stop on the budget, OOM, fallback/offload mismatch or correctness failure. |
| 55–60 | Independently review the strongest interpretation: look for CPU fallback, incomplete GPU residency, mismatched workload/quality, thermal drift, malformed samples and missing measurement boundaries. | Update the iteration only with observed results. State what is measured, simulated, derived, reported, synthetic or missing; nominate one next question. |

## M01 protocol proposal

This proposal is subject to author approval and exact-build review.

- One permitted dense decoder-only GGUF that fits fully in the RTX 3070 Ti's 8 GiB VRAM, including context and runtime allocations. CPU and CUDA runs use the same file, tokenizer and quantization; record the SHA-256.
- Separate prompt-processing cells at 128 and 512 tokens. Separate generation cells of 64 tokens at context depths 128 and 512. Treat request concurrency as one; record llama.cpp evaluation batch and microbatch settings separately.
- Use thread-matched CPU/CUDA cells; register 6-, 10- and 16-thread settings as separate paired cells. Intel specifies 6 P-cores, 4 E-cores and 16 threads for the i5-12600K ([S-0006](../sources/S-0006.md)); the `-t` count does not prove which core types execute the workers. Record available affinity and placement details and treat uncontrolled OS scheduling as a limitation. CUDA requests all model layers on the GPU. Confirm placement from the exact build's output and runtime telemetry; a requested offload count alone is not proof of residency.
- Use the exact same pinned llama.cpp build for both paths. Run each benchmark cell with 10 repetitions and JSON output; register command order and any thread variants. Preserve individual samples when the pinned JSON format provides them.
- Use llama-bench's built-in warm-up (`protocol.warmup: 0`; no separate warm-up commands and no `--no-warmup`) unless the pinned build's review justifies another method. Keep prefill and decode results separate. These are benchmark throughput measurements, not end-to-end application latency; llama-bench documentation says its timing excludes tokenization and sampling. Add an independent fixed-input correctness check before treating backend speed as quality-matched.
- If identifying dominant CUDA kernels, use Nsight Compute in a separate diagnostic run. Do not mix profiler-instrumented elapsed times into the unprofiled throughput baseline; record the exact profiler version and metric set. No full-process trace is currently available because Nsight Systems was not found in the workstation `PATH`.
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
