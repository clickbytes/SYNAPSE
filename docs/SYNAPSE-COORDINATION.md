# Coordinated readiness review

## Checked facts and permitted scope

At 22bc1a2 the runner uses the same [IQ] pattern for iteration_id and question_id, accepts any nonempty source revision and checks hashes of the executable and model before launch. The manifest is committed and the tree must be clean. This review concerns software readiness. No physical benchmark is authorized by this record.

## Assignments

- Coordinator owns records, benchmarks/run_frozen_matrix.py, benchmarks/README.md and integration.
- gpt-6-luna with high reasoning reviews the runner, analyzer and runner tests read-only, then reviews coordinator changes.
- gpt-6.1-terra with low reasoning audits the hour plan, README and configuration read-only. A later bounded assignment may own tests/test_benchmark_runner.py.
- User requested at most two workers with these model settings. No further agents are assigned.

## Acceptance criteria

Iteration identifiers must use I-NNNN and question identifiers Q-NNNN. The declared llama.cpp revision must be a full lowercase 40-character Git commit hash. This syntax requirement cannot prove binary provenance or source existence. Use synthetic fixtures for these checks, including swapped IDs and mutable revision names. Preserve the existing failure handling and evidence classification.

## Review outcome

Terra audited the proposal and implemented negative manifest tests. Luna independently confirmed typed ID and full source-hash validation, then found unenforced warm-up order and unchecked section types. Coordinator fixed both, with Terra adding tests. A full suite initially failed because generated views had not yet been refreshed after creating T-0004. Regeneration resolved that failure. Later checks cover the final changes.

T-0005 tracks post-run quality validation and source/build binding. Luna's standard-deviation consistency concern is also retained there. Process status complete remains distinct from accepting evidence, as documented in benchmarks/README.md. No physical result was generated. T-0001 and T-0002 retain the author decisions.

Final Luna review found no regression in the requested checks. Targeted tests passed 25 cases. The final full suite passed with 226 tests total and 3 skipped, followed by release self-test success. This is software validation only.

## T-0005 wave

The same two workers are reused. Luna owns only new benchmarks/verify_captured_run.py. Terra reviews read-only. Coordinator owns tests/test_captured_run.py, records, this packet and benchmark documentation.

The runner's run.json and copied manifest provide command identity, hashes, byte sizes, process status and local model path. The analyzer accepts nonempty arrays and validates repetitions and sample-rate consistency. These are local code observations. No external build convention has been pinned.

The new verifier must preserve raw artifacts and produce a separate report. Check manifest and stream hashes, path containment, command identity and supported pure prefill/decode row metadata. A shortened build_commit can establish prefix consistency only. Report physical placement and numerical quality as unverified. Any error prevents acceptance. Even consistent artifacts remain scientifically unverified until independent quality and placement checks exist. Unsupported workload semantics and standard-deviation conventions remain explicit gaps.

Luna delivered the verifier. Terra found malformed run/inventory and model-path handling errors and repeated artifact-path acceptance. Coordinator fixed those and added regression cases. Terra's final read-only pass confirmed the fixes. Six synthetic test methods passed. Full build.py --test passed all suites with 232 tests total, including 3 skipped. No hardware commands were launched.

The consistent fixture preserves all raw bytes and reports capture checks passed while scientific acceptance remains unverified. Mutation tests reject mismatching files and identity fields. Prefix commits, absent metadata and unsupported workloads remain unresolved. T-0005 stays open for exact-build conventions and independent provenance. The two workers have completed this wave.

## CLI verification wave

Coordinator rechecks current records at 81b05a3 and owns documentation and record updates. Terra owns only tests/test_captured_run.py for a real subprocess CLI check using synthetic artifacts. Luna reviews the module and CLI path read-only. The purpose is to verify the documented module invocation and its exit codes, stdout report and preservation of raw files. No benchmark binary is invoked. Author choices in T-0001 and T-0002 have been presented together with concrete resource caps.

The CLI subprocess checks passed for consistent and tampered captures with byte-for-byte input preservation. Root reproduced an OverflowError for a 401-digit integer sample, and Luna identified the same problem in max_minutes. Root added finite-value guards and regression cases. All 33 targeted tests passed after these changes. These malformed-input checks improve controlled rejection and do not establish hardware performance.

Luna's final bounded pass confirmed the guards. Full validation passed with 234 tests total and 3 skipped, plus release self-test success. No physical commands ran. The next discriminating action is to select and inspect an exact permitted build, then validate its output convention and physical quality/placement gates.

## Pinned source review

Luna reviews source candidate 9fcc40d3d4c42d8187e567243f840899985929e0 read-only. Terra reviews local cache-precision checks and then owns test updates. Coordinator owns records and implementation. S-0007 records the retrieved file hash, functions and reading limits. Sample standard deviation uses n−1 in this candidate and KV output fields are type_k and type_v. The candidate is not an adopted local build.

Terra added reported-cache-type mutations and reviewed-convention standard-deviation tests. Luna confirmed the semantics and found the model_filename path mismatch. Coordinator independently checked the assignment at line 1489 in the hash-recorded file and corrected the verifier, adding a full-path fixture. Some reviewer line numbers differed from the coordinator's raw-file line numbering, so S-0007 retains only independently checked locations. All 36 focused tests passed. No source was compiled and no build was selected.

Full suites passed with 237 tests total and 3 skipped. T-0005 now requires author and data for its remaining actual-build and experiment-dependent work. The candidate-source review removes part of the uncertainty without adopting an executable or authorizing hardware runs.

## M01 preflight preparation

The author requested Luna high for smaller assignments and Terra 6.1 for larger assignments, with the coordinator holding the full context. Luna independently checked the standard deviation revision guard in e900c25 and reviewed the preflight draft. Terra owns the preflight draft and offline comparator. The coordinator owns integration and synthetic tests.

The preflight draft uses T-0001, T-0002, T-0005, the hour plan and S-0007 as its inputs. It proposes a normalized fixed-token artifact and a CPU-referenced tolerance rule. Luna flagged that workload and numerical settings must match while registered placement settings may differ. The draft must make this distinction explicit. Any local extractor, numeric thresholds, runtime evidence and physical run remain subject to the selected build and registered protocol.

The offline comparator and synthetic CLI checks exercise all three decisions and preserve the original inputs. Four comparison tests passed. The full suite passed with 241 tests total and 3 skipped. Terra's follow-up feasibility review identified explicit token and position inputs and indexed logit output in the candidate public header. The model loader exposes placement diagnostics. Getter behavior and diagnostic transfer remain to be verified before an extractor is used. Retain the candidate source review separately from physical preflight.

Luna identified the risk of supplying different tolerances or two matching artifacts associated with the wrong model. Terra added manifest mode. The coordinator bound its comparisons to the registered model, token input and preflight executable and tested substituted manifest bytes and a wrong model shared by both artifacts. The full suite passed with 242 tests total and 3 skipped. This is offline validation with synthetic inputs.

## M01 repeatability planning

Terra drafted the block design and implemented its planning projection and structural accounting. Luna checked the arithmetic, balance and runner-summary fields. Fresh processes provide replication within the host, with shared conditions still a potential source of dependence. The coordinator verified on synthetic summaries that reordered commands are rejected and missing or failed blocks leave accounting incomplete. Repeated reported manifest digests also leave accounting incomplete, since separate blocks have distinct command IDs. The base manifest digest identifies the planning input only. Capture and scientific review still apply separately to every committed block.

The next assignments are a descriptive analysis of paired process medians by Terra and a short methodological review by Luna. The coordinator owns synthetic tests. The analysis consumes reported process medians after capture review, retains missing values, and uses the paired block as the unit of analysis. It can describe variation across the available pairs on this host. It cannot certify hardware evidence or establish independence of those pairs.

Luna confirmed the paired summary preserves incomplete pairs and avoids overflow in the median of two large finite ratios. Coordinator verified six synthetic tests covering the planner and summary. Terra next owns the capture integration. It must compare each derived manifest with the base commands and settings, verify each block independently and bind parsed stdout bytes to retained stream digests. The current verifier handles complete blocks, so a partial block remains unavailable to the automated summary.

The capture integration now enforces those checks. Synthetic integration cases cover a complete two-block report, altered manifest budget and tampered stdout that excludes a whole block. The CLI produces a report for an incomplete submission and rejects a repeated block argument. Full validation passed with 249 tests total and 3 skipped, including a separate release self-test. The coordinator then verified the CLI cases in the targeted integration test.

## Build file inventory

The Windows build proposal is in f93334e. Terra owns the offline check of declared executable and library hashes. Luna reviews Windows path and identity handling. The coordinator owns synthetic tests. The file inventory binds the named bytes on disk; runtime module observation remains a separate preflight requirement.

Terra delivered the offline verifier. Luna reviewed Windows path aliases and the ordering of the optional launch check. The coordinator added manifest integration and capture verification. A launch mismatch aborts before benchmarking. Captures without a required report stay unresolved, and contradictory report hashes fail verification. Synthetic coverage includes altered DLL bytes, aliased paths and missing or contradictory reports. No build was compiled or executed.

## CPU memory preparation

Terra implemented the topology reader, memory arithmetic, capture analyzer, manifest verifier, CPU collector and offline normalizer in separate waves. Luna checked topology semantics, missing samples, block interpretation, checksum independence and aggregate work limits. The coordinator tested synthetic data, checked the linked read kernel and recorded the local Windows topology. The CPU collector was executed only in self-test and input-rejection modes. No timed sample was collected.

Terra implemented the CPU launcher and Luna reviewed the launch gates and timeout classification. The coordinator added the CLI and tested the timeout with both a simulated complete-looking JSON response and a real synthetic child process. The launcher preserves exact committed manifest bytes, pins the executable hash and derives arguments from the selected configuration and its registered budgets. A timeout preserves streams within the retention cap and records a partial attempt. The output cap limits persisted streams; process output is buffered in memory. The launcher checks declared ResearchGraph ID syntax. Author approval, native record linkage, build provenance and verified placement are separate checks before any scientific run.

Terra implemented offline replay from the original streams. Luna identified two classification gaps involving omitted streams after the retention cap and copied artifacts. The coordinator added regression cases and classifications for both. Repeated registered identities remain visible so an extra attempt cannot silently count as another planned process.

The optional affinity control passed Windows timing-free checks with GCC and MSVC. It binds the requested CPU in the manifest to the command and compares the collector's reports from before allocation and after sampling. Tests cover a missing Windows group and an out-of-range logical CPU. The Linux backend was not run locally. Neither operating system's two snapshots establish uninterrupted placement, and CPU affinity does not establish memory residency. Terra's method review also established that the current collector initializes the whole buffer before sample 1. The proposed pilot therefore compares post-initialization effective read rates across footprints and keeps first and subsequent passes explicit.

The launch review identified one critical failure case. A process can emit a complete-looking JSON document and then exceed its wall-time limit. Preserve received bytes within the registered cap and the timeout outcome. The normalization path must never classify that invocation as complete using the JSON alone.

## Three-hour working block

The coordinator owns integration, records, validation and the sequence of work. Terra 6.1 at low reasoning owns implementation for T-0006. Luna at extra-high reasoning reviews identity and argument validation independently. The initial priorities are to reproduce both T-0006 failures, verify the fix on synthetic captures, and review the limits of older records.

After that review, check the candidate physical reference methods for the smallest discriminating experiment. Compare the CPU footprint control, the paired inference pilot and available GPU memory reference tools against the evidence each could produce and the preparation each needs. Review how sample counts, workload identity, clock and resource limits affect the conclusions. Carry forward author decisions under T-0001 and T-0002. Reorder the work when new evidence changes dependencies, and record validation and unresolved results at handoff.

The roadmap lists evolutionary and Bayesian methods and reinforcement learning as separate experiments downstream of the random baseline. The provisional diagram in the prior session summary showed those methods in series. Follow the roadmap and preserve a common evaluation budget and baseline when comparing methods.

The paired inference pilot could establish whether two verified reference measurements are feasible at the registered boundary. To investigate a decode bandwidth limit in a later experiment, hold the model, token sequence, context depth and numerical settings fixed and collect timing alongside independently validated traffic and compute observations. Test competing explanations involving memory bandwidth, host scheduling, launch overhead and fallback. A larger context changes both attention work and KV-cache traffic, so a context sweep alone cannot distinguish those explanations.

The CPU pilot already has an executable path and offline replay. It still needs a frozen build with linked kernel inspection, an ordered invocation list, current conditions and a decision about the additional correctness controls. The inference pilot also needs an approved model and build plus a fixed-token output extractor and independent checks of placement and VRAM use. Record the choice in T-0001. A CPU pilot can establish a footprint contrast at one timing boundary and can be registered separately from the inference reference.

The CPU pilot draft uses four separate slots in small, large, large, small order. A retained launch ledger could record each slot, start and finish, run ID and failure on a single monotonic timeline. Directory argument order and timestamp-shaped identifiers cannot establish the registered launch order or absence of overlap. Without launch evidence, an absent capture is missing and the order-balanced comparison is inconclusive.

For M02, a synthetic worksheet can distinguish reuse from workload size. Take one dense projection with a 1000 by 1000 FP16 weight matrix and count a multiply-add as two operations. With one weight read, one activation read and one output write at the selected interface, 128 input tokens require 256 million operations and 2,512,000 bytes. A single token under the same assumptions requires 2 million operations and 2,004,000 bytes. The arithmetic covers one projection. Across serial decode steps the weight bytes recur only if weights cross the interface again. Account separately for attention, KV traffic and launch and transfer overhead. A conditional latency floor requires valid lower bounds for operation and byte counts and upper bounds on rates at the same interface.

The original Roofline uses traffic across the DRAM interface after cache filtering. Treat the worksheet counts as a traffic scenario and label the interface. A future validation must compare those assumptions with separately retained traffic observations and a bandwidth reference at the same boundary. [S-0009](../sources/S-0009.md)

For a synthetic decode step with `L` equivalent layers, `B` active sequences of past context length `T`, `Hkv` distinct KV heads, `D` values per head and stored widths `bK` and `bV` bytes, populated KV bytes are `L*B*T*Hkv*D*(bK+bV)`. This is a logical capacity calculation. For a selected memory interface, suppose each past element crosses once and each new element is written once. Then append bytes are `L*B*Hkv*D*(bK+bV)`, and a separate read of the new entry would add the append size again. Grouped-query attention can change the number of distinct heads. The full accounting needs context sizes by sequence, layer-specific shapes, metadata, padding, sharding, residency and reuse. [S-0017](../sources/S-0017.md)

For example, with `L=B=Hkv=2`, `T=3`, `D=4` and two-byte K and V values, the cache contains 192 populated bytes before the step. One pass over those values and a 64-byte append account for 256 bytes per batch step, or 128 per generated token if both sequences advance. This example excludes weights and all other traffic. If a separate 1024-byte weight tensor crosses once per batch step, it contributes 512 bytes per generated token in this example. Resident weights contribute no crossing for that interface on that step. These are conditional input checks for a future model, with the physical calibration still downstream of M01.

For M03, LLMCompass Figure 11 is a candidate reproduction of published decode simulation. Timeloop with Accelergy offers a separate convolutional-layer example for checking mapping and memory accounting. Reproduce the external cases against frozen expected outputs before using either tool for local comparisons. The pinned references identify the artifact repositories. Dependency versions and an exact numerical comparison rule remain to be selected. [S-0010](../sources/S-0010.md) [S-0011](../sources/S-0011.md)

During this block, `docker version` found client 29.5.3 and could not reach the configured Linux engine. `wsl --list --verbose` reported no installed distributions. These observations describe the current session. A later native or container run needs a verified execution environment. Neither simulator has produced a local result.

Ramulator is a candidate for controller and DRAM request studies once a relevant request stream is available. Accel-Sim is a candidate for trace-based GPU simulation once a matching binary, trace environment and device configuration are available. The tested host inventory identifies an RTX 3070 Ti. The pinned Accel-Sim example names an RTX 3070 configuration, so the two require a separate compatibility and validation assessment. Use these candidates only when the question needs their fidelity. [S-0012](../sources/S-0012.md) [S-0013](../sources/S-0013.md)

The pilot journal now binds returned entries to exact receipt hashes. Terra's synthetic capture set exercised the normal per-run reviewer with reversed directory input and showed that changing the serialized receipt breaks the journal match. Luna's review identified the need to distinguish a valid halted prefix from a contradictory log. The coordinator added per-slot journal states for starts, failures and returned captures. An incomplete journal leaves the paired result ineligible and can still describe a recorded failure.

Luna also identified that unchanged manifest bytes could span a change in project Git revision. The producer and reviewer now require one declared commit. The tests cover interrupted launch, changed HEAD, mixed receipts, and sorting independence. T-0007 is complete as engineering work. The CPU pilot still awaits the author's first question, protocol, and registered prediction.

The fixed-token schedule check now accepts a declared vocabulary, ordered phase batches and contiguous positions. Luna reviewed the phase semantics and the relationship to the output comparator. The coordinator enforced one token in each decode batch and documented that a schedule can omit phases according to its scope. The pinned stock benchmark's random token construction is recorded in S-0007. Keep fixed-input execution evidence distinct from a comparison of matched synthetic workload shapes.

Terra proposed a GPU latency contrast between two registered footprints using the same single-thread dependent-hop kernel. A diagnostic would test whether a slower larger chain is accompanied by a detectable increase in DRAM read bytes per completed hop. Use matched unprofiled timing runs and record the diagnostic replay, cache and clock settings. NVIDIA describes default cache flushing during replay and shared traffic from other GPU engines, including the display. A weak signal or unavailable counters leaves the attribution unresolved. The local Nsight Compute 2026.3.1 CLI lists `dram__bytes_read.sum` for the `ga104` chip catalog. The catalog query proves metric discovery only. No target kernel or counter collection was run. [S-0018](../sources/S-0018.md)

The device-only `benchmarks/memory_cuda_chase_once.cu` candidate compiled with `nvcc -std=c++17 -arch=sm_86 -cubin benchmarks/memory_cuda_chase_once.cu -o dist/synapse/memory-cuda-chase-sm86.cubin` in the x64 Visual Studio developer environment. Local versions were CUDA compiler 13.4.59, Microsoft compiler 19.51.36260 and cuobjdump 13.4.49. The cubin SHA-256 was `3ddbddc9e0a40ecab7477bc0cc41139716d37a96699be40863be27c3a1fdf76f`. Disassembly shows the previous `LDG.E.64` result feeding subsequent address arithmetic and the final index being stored. The artifact has no host launcher or timing code. Recheck the selected executable's actual kernel image and verify terminal indices on the device before interpreting future measurements.

### First-hour review

- **GREEN** The CPU streaming pilot journal and dependent-hop capture path passed synthetic replay. The chase build passed timing-free checks. The two paths retain separate throughput and latency boundaries.
- **YELLOW** The first physical CPU footprint contrast still needs the T-0001 author decision and a prediction-only preregistration. The paired inference reference additionally depends on the T-0002 build and model decision. Replay or run completion alone cannot satisfy T-0005.
- **YELLOW** The GPU chase has a compiled instruction path and a candidate counter catalog entry. Runtime correctness, measurement timing and traffic attribution remain open. The display and replay controls affect how informative a single-chain counter comparison can be.
- **GRAY** Calibrated simulation, device energy and architecture ranking await evidence. No architecture family has been excluded by this work.

The next dependency check is to distinguish CPU/GPU executable and workload identity from separate in-process placement and numerical checks. Keep work on synthetic and metadata paths while author decisions are pending. Prefer a small preregistered reference with a clear falsifier over expanding the benchmark matrix first.

```mermaid
flowchart TD
  H["Q-0001 and T-0001 · author adopts formulation and selects first question"]
  C["Q-0002 · CPU footprint pilot · synthetic replay checked"]
  B["T-0002 · author selects inference model, build and budget"]
  F["Q-0003 · fixed-token, placement and quality preflight · draft"]
  PC["Freeze CPU executable and manifest and commit prediction before measurement"]
  PI["Freeze inference build, workload and manifest and commit prediction before measurement"]
  G["Run registered inference quality and placement checks"]
  RC["Collect and retain CPU reference attempts"]
  RI["Collect and retain inference reference attempts"]
  A["Verify CPU pilot raw captures, order and protocol"]
  V["T-0005 · independent review of inference capture"]
  MC["M02 · conditional CPU memory inputs at the tested boundary"]
  MI["M02 · conditional inference inputs at the tested boundaries"]
  U["Record failure or insufficient evidence and identify the next question"]
  Q4["Q-0004 · follow-up GPU footprint latency proposal"]
  H -->|if CPU selected| C
  H -->|if inference selected| B
  C --> PC
  B --> F
  F --> PI
  PC --> RC
  PI --> G
  G -->|gates pass| RI
  G -->|gate fails or unresolved| U
  RC --> A
  RI --> V
  A -->|accepted| MC
  V -->|accepted| MI
  A -->|inconclusive| U
  V -->|inconclusive| U
  H -. possible later selection .-> Q4
```

CPU memory evidence can constrain only the corresponding L0 memory inputs. It leaves phase-level inference and energy parameters unresolved. Later experiments can add those inputs without widening the scope of the initial pilot.

### Midpoint review

Terra audited the pinned CUDA/BLAS and nvbandwidth interfaces and implemented bounded offline checks and small fixtures. Luna independently checked the CPU chase and replay, dense projection and Q4_0 arithmetic, attention offset and head mapping, the transfer JSON gate, time attribution and the native question links. The coordinator verified edge cases, made the reviews reproducible through the local tests and registered research sources with their reading limits.

- **GREEN** The CPU pilot draft is rejected by the launcher in draft status. The topology binding and declared work caps agree in synthetic validation. SciPy's tiny, timing-free projection check matched the expected result bytes.
- **GREEN** Offline transfer review distinguishes case success from process exit. Point-power and interval-coverage tools preserve missing data in synthetic checks. These results validate arithmetic or capture handling within the tested conditions.
- **YELLOW** The CPU conditions can support a bounded first experiment after the author selects the question and registers the timing and ratio rules. The candidate clock import path and listed Windows LLC events still need selected-run evidence. Reversing launch order does not remove all drift.
- **YELLOW** The stock nvbandwidth implementation can serve the proposed directional pinned-copy boundary. Its pointer-chase tests on one GPU leave local-device footprint sensitivity open. A custom CUDA host runner remains a conditional engineering choice.
- **GRAY** Physical inference and energy evidence, calibrated L0 comparisons and architecture ranking remain ahead. The candidate reference-system inventory records specifications for future controls.

For the next block, prioritize reproducible preparation and review of the concrete first-experiment paths. Keep threshold evaluation optional until the author registers the comparison rule. Use exact output limits for the selected safe collectors. The current caps bound retained artifacts; subprocess capture can still buffer more in memory. An incremental capture design would also need a contract for incomplete streams when a timed-out child or descendant leaves a pipe open. Review this if the selected external tooling can produce high output volume.

The optional CUDA correctness driver in `tests/memory_cuda_chase_once_test.cu` includes the candidate device kernel once and contains no timing APIs. Its fixed hand-derived cycle covers four starts and six hop counts, including zero hops and crossing the cycle boundary, with a sentinel outside the range of valid outputs. It would run on visible device ordinal zero and print the device and PCI identity. The driver compiled in the x64 Visual Studio developer environment with `nvcc -std=c++17 -arch=sm_86 -Xcompiler=/W4 tests/memory_cuda_chase_once_test.cu -o dist/synapse/memory-cuda-chase-correctness-sm86.exe`. The built executable SHA-256 was `32a3e114b8c3a28cff5f3ea5ba908d1f48c77e4e8b54e9198cf94af064929818`. The linked executable contains the SM86 kernel with dependent global loads and a terminal store. Terra independently checked the hand oracle and CUDA error paths. This build has not been run. Driver initialization, terminal equality on device, memory timing and traffic attribution remain unverified.

The coordinator subsequently verified the executable hash and ran the fixed correctness case once. Exit code 0 covered all 24 terminal comparisons. The output identified device ordinal 0, NVIDIA GeForce RTX 3070 Ti, PCI `0000:01:00.0`, SM 8.6. This engineering check exercised CUDA initialization, allocation, transfers, launches and synchronization for a buffer of 40 payload bytes. It collected no elapsed time, power or counters. Large working sets, loaded module identity, rate, cache residency and traffic attribution remain open.

The coordinator also cloned nvbandwidth v1.0.0 into ignored local storage and confirmed a clean detached checkout at `96b7eede230ed274be8ece738234d464c2a79d4b`. In the x64 Visual Studio developer environment, configure with `cmake -S dist/synapse/nvbandwidth-v1.0.0 -B dist/synapse/nvbandwidth-build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DMULTINODE=OFF` and build with `cmake --build dist/synapse/nvbandwidth-build-sm86 --parallel 2`. The build used CMake 3.29.2, Ninja 1.12.0, nvcc 13.4.59 and MSVC 19.44.35229. It linked with upstream warnings, including format specifiers in CUDA error diagnostics. The executable SHA-256 was `b33c752a26be18a2034fd0a9962f44c6915136745825140ede17f4d4c1c4d656`. Only `--version`, `--version --format json` and `--list` ran. The reviewer classified version-only JSON as incomplete with no rate. These commands do not reach the runtime/device checks or start benchmark cases. [S-0008](../sources/S-0008.md)

### Second-hour review

- **GREEN** The deterministic CPU collector self-test passed with observed module paths at debugger entry to `main`. The offline summary now retains process order, indexed samples and same-size repeat ratios. A later timed process must supply its own runtime provenance.
- **GREEN** The tiny CUDA fixture returned all expected terminals on the local RTX 3070 Ti. The pinned CPU GGML reference reproduced the packed and decoded Q4_0 bytes for one synthetic block.
- **YELLOW** The nvbandwidth catalog is locally available. Its exact checkout exposed a separate counted latency case and short-event denominator truncation. Actual test support and rates remain unknown. Q-0004 captures the follow-up device-local latency question.
- **YELLOW** The pinned llama.cpp implementation can retrieve indexed outputs and may prefer sampled logits. The fixed-token preflight still depends on the selected model, build, input and an independently checked extraction path.
- **GRAY** Timed CPU/GPU baselines, energy down to a registered common boundary, calibrated simulation and architecture ranking. No architectural family has been rejected within experimental conditions.

The final hour prioritizes validation of the smallest remaining operator fixtures and review of the proposed CPU pilot's eligibility and comparable conditions. Terra owns the standalone cuBLAS correctness fixture. Luna reviews the pinned transfer source and artifact claims. The coordinator will review changed conclusions, check the handoff and integrate only tested deliverables. Revisit these priorities if author selection in T-0001 arrives. T-0002 and T-0005 remain dependencies for the paired inference route.

### Third-hour engineering review

The CPU streaming candidate has linked-kernel inspection and a deterministic build receipt. It awaits selection in a registered manifest. One additional synthetic integration check exercised the Windows topology copy and replay, required position probes, exact per-slot byte cap, journal, receipt review and summary through their normal Python functions. It mocked the Git and collector process boundaries. Altering the retained topology bytes invalidated paired eligibility. This check created no physical capture.

Terra implemented the native fixed FP32 cuBLAS projection, its output overwrite control and the GGML CPU attention fixture. Luna reviewed their layouts, expected values, output checks and retained source identities. The coordinator checked the fixture literals against the prior Python inputs and reran the identified builds. Both are complete as engineering checks. The NVML counter status probe confirmed availability on the local GPU. Update cadence and the workload's energy are still unknown. Review of the exact nvbandwidth source and executable catalog is also complete. [Operator and telemetry checks](SYNAPSE-BENCHMARKS.md) [Transfer source](../sources/S-0008.md)

Cross-version checks exposed two issues. On Python 3.12.10, the prior low-resolution Windows journal clock could stop a short synthetic pilot at tied timestamps. The launcher now uses the higher-resolution performance counter and preserves an incomplete journal if its clock still ties or reverses. On Python 3.10.22, an uncached platform metadata call consumed an unrelated mocked subprocess response in the host-inventory test. The test now isolates both platform queries and checks the exact three expected commands. The 3.10 binary was unpacked into ignored project storage. The optional alias creation failed there, and invoking the unpacked executable directly allowed validation to continue without a workstation-wide Python installation.

The remaining prerequisite for a scientific iteration is author selection in T-0001. Choose Q-0002 for the smallest reference study or resolve T-0002 first if selecting Q-0003. Q-0004 is a follow-up proposal. Wait to build a full workload suite or fit L0 parameters until the selected experimental boundary and accepted evidence justify those steps.
