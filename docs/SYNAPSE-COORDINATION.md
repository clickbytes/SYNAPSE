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
