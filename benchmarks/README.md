# Physical reference laboratory

The first milestone is a real reference baseline, not a fabricated demonstration. See ../docs/SYNAPSE-BENCHMARKS.md.

Run `python synapse.py doctor` to discover available executables and GPU telemetry capability. This is inventory only, not a throughput or power benchmark.

For CPU memory, see the [draft memory protocol](../docs/SYNAPSE-M01-MEMORY.md). The collector has a timing-free `--self-test` and a separate timed path. The Python launcher consumes a committed preregistered manifest and records one invocation. The offline review reads those artifacts and recalculates the analysis from raw stdout.

Use a pinned llama.cpp build with CPU and CUDA backends; verify supported options using that exact build's `llama-bench --help`. Example command shapes (not yet executed or guaranteed for every version):

```sh
llama-bench -m /path/to/local-model.gguf -p 128 -n 0 -d 0 -b 1 -ub 1 -ctk f16 -ctv f16 -t 16 -ngl 0 -r 10 -o json
llama-bench -m /path/to/local-model.gguf -p 128 -n 0 -d 0 -b 1 -ub 1 -ctk f16 -ctv f16 -t 16 -ngl 999 -r 10 -o json
```

Adjust batch/thread/offload to actual backend behavior and preregister it. In llama.cpp, batch-size flags describe evaluation batching, not necessarily concurrent requests; verify the workload semantics. Check that GPU layers are actually resident and no unintended CPU offload occurs. The two example commands are not a benchmark protocol until the manifest, environment, exact model, comparison, warm-up and failure criteria are frozen and committed.

During M01, use the statistical checker and analysis. Preserve stdout/stderr, exit status, hardware inventory, model hash and raw samples; use ignored dist/synapse/ for runs. Do not claim energy without measurement. Do not put models or private file paths in public commits. Keep CPU-only tests possible.

The [M01 preflight draft](../docs/SYNAPSE-M01-PREFLIGHT.md) specifies how to compare normalized fixed-token CPU and CUDA outputs, document device placement and assess VRAM headroom before the throughput run.

The manifest requires iteration_id in I-NNNN form, question_id in Q-NNNN form and a full lowercase 40-character llama.cpp commit hash. These syntax checks do not verify that native records exist, link to each other or contain a committed prediction. Before launch, review the native records and exact build provenance independently.

All workload, reference, protocol and budget sections must be JSON objects. External warm-up commands must precede the measurement for their cell and backend. Completion status refers to process execution. A post-run check against the manifest and actual build is still required before accepting any result, as tracked by T-0005.

`run_frozen_matrix.py` is the first runner. It accepts only a manifest marked `preregistered` with native iteration/question IDs, exact model and executable SHA-256 values, CPU and CUDA command rows, a quality gate, measurement boundary, stopping rule and time budget. Each command row stores its exact argument vector with one `{model}` placeholder, a workload cell and either `warmup` or `measurement` phase. Commands must explicitly set `-p` and `-n` (or one `-pg` pair), context depth, batch and microbatch, host threads, KV types, offload layers, JSON output and repetitions. A cell represents one scalar workload/configuration row; split comma sweeps into separate cells. CPU and CUDA commands must match in every argument except `-ngl` and `-r`; warm-up and measurement commands for the same backend must match except `-r`. CPU must request `-ngl 0`; CUDA must request positive offload or `-1`. These checks validate requested arguments, not actual GPU residency or execution placement. `protocol.warmup` counts separate warm-up command invocations; set it to `0` to rely on llama-bench's built-in warm-up and do not pass `--no-warmup`. If external warm-up commands are registered, pass `--no-warmup` on every invocation to avoid double-warming. Each cell/backend must have the declared number of separate warm-up commands and one measurement command whose `-r` count matches the registered repetitions. A positive `budget.max_output_bytes` is required. If a command's stdout and stderr together would exceed the remaining cap, they are not stored; only their byte counts and hashes are retained and later commands are skipped. The runner captures each command's output in process memory until that command exits. It invokes commands in manifest order without a shell and writes the manifest, host inventory, retained raw output, return codes and checksums to ignored `dist/synapse/`. It does not measure energy. The planning fixture above is rejected by design. Do not invoke the runner until the prediction and manifest are committed.

The runner refuses to start unless the preregistered manifest's exact bytes exist in a file at project `HEAD`, it can identify the project Git commit, and the worktree is clean. This binds the manifest and code to the recorded revision. The host inventory artifact also includes the repository's `experiments/inventory/host-2026-12-14.json` snapshot with its SHA-256, and preserves fresh `synapse.py doctor` output. This records the inventory's capture date rather than treating it as a new hardware measurement.

The first nonzero exit stops the matrix. Later commands are recorded as skipped. In `run.json`, `complete` describes process completion and `evidence_class` stays null even on success. Preserve this raw record. Classify evidence separately after reviewing JSON, workload identity, placement, numerical quality and completeness. Stop criteria expressed in prose still require supervision.

For retained artifacts, use `python -m benchmarks.verify_captured_run dist/synapse/RUN_ID` to print a separate verification report. The initial checker targets single-row pure prefill or decode commands. It checks capture consistency and leaves scientific acceptance unverified. A build-commit prefix only establishes consistency with the declared hash. Independent build provenance, actual device placement, fixed-input numerical quality and the selected build's standard-deviation convention remain necessary. The checker leaves the raw directory unchanged.

The verifier exits 1 on detected inconsistencies and 0 otherwise, including unresolved cases. Automation must inspect errors, unresolved and checks_passed. The checks_scope field limits that boolean to captured artifact consistency. Status and scientific_acceptance remain unverified even for consistent captures. Recorded model and executable hashes are compared across artifacts without reopening those binaries, so coordinated changes to all records cannot be detected from this capture alone.

Reported type_k and type_v must match -ctk and -ctv. Missing fields are unresolved. The analyzer applies the S-0007 standard deviation convention to a full reported match of the reviewed revision when used standalone. For a captured run it requires the manifest to register that full revision and accepts a corresponding reported prefix of at least seven characters. The absolute tolerance includes mean rate times 1e-5 to allow rounding of individual serialized rates. Other revisions retain an unreviewed convention marker.

Example invocation after preregistration (replace paths with local files; do not commit them):

```sh
python benchmarks/run_frozen_matrix.py --manifest experiments/configurations/llama-baseline.json --model /local/path/model.gguf --bench /local/path/llama-bench
```

## Descriptive JSON analysis

After a successful run, pass one raw `llama-bench -o json` stdout file to the checker:

```sh
python benchmarks/analyze_llama_bench_json.py /path/to/measurement.stdout.txt --repetitions 10 --output /path/to/analysis.json
```

The checker verifies the per-row sample arrays and repetition count, checks sample throughput against duration and token count, hashes the exact input bytes, and reports descriptive statistics separately for each row. Review its quality-check warnings before interpreting the summary. It does not merge duplicate rows, rank CPU against GPU, calculate confidence intervals, infer placement from the `backends` field, or produce energy estimates. The output itself marks raw input provenance unverified; hardware, artifact and execution-placement checks still depend on the frozen manifest and independent run records. The inspected output implementation is recorded in ../sources/S-0004.md, but remains unpinned and must be checked against the selected build. Parser fixtures are synthetic and are not benchmark evidence.
