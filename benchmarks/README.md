# Physical reference laboratory

The first milestone is a real reference baseline, not a fabricated demonstration. See ../docs/SYNAPSE-BENCHMARKS.md.

Run `python synapse.py doctor` to discover available executables and GPU telemetry capability. This is inventory only, not a throughput or power benchmark.

Use a pinned llama.cpp build with CPU and CUDA backends; verify supported options using that exact build's `llama-bench --help`. Example command shapes (not yet executed or guaranteed for every version):

```sh
llama-bench -m /path/to/local-model.gguf -p 128 -n 64 -b 1 -t 16 -ngl 0 -r 10 -o json
llama-bench -m /path/to/local-model.gguf -p 128 -n 64 -b 1 -t 16 -ngl 999 -r 10 -o json
```

Adjust batch/thread/offload to actual backend behavior and preregister it. In llama.cpp, batch-size flags describe evaluation batching, not necessarily concurrent requests; verify the workload semantics. Check that GPU layers are actually resident and no unintended CPU offload occurs. The two example commands are not a benchmark protocol until the manifest, environment, exact model, comparison, warm-up and failure criteria are frozen and committed.

During M01, add the statistical checker and analysis. Preserve stdout/stderr, exit status, hardware inventory, model hash and raw samples; use ignored dist/synapse/ for runs. Do not claim energy without measurement. Do not put models or private file paths in public commits. Keep CPU-only tests possible.

`run_frozen_matrix.py` is the first runner. It accepts only a manifest marked `preregistered` with native iteration/question IDs, exact model and executable SHA-256 values, CPU and CUDA command rows, a quality gate, measurement boundary, stopping rule and time budget. Each command row stores its exact argument vector with one `{model}` placeholder, a workload cell and either `warmup` or `measurement` phase. Each cell/backend must have the declared number of warm-up commands and one measurement command whose `-r` count matches the registered repetitions. It invokes commands in manifest order without a shell and writes the manifest, host inventory, raw stdout/stderr bytes, return codes and checksums to ignored `dist/synapse/`. It does not measure energy. The planning fixture above is rejected by design. Do not invoke the runner until the prediction and manifest are committed.

Example invocation after preregistration (replace paths with local files; do not commit them):

```sh
python benchmarks/run_frozen_matrix.py --manifest experiments/configurations/llama-baseline.json --model /local/path/model.gguf --bench /local/path/llama-bench
```
