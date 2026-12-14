# Physical reference laboratory

The first milestone is a real reference baseline, not a fabricated demonstration. See ../docs/SYNAPSE-BENCHMARKS.md.

Run `python synapse.py doctor` to discover available executables and GPU telemetry capability. This is inventory only, not a throughput or power benchmark.

Use a pinned llama.cpp build with CPU and CUDA backends; verify supported options using that exact build's `llama-bench --help`. Example command shapes (not yet executed or guaranteed for every version):

```sh
llama-bench -m /path/to/local-model.gguf -p 128 -n 64 -b 1 -t 16 -ngl 0 -r 10 -o json
llama-bench -m /path/to/local-model.gguf -p 128 -n 64 -b 1 -t 16 -ngl 999 -r 10 -o json
```

Adjust batch/thread/offload to actual backend behavior and preregister it. In llama.cpp, batch-size flags describe evaluation batching, not necessarily concurrent requests; verify the workload semantics. Check that GPU layers are actually resident and no unintended CPU offload occurs. The two example commands are not a benchmark protocol until the manifest, environment, exact model, comparison, warm-up and failure criteria are frozen and committed.

Implement an explicit runner and statistical checker during M01. Preserve stdout/stderr, exit status, hardware inventory, model hash and raw samples; use ignored dist/synapse/ for runs. Do not claim energy without measurement. Do not put models or private file paths in public commits. Keep CPU-only tests possible.
