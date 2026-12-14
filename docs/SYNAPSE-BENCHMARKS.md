# Physical benchmark and calibration protocol (proposal)

Freeze an experiment manifest before measuring. No example value in this document is a measured result.

## Workload matrix

Begin with a small legal GGUF dense decoder model that fits in both CPU RAM and GPU VRAM (allow room for KV cache and runtime buffers). Use identical model SHA-256, tokenizer and quantization for CPU/GPU. Record exact prompt/token lengths, context length, batch, thread settings, GPU offload and model/runtime revisions. Initial prompt lengths 128/512/2048, decode lengths 64/128, batch 1; select a feasible subset in preregistration. Later add larger models and hybrid CPU/GPU offload as distinct scenarios. Do not compare a partially offloaded large model to a fully resident small model and call it architectural superiority.

## Measure

- CPU and GPU bandwidth/latency (sustainable measurements distinct from manufacturer peaks); operator GEMM/GEMV, attention, quantization/dequantization, KV cache; LLM prefill and decode separately.
- TTFT, TPOT, tokens/s, median, dispersion and p95 where sample count supports it. Raw repetitions, warm-up, timing boundaries, failures, memory usage and OOM conditions. Use repeated trials (initial proposal >=10, preregister exact count and randomization).
- Idle and loaded power at the same system boundary; wall-meter energy is preferred, driver telemetry is component power only. Integrate samples over the measured interval, disclose sampling rate, idle subtraction policy, and uncertainty. Missing power is null, never zero.
- Exact host CPU model and topology, RAM channels/speed, GPU/VRAM/driver, OS, compiler/backend, power limits, clock settings, ambient/temperature and throttling. Close unrelated workloads; do not change clock or voltage automatically.
- Correctness: deterministic operator reference tolerances, model quality/perplexity or fixed task evaluation, same model and tokenizer. Numerical/quantization differences must be disclosed.
- Separate model-load/initialization from warm inference; report both if relevant. Distinguish benchmark synthetic token sequences from interactive application experience.

## Calibration

Split measured workloads into calibration and frozen holdout by shape/context or family. Fit only calibration data. Record residuals and prediction intervals; compare with analytical lower/upper bounds. Establish an independent reference for novel memory/interconnect parameters. Do not claim validation of novel silicon from a GPU fit.

## Evidence classes

measured: actual hardware observations, with raw provenance.
simulated: output from identified simulator, configuration, fidelity, calibration domain.
derived: formal or analytical bound with explicit assumptions.
reported: external source and reading limits.
target: unverified project goal.
synthetic: fixture/mockup only; never included as measured.

Commit small summaries/checksums; keep large raw files outside Git with durable storage. Register deterministic analysis of frozen files through reproduction.json after reviewing commands and input/output checksums. Statistical validation of new physical trials uses a separate domain test, not exact elapsed-time file equality.
