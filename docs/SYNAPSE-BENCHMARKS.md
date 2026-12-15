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

## Telemetry boundary

On the local GPU, a one-shot `nvidia-smi` query returned both board power fields, GPU temperature and clock event states. The GPU reported nonzero utilization, and the memory-temperature field returned `N/A`. The query is a capability check. A momentary clock event state also cannot establish the absence of throttling during a later workload. [Raw local observation](../experiments/inventory/host-gpu-telemetry-2026-12-15.json)

NVIDIA documents a trailing one-second window for average board power and a last measured value for instantaneous board power. Freeze the sensor field, device identity, host clock alignment, sampling and gap policy before collection. If the averaging window overlaps warm-up, idle or another workload, the affected interval cannot establish the isolated energy of a short phase. Use a matched wall-meter interval for whole-system energy comparisons and keep board telemetry as a separate diagnostic series. [NVIDIA power fields](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-power-readings)

For a future instantaneous-sample integration, preregister the exact meter and electrical boundary, clock alignment and measurement interval, cadence, maximum gap and endpoint policy. Preserve timestamped watts and explicitly mark missing or invalid readings. A candidate numerical method integrates linearly between adjacent valid samples with bracketing endpoints. An unsupported endpoint or excessive gap leaves full-interval energy missing. Keep gross energy and any separately measured same-boundary idle reference distinct. Quantify uncertainty only where sensor calibration, clock alignment and between-sample behavior support it. Repetition spread addresses a different source of variation. Treat trailing-window averages with their own observation model and declare how their windows overlap the registered interval.

`benchmarks.energy_reference_analysis.integrate_instantaneous_power` implements this point-sample arithmetic on timestamps already mapped to one clock. It clips supported segments at the interval endpoints, reports supported duration, and leaves total joules null when any required span lacks adjacent valid readings. A host poll timestamp can lag the sensor reading it retrieves. Overlapping polls and fast polling can repeat a reading without increasing the sensor's temporal resolution. Account for sample age and clock alignment in the measurement model before using the helper. Complete arithmetic coverage by itself leaves energy and timing uncertainty unquantified.

A published board comparison found effective averaging in some fields called instantaneous, with behavior varying across tested cards and drivers. Its inventory includes an RTX 3070 Ti. The local driver and exact field still need independent validation before applying a point-sample model to that telemetry. Keep a long, steady window and a short, phase-sensitive interval as separate questions. [S-0019](../sources/S-0019.md)

The installed NVML library exports a cumulative GPU-energy query. NVIDIA defines its unit as millijoules since driver reload on supported devices. If the selected device supports it, a matched pair of readings can supply a counter difference with the same device identity and counter epoch. Register query timing, effective update behavior, synchronization and the electrical boundary before use. A reset or lost device leaves the interval invalid; a nondecreasing reading alone cannot establish that the driver and device stayed in the same epoch. The export only establishes that the local library has the entry point. No cumulative reading or sampled telemetry was taken in this check. [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
- Separate model-load/initialization from warm inference; report both if relevant. Distinguish benchmark synthetic token sequences from interactive application experience.

## Dense projection candidate

Use the same finite FP32 weights `W[M,K]` and activations `X[K,N]` on each backend for `Y = W X`. Select a single-column cell for GEMV and a distinct multi-column cell for GEMM, holding `M`, `K` and the weights fixed across those cells. In each cell, register dimensions, operation and transpose flags, leading dimensions, contiguous column-major little-endian input bytes, and exact input digests. Count `2*M*K*N` conventionally using two operations per multiply-add. The multi-column cell counts columns in one call. Independent process repetitions answer a separate question.

A small rectangular, asymmetric fixture can catch swapped dimensions or transposition. It should include mixed signs and values chosen to expose conversion to reduced precision. For measurement inputs, compare outputs against an independent higher-precision dot-product reference on a preregistered coverage set. Record absolute and relative tolerances, how values near zero and nonfinite values are treated, and which outputs actually passed. Use an optimized CPU BLAS and optimized cuBLAS at the same declared precision and quality policy. Register backend threads, workspace, math mode and any relevant environment overrides. NVIDIA documents `CUBLAS_COMPUTE_32F` for FP32 compute and intermediate storage of at least 32 bits and lists separate reduced-precision fast modes. Check the effective mode in the exact local build. [cuBLAS compute types](https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t)

`benchmarks.projection_fixture.projection_fixture()` supplies exact column-major bytes and hashes for one synthetic `M=2`, `K=3` case and two input widths. The first output is `2^-15` and becomes zero if the relevant weight `1 + 2^-15` rounds to `1` before multiplication. The hand-derived result and a separate standard-library dot product agree. Check the exact first output when using this fixture to detect that rounding. Its small dimensions can select different library code paths from a measurement shape.

Report CPU resident call time and GPU device-event time with explicit synchronization and the same logical operands. Retain setup and transfers outside those intervals as separate observations. A fair end-to-end comparison needs a shared host-wall boundary and explicit input/output residence on both sides. A one-column versus multi-column throughput difference includes the effects of shape, reuse and backend dispatch. It does not isolate a cause without additional controls.

Local metadata checks found NumPy 2.5.4 with wheel-bundled OpenBLAS configured as `0.3.34.106.0 USE64BITINT DYNAMIC_ARCH` and exports `scipy_cblas_sgemv64_` and `scipy_cblas_sgemm64_`. Treat these exports as properties of this artifact and verify the integer ABI before any native integration. The toolkit's x64 `cublas64_13.dll` loaded by absolute path in a metadata-only check, and `cublasGetVersion` returned `130700` with a null handle. The observed OpenBLAS and cuBLAS DLL hashes were `ed4f167a5330424524f45258e7ca2c8d7f03c0cba1f30ee4985553ac1f88ecf8` and `1119dbca0a808e0c8850bb4221e330daf0b5ddb348d62d37b6ac533854723df9`, respectively. A selected benchmark still needs actual loaded-module identity, exact dependency closure and confirmed numerical mode. No BLAS operation was run in these checks.

A separate timing-free engineering check used the `sgemv` and `sgemm` functions in SciPy 1.18.1's `scipy.linalg.blas`, with `OPENBLAS_NUM_THREADS=1` set before import. The little-endian fixture operands were viewed as column-major arrays. With `alpha=1` and `beta=0`, both output byte strings matched the hand-derived targets. The observed SciPy package's OpenBLAS DLL SHA-256 was `197ee2fc9b4d071f7e048078cac741151a6585d871061cf5f88c0c73e31963a5`, a distinct artifact from NumPy's wheel DLL. This check covers the tiny synthetic CPU outputs under those conditions. No elapsed time or CUDA result was recorded.

## Quantization candidate

`benchmarks.q4_0_fixture.q4_0_fixture()` supplies one synthetic FP32 input, its expected little-endian Q4_0 block and the separately expected FP32 decode. The tied extrema select a scale of `+1`. The half steps distinguish the reference rounding rule and one value exercises the upper-code cap. Compare decoded values against their reconstructed outputs because the format is lossy. The compact stored block is 18 bytes for 32 values, and the standalone decoded output occupies 128 bytes. These counts describe the fixture's logical payload. [S-0020](../sources/S-0020.md)

A future measurement must bind the input bytes, layout, encoded type, output precision, backend call and synchronization to the selected build. Testing the standalone decode can catch block ordering and precision mistakes. A fused quantized dot product or model layer has a different work and traffic boundary and needs its own reference check.

## Attention and KV-cache candidate

Separate the forward attention operator from the Q/K/V projections and cache allocation. Register query and key sequence positions, the exact causal mask, head mapping, score scale, accumulation and output precision, and whether the current K/V entry is already visible. For a common causal prefill of `P` tokens starting at position zero, the number of eligible query/key pairs per head is `P*(P+1)/2`. With a single decode query and `T` previous keys, it is `T+1` when the current key is visible. A one-row causal mask derived from array indices alone can select the wrong context if the query is at an offset. Test that offset and a future key with a distinct value to detect accidental unmasking.

`benchmarks.attention_fixture.attention_fixture()` supplies one query at absolute position 2, four key positions and two KV heads shared by four query heads. The allowed logits are equal and give the expected group means `3` and `6`. The future value at position 3 makes an unmasked result differ. Treating the one-row query as position zero while retaining key positions 0–3 also changes the expected outputs, as does alternating the head mapping. This fixture targets the offset and mapping. Backend numerical comparisons need a declared tolerance, and a production kernel can select a different path for larger shapes.

A dense score and value contraction with head widths `Dk` and `Dv` counts `2*(Dk+Dv)` operations per eligible pair per query head, with two operations per multiply-add and with softmax excluded. This count describes the semantic work even if a kernel pads tiles or computes masked entries. Separately record populated cache storage and traffic over the selected interface. Grouped-query attention can reuse KV data while keeping arithmetic per query head. A fused algorithm can keep tiles of scores and probabilities on chip and avoid materializing full matrices in device memory. FlashAttention's published IO theorem treats a particular square forward-pass model. Use separate evidence for the selected decode shape and GPU path. [Grouped-query reference](../sources/S-0017.md) [Forward-pass IO model](../sources/S-0021.md)

## Time attribution candidate

Keep matched unprofiled phase timing and separately retained diagnostic traces. Explicitly map every trace interval to one clock and define which spans the trace actually covers before comparing operation durations. CUDA event elapsed time alone supplies a duration. Aligning it with CPU events needs clock mapping evidence. Record profiler configuration, capture overhead and timestamp accuracy.

`benchmarks.time_attribution.summarize_phase_intervals` accounts for half-open integer-nanosecond intervals inside a declared phase. Concurrent intervals of the same category count once for that category. It reports per-category coverage, time exclusive to each category, cross-category overlap, supported time with no named event, and time outside the declared observation support. These exclusive, overlap, unattributed and unknown durations partition the phase. Summing per-category coverage counts overlapping time more than once. A gap can contain unobserved work. Event occupancy cannot by itself establish the cause of delay or which operation lies on the critical path.

## Request latency candidate

Separate the operator or backend phase boundary from time observed by a requesting client. Client TTFT can include queuing, request and response transport, prompt processing and first-token generation. Register the start and observation points, token counting, handling of reasoning content, stream and context constraints. NVIDIA's AIPerf documentation distinguishes a first qualifying delivered chunk from internal generation and chunk-arrival gaps from aggregate token-normalized cadence. [AIPerf streaming metrics](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#streaming-metrics)

`benchmarks.token_timing.summarize_token_timing` describes one ordered observation stream on a common nanosecond clock. It reports elapsed time to the first qualifying token delivery and gaps between observed chunks. Individual intervals are available when each observed event carries exactly one verified token. Multi-token chunks leave their internal token times missing. Equal timestamps record a tie at the observation resolution. Interrupted delivery keeps its observed prefix and partial status. Generation-only tokens per second or inverse aggregate throughput does not recover the distribution of individual observed intervals.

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
