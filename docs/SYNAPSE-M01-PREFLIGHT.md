# M01 preflight protocol draft

**Status:** proposal for author and independent review, not an adopted method or authorization to run. [T-0001](../tasks/T-0001.md) and [T-0002](../tasks/T-0002.md) retain the author's choices. No model, build, numerical tolerance or placement method has been selected; no physical preflight or benchmark has been performed. The [hour plan](SYNAPSE-HOUR-PLAN.md) describes the proposed comparison and [T-0005](../tasks/T-0005.md) tracks remaining provenance and output checks.

## Before any physical check

1. The author selects the first question, model and permitted acquisition path, build path, workload, resource caps and quality and placement gate. Obtain only authorized artifacts. Record model SHA-256, source revision, executable SHA-256, build provenance, and exact-build behavior and options. A source revision or executable hash by itself does not establish their relationship.
2. Define a fixed token sequence and serialization, including token IDs, ordering and context position; record the exact input bytes and SHA-256. Freeze the reference output representation, extraction method, comparison implementation and its version or hash. Verify that both backends receive identical tokens, workload and numerical settings, including model, quantization and cache types; the registered device selection and offload differ. Do not rely on sampled text alone to establish equivalence.
3. Before collecting physical results, select the numerical quantities, comparison positions, absolute and relative tolerances, aggregation and acceptance rule. State how zeros, non-finite values, missing tokens and shape mismatches are handled. Justify tolerances independently of the outputs to be judged. State whether the rule applies to every required position and output component or a specified subset; define that subset in advance. If a valid fixed-token output interface cannot be verified for the selected build, leave the gate unresolved.
4. Freeze the placement evidence method, device identification, VRAM observation method and coverage for the registered contexts and configurations. Specify time, storage and output caps for preflight as well as the separate benchmark cap, and define abort conditions. Confirm the methods can distinguish CPU execution from requested GPU offload and can support the proposed full-residency decision. Record known limitations and the evidence required for each cell.
5. Open the authorized iteration, commit its prediction separately, then commit the manifest, check methods, command order and caps before physical checks. Follow [T-0002](../tasks/T-0002.md); do not change the registered method after seeing results. If prerequisites cannot be frozen or resources are insufficient, defer the physical work.

## Fixed-token numerical gate

Using the registered method, execute the same fixed input on CPU and CUDA with the selected model and build. Preserve the raw input and outputs or their permitted retained form, output hashes, invocation and settings, timing of the checks, exit status, environment, and any diagnostic errors. Link each output to its input, model, executable and manifest hashes. Verify the input identity and output shape before applying the frozen comparison. Record the compared quantities, observed differences, tolerance and the resulting decision without adjusting the threshold to fit the observations.

A verified violation of the registered rule is a **fail** for the affected configuration. Missing output, non-finite data, a mismatch in input identity, an unsupported interface, interrupted execution or incomplete coverage is **inconclusive**, unless the registered rule explicitly classifies that condition as a failure. Never treat missing data as zero or as a pass. A pass covers only the specified inputs, outputs, configurations and tolerance; it does not prove general model equivalence.

## Placement and VRAM gate

Capture the registered placement evidence for both paths and each required configuration, including device identity and observations sufficient to assess model-layer residency and unintended CPU offload. Keep exact-build diagnostics and independent runtime telemetry with timestamps and configuration identifiers. Record measurement method and limitations; requested offload settings or a backend label alone do not prove execution placement. Record available affinity and scheduling details where relevant, without inferring core placement from thread count.

For a selected Windows build, resolve a registered critical library call and record the module containing that function address from within the same process and phase. A module pathname and the digest of its on-disk file document that association. Preserve file identity and the time of observation, and check whether stubs or forwarded exports obscure the implementation. A broader process module snapshot can document modules visible at its registered capture point. Loads and unloads during enumeration can make the snapshot incomplete or incorrect. These observations leave complete dependency history and GPU execution placement to other controls. [Windows address lookup](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulehandleexw) [Windows module enumeration](https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-enumprocessmodulesex)

The saved CUDA inventory reports runtime and driver API version 13.2 while the inventory binary was compiled using 13.4 headers. Record runtime and driver versions in the selected process and verify the actual kernel image for SM 8.6. CUDA minor-version compatibility can permit a native target build while features needing a newer driver or PTX JIT still fail. Treat version metadata and compile-only CUDA artifacts as separate readiness checks. [Local CUDA inventory](../experiments/inventory/host-cuda-2026-12-15.json) [CUDA compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html#application-considerations-for-minor-version-compatibility)

For the CUDA configuration, record VRAM usage and available capacity using the frozen observation method at the registered context and workload conditions, including runtime and context allocations. Record competing usage and coverage limits. Weight file size alone is not a fit test; a single telemetry snapshot cannot establish a peak unless the registered method supports that conclusion. If the chosen method cannot establish the required full-residency fit, mark the gate inconclusive.

For the traceable Qwen3-4B option, suppose one sequence stores both K and V in FP16 for 36 full-attention layers with 8 KV heads and head width 128. The logical populated cache adds `36*8*128*(2+2) = 147,456` bytes per cached position. That gives 18 MiB at 128 positions, 27 MiB at 192 and 4.5 GiB at 32,768. These calculations use the declared model dimensions and hypothetical cache settings. The weights, runtime workspace, block or page alignment, reservation policy and concurrent display allocations require separate evidence. Fit of the long context and actual peak VRAM remain unresolved. [Model metadata](../sources/S-0002.md)

Verified wrong placement, unintended offload or insufficient VRAM fails the affected configuration. Missing, ambiguous or incomplete placement or memory evidence leaves it inconclusive. Preserve failed attempts and artifacts; do not silently substitute a smaller workload or different allocation.

## Benchmark and interpretation boundary

The pinned stock `llama-bench` builds synthetic token IDs internally. Matching its model, dimensions and command flags leaves the token IDs consumed by each performance process unverified. A fixed-token preflight digest applies to the separate quality artifact. To answer an identical-input performance question, select a benchmark method that consumes the registered token sequence and retains its actual phase and repetition input identities. Freeze and review how it constructs or restores the depth state, and record any instrumentation that changes the timing boundary. A separately scoped stock-tool measurement can describe throughput at matching synthetic workload shapes. [S-0007](../sources/S-0007.md)

Only configurations passing the registered preflight gates may enter the proposed paired measurement, subject to the author's approved scope and caps. Record preflight separately from the benchmark; diagnostic instrumentation and preflight timings are not throughput samples. A cap, missing pair or incomplete gate leaves the comparison inconclusive. Preserve all raw outputs and run the separate capture verification after measurement; a complete process or passing capture checks does not by itself establish placement, numerical quality or scientific acceptance.

[S-0007](../sources/S-0007.md) describes selected output conventions for one candidate source revision only. Verify conventions for the actual selected build and retain independent build provenance. The proposed benchmark does not measure whole-system energy, and within-process repetitions do not establish repeatability across launches. Any changed method or budget requires a newly registered attempt, preserving the original and its outcomes.

## Draft normalized comparison artifact

Record the fixed token input digest under `protocol.fixed_token_input_sha256` before using manifest mode. The comparison report records the checked manifest digest. A successful comparison still requires review of raw-output provenance and the normalization method.

The proposed input format `m01-fixed-token-input/0.1` declares a vocabulary size and an ordered `batches` array for one sequence. Each batch declares `phase` and a list of `tokens`, with explicit `position` and `token_id` for each token. Positions start at zero and continue across the phases present, in depth, prefill and decode order. A schedule may omit phases for a prefill-only or decode-only cell, and decode batches carry one token. Register the phase counts required by each cell. `python -m benchmarks.check_fixed_token_input INPUT.json` reports those counts and hashes the exact file bytes for the manifest. The selected build must verify the model vocabulary and record the actual scheduled inputs it consumed. A matching input hash in a separately produced report remains a declaration until linked to execution.

The candidate source at `9fcc40d3d4c42d8187e567243f840899985929e0` exposes explicit tokens and positions through `llama_batch`, output selection through `llama_batch_ext_set_output_logits`, and indexed retrieval through `llama_get_logits_ith`. The retrieved header SHA-256 is `c959c06ffe64453f92101420bcd152dae5874a7751232b84679bb637322580a0`. Verify position mapping and getter lifetime with the actual selected API before writing an extractor. [Pinned header](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/include/llama.h#L1093)

The model loader reports offloaded layers. The retrieved source SHA-256 is `dfc03b94e395ce594e33dedfdf905e52de66059eb62ebc3210646b2e27953539`. Record these diagnostics alongside independent placement and memory evidence. A layer count alone cannot establish where every operation ran or the peak VRAM use. [Pinned model loader](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/src/llama-model.cpp#L2122)

Compare two retained artifacts with `python -m benchmarks.compare_fixed_token_outputs CPU.json CUDA.json --manifest MANIFEST.json`. Store numeric `atol` and `rtol` under `protocol.fixed_token_tolerances` and the output-producing helper's hash under `protocol.fixed_token_executable_sha256`. Both artifacts must identify the exact manifest bytes, its model and its preflight helper. Record the benchmark binary separately. Explicit tolerance arguments remain available for standalone checks. The JSON report exits with 0 for pass, 1 for fail and 2 for inconclusive. Keep the report, manifest and both input files with the preflight evidence.

A bounded preflight can retain complete vocabulary rows at a fixed set of positions selected before either result is seen. For an illustrative 151,936-component vocabulary, six FP32 rows occupy 3,646,464 raw bytes per backend, before metadata or JSON conversion. The fixed-shape gate covers those rows. Separately declare which outputs the backend computes and which outputs the helper retains. Requesting extra logits can change the work and memory footprint of a selected implementation, so collect this diagnostic outside the benchmark timing interval.

Add `--input-file INPUT.json` in manifest mode to validate the schedule and check its exact digest against the manifest. The report includes the per-phase counts for the checked file. A missing, malformed or changed supplied file leaves the comparison inconclusive. A comparison without the file uses the declared digests. Both modes leave actual backend consumption unverified.

Supply both `--cpu-raw CPU_RAW` and `--cuda-raw CUDA_RAW` to check the retained output bytes against the corresponding normalized artifacts' declared raw hashes. Missing or mismatched files make the comparison inconclusive. Reproduce the normalization separately from those raw artifacts and record the extractor identity. Matching hashes confirm which files were submitted for review.

Declare `protocol.fixed_token_scopes` as a list with one object per required `configuration_id`, plus `quantity`, `dtype` and the ordered `positions` and `components` for that configuration. The normalizer uses the schema's fixed position/component axis order. The comparator checks that both artifacts match the same registered scope. This catches a case where CPU and CUDA report identical data for the wrong quantity or positions. For a registered preflight, require `scope_status: matched` as well as comparison success. A legacy manifest without scopes may still yield a descriptive comparison with `scope_status: undeclared`.

A scope ID names a preflight configuration. The protocol must state which benchmark cells it covers and why the numerical gate transfers to them. A matching scope alone does not link a preflight run to a performance cell.

For a selected fixed-input helper, capture submitted tokens, positions, phase and sequence at the API boundary. Retain each call's result and distinguish submission, successful return and synchronized completion. Record the initial context or the hash and covered positions of a restored state. Bind the records to manifest, model, input and helper bytes and preserve requested output indices and raw data for replaying normalization. This proposal depends on the selected API and build. Logging the intended schedule alone cannot show whether the helper submitted an altered buffer or whether a failed call completed any work.

This is a proposed interchange shape, not an implemented parser or a claim that the selected build exposes these quantities. Freeze the concrete extraction and serialization rules before running. Retain raw outputs separately; normalization must be reproducible from them. Each artifact identifies one backend, configuration and independent subprocess invocation:

```json
{
  "schema": "m01-fixed-token-output/draft",
  "manifest_sha256": "<digest>",
  "input_sha256": "<digest>",
  "model_sha256": "<digest>",
  "executable_sha256": "<digest>",
  "backend": "<cpu or cuda>",
  "configuration_id": "<registered configuration>",
  "invocation_id": "<unique registered invocation>",
  "raw_output_sha256": "<digest>",
  "quantity": "<registered numeric quantity and units>",
  "dtype": "<serialized numeric representation>",
  "axes": ["position", "component"],
  "positions": ["<registered token position identifiers>"],
  "components": ["<registered component identifiers>"],
  "values": [["<numeric values in declared axis order>"]]
}
```

The actual arrays must be numeric, rectangular and finite, with lengths and ordering matching the declared axes and identifiers. The schema illustration uses placeholders and does not prescribe a tensor size. Register how positions map to input tokens and how components map to the selected output quantity. CPU and CUDA artifacts must have identical quantity, units, axes, identifiers, shape, input and configuration identity except for the registered backend difference. A changed or unavailable mapping makes comparison inconclusive. Record the extractor and normalization implementation and hashes alongside the artifacts.

For each registered element, use CPU as the reference `c` and CUDA as the comparison `g`. A proposed elementwise rule is `abs(g - c) <= atol + rtol * abs(c)`, with nonnegative `atol` and `rtol` chosen and justified before physical checks. Register the aggregation rule and required coverage, including whether every element must pass. Preserve the maximum observed absolute error and the location of each violation or an explicitly registered bounded representation of violations. Non-finite values, missing elements, changed axes or unequal shapes cannot pass; apply the preregistered failure or inconclusive rule. This rule does not establish that CPU is an exact ground truth.

Register whether the artifact covers all output components and positions or a specified sample. For a sample, fix the selection method, seed if applicable, and selected identifiers before observing results. State assumptions about determinism, tokenization, numerical representation and backend settings. A passing sample supports only that sample; it does not establish full-output equivalence.

Register the number and order of independent CPU and CUDA subprocess invocations and the rule for comparing them, including within-backend variation. Samples from a single process are not independent subprocess repeats. If the required independent invocations are absent or interrupted, mark repeatability inconclusive; do not infer it from the benchmark's repetitions.

The transfer from preflight to uninstrumented performance runs requires matching model and executable hashes, input or workload identity as applicable, registered numerical settings, device and placement, and relevant environment. Record any diagnostic instrumentation and assess whether it changes execution or memory placement. Recheck placement and relevant settings under the uninstrumented measurement conditions using the preregistered evidence method; the preflight alone does not establish their persistence. Any unverified difference limits the gate's applicability to the performance run and leaves the affected comparison inconclusive.
