# M01 repeatability: decision draft

This document proposes options for author review; it is not an adopted protocol or permission for physical work. [T-0001](../tasks/T-0001.md) and [T-0002](../tasks/T-0002.md) retain the question, model, build, workload and budget decisions. No benchmark time, output volume, thermal behavior or performance has been measured. Preregister the chosen design and prediction before physical checks under the [preflight draft](SYNAPSE-M01-PREFLIGHT.md).

## Decision and cost

The [hour plan](SYNAPSE-HOUR-PLAN.md) proposes four workloads at each of three thread counts, with one CPU and one CUDA process per cell. Each process produces ten within-process repetitions. One block is therefore 12 paired cells, 24 measurement processes and 240 requested repetitions, excluding built-in warm-up and all separate preflight and diagnostics. Runtime and raw bytes are unknown.

| Option for review | Measurement processes | Requested within-process repetitions | What it can show | Cost and limitation |
| --- | ---: | ---: | --- | --- |
| Two blocks with fresh processes | 48 | 480 | One repeated observation per backend and cell, with a reversed order for each pair. | Very little information about between-process variation; order and block conditions remain possible explanations. |
| Three blocks with fresh processes | 72 | 720 | One additional process observation per backend and cell, allowing a more informative descriptive spread. | One order must occur twice; extra cost and time effects remain. |
| More than three blocks | `24 × B` | `240 × B` | More process-level observations, if conditions and resources permit. | Cost grows with `B`; independence and stable conditions are not guaranteed by count. |

These are arithmetic projections at unchanged cell and repetition counts, not estimates of runtime or disk use. The original proposed 30-minute and 1 GiB caps apply to the initial proposal and cannot be assumed sufficient for multiple blocks. Ask the author to choose total and per-block time and output caps, separate preflight and diagnostic budgets, and whether a partial block consumes the remaining allowance. Include process startup, built-in warm-up, cooldown or waiting, telemetry and analysis in the appropriate declared wall-clock and storage budgets. The runner buffers each process's output before applying its output cap; that cap does not bound peak memory. Do not start a block whose approved budget and prerequisites are insufficient.

## Block order and identity

For a reviewable two-block proposal, block A follows the hour plan: thread groups 6, 10, 16, each visiting prefill 128, decode depth 128, prefill 512 and decode depth 512. The first backend for the four pairs is CPU, CUDA, CPU, CUDA at 6 and 16 threads and CUDA, CPU, CUDA, CPU at 10 threads. The other backend follows immediately in each pair.

Block B reverses the full list of pairs and reverses the starting backend for each corresponding cell. Every cell occurs once CPU-first and once CUDA-first across A and B. Freeze and review the complete command list and validate each block as a separate manifest, since the current runner accepts one measurement process per backend and cell in a manifest. Each pair retains the same workload, thread count, model, numerical settings and registered configuration except the intended backend and offload differences. Each occurrence is a fresh subprocess with its own block, pair and invocation identifiers. Reversed order balances ordinal position across two blocks. Thermal history and scheduling can still differ by block.

For a third block, an additional A-like order is a proposal, not a balance claim: each cell then has a two-to-one imbalance in first backend. More blocks could alternate A and B, but the order, number and analysis must be fixed in advance. Do not reorder after seeing results or select the more favorable block.

## Conditions and evidence

Use `python -m benchmarks.plan_repeatability BASE_MANIFEST.json --blocks B` to print the proposed ordering and counts. Keep the plan and the base manifest digest with the design notes. When freezing each block, use its projected invocation IDs as the command IDs and preserve the original cell names. Each block has its own manifest digest. Retain its full run summary even if it ends early. Structural accounting of which processes ran is separate from verifying each capture against its block manifest and reviewing quality, placement and thermal evidence.

Commit all block manifests alongside the selected runner before the first block where practical. The host inventory records the project commit. If blocks use distinct commits, inspect the differences that could affect capture and analysis and retain that review. Distinct block manifest digests are expected. Equal model and benchmark executable hashes leave changes to the surrounding runner and environment outside their coverage.

Before registration, specify Windows power and background-work conditions, available affinity and thread-placement information, warm-up method, inter-process and inter-block intervals, and the thermal and telemetry observation method. Register an operational rule for starting, pausing or stopping based on observable conditions and define its measurement coverage and limits. Preserve timestamps and raw observations, including competing load, unavailable sensors and interruptions. Do not invent a temperature threshold or equate instantaneous telemetry with stable thermal state. Diagnostics that change execution must remain separate from uninstrumented performance measurements.

Record the same provenance, quality and placement evidence for every required configuration and check that it applies under each performance block's actual conditions. Requested GPU offload and thread count alone do not prove execution placement. A failed gate excludes the affected configuration under the registered rule; missing or ambiguous evidence makes the affected comparison inconclusive. Preserve raw outputs, order and failures, including incomplete pairs and skipped processes. Do not replace missing results with zero, silently rerun, or shorten a registered block; preregister the handling of interruption and any separate replacement attempt.

## Estimands and reporting

Use `python -m benchmarks.review_repeatability_captures BASE.json --blocks B --minimum-complete-blocks MIN --capture block-1 CAPTURE_DIR`. Repeat `--capture` for each available block. Exit code 0 means the command produced a JSON report. Read the reported exclusions and coverage before interpreting the aggregate values.

The offline `summarize_repeatability` function takes positive finite medians in tokens/s keyed by planned invocation ID. Supply medians only after reviewing their capture and provenance. The minimum complete blocks per cell is an explicit input. Ratios divide the CUDA process median by the CPU process median for the same pair. The report retains incomplete pairs and their missing invocation IDs, so the descriptive median and range can be read alongside coverage and possible selective missingness.

The offline `review_captures` integration derives these medians from capture directories. It requires the derived block manifest to match the base manifest, including the budget, with only command ordering and invocation IDs changed. It verifies all captures individually, checks the stream hashes again for the bytes it analyzes, and excludes incomplete or inconsistent blocks with reasons. A short reported build revision remains unresolved in the capture verifier and therefore excludes a block from this automated path. Review full build provenance separately before deciding how to handle such captures.

Within each process, summarize its individual repetitions separately as descriptive within-process dispersion. For each completed paired cell and block, retain the two process summaries and their registered paired contrast. Across independent subprocess launches, describe the distribution of process summaries and paired contrasts by cell; the unit for between-process repeatability is the process or paired block, not each internal repetition. Register the summary, contrast and minimum completeness rule before collection. Two blocks cannot establish a stable distribution, and additional launches on one host do not establish generalization across machines or days.

Report completed versus planned blocks, all partial or invalid cells and reasons, resource use, environment and evidence limitations alongside any descriptive result. If the required block count, quality gate, placement, thermal evidence or paired outputs are missing, the registered repeatability question remains inconclusive. Separate prompt-processing from decode throughput and do not infer whole-system energy, end-to-end application latency or an architecture improvement from these measurements.
