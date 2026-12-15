# Can a searched inference specialist beat the physical references?

**Executive conclusion, 15 December 2026.** The first candidate fails the registered robustness test. Its apparent advantage depends on service rates and measurement conditions that the experiment cannot guarantee. Continue with controlled memory and kernel measurements before investing in reinforcement learning, full RTL or an FPGA board. This finding rejects one design prediction. It leaves the general hypothesis open.

[Comparison tables](comparison.md) | [Dashboard](../../dashboard/index.html) | [Reproduction](README.md) | [Frozen specification](freeze.md) | [Quality ledger](quality.json)

![Memory hierarchy, execution flow and cluster design for A1](a1.svg)

## Physical observations

The workstation combines an i5-12600K, 128 GiB RAM and an RTX 3070 Ti. The four-process CPU pilot measured nine reads per process in reversed blocks. Both 256 KiB scans beat the 64 MiB counterparts by the registered margin (C-0070). Replication without compilation also passed, yet large-buffer rates changed substantially (C-0073). We cannot identify cache residency or DRAM traffic from these timings. During the post-build series a different GPU service was active. The archive label idle means only that the build had finished.

In the 64 MiB multithread scan, DERIVED rates rose from 11.76 GB/s at one P core to 23.04 at two and only 24.03 at six. The near plateau is consistent with shared bandwidth or scheduling limits. It does not isolate a memory controller. On the GPU, median dependent service rose from 128.61 to 259.03 ns/hop (C-0072). Device copy counted both directions at 541.62 useful GB/s, pinned host transfers about 12 GB/s each way, and pedantic FP32 SGEMM 14.49 TFLOP/s. These are different operation boundaries. The amortized 2.29 microsecond launch figure includes a small kernel. GPU and CPU chain times include different fixed costs.

For Qwen3-4B the selected input stream fixes every ID so that numerical discrepancies do not change later work. The original matrix stopped on a failed discrepancy gate at 1152 tokens (C-0075). The revised study retained four eligible training shapes and added six shorter shapes. Each continuation used five trials after a warmup. All passed the endpoint tolerances, although CPU and CUDA disagreed on the highest logit twice (C-0076). This measures teacher-forced service. Greedy generation may diverge. Logs record 37/37 CUDA layers and 288 MiB KV, including some host allocations. GPU utilization, clocks, temperature and power snapshots include the desktop. No reliable joules per token or matched power envelope follows.

## What limits service?

The Level 0 model divides dense operations by effective compute rate and logical bytes by effective bandwidth. With full overlap, the larger service sets time. The fitted rates absorb dispatch, synchronization, cache misses and quantization effects. Adding those effects again would inflate the estimate. The two reference coefficients per backend come solely from training phase medians. CPU fitted decode service is close to the six-core scan. GPU decode is below the copy rate. These agreements motivate a bandwidth intervention but cannot prove a bottleneck.

In the dense accounting, matrix projections dominate the prefill operation count. During decode, repeated weight consumption dominates the logical byte estimate at these lengths. The specialist model streams the body on every chunk or step. At 512 prompt tokens, halving assumed compute utilization increases predicted prefill from 113.21 to 225.62 ms. Halving bandwidth increases predicted 32-step decode from 212.55 to 421.11 ms. Substitution of the actual tensor sizes alone gives 114.42 and 212.71 ms. These are SPECULATIVE interventions (C-0078), not hardware ablations. The operator export counts projection, attention, approximate softmax, normalization, unpack, KV and activation work. Scalar operation counts do not give independent wall times. Sampling is outside the measurement. Per-kernel traces are still required to establish time dominance.

The frozen model failed all four p90 targets in validation and again in test (C-0077). Some runs showed sharp slowdowns as other activity varied. The 768-token GPU validation pair was especially slow. No slow observations were removed. The three shapes per split make p90 sensitive to a single observation. The recorded ranges and conditional bootstrap do not capture day-to-day uncertainty. Shared prompt prefixes further restrict generalization.

## What did search buy?

Across ten families, 3000 evaluations produced 2809 distinct proxy-legal designs. Evolution won the three paired minima by less than 0.005 percent each (C-0074). Equal legal budgets exclude invalid proposals from the score count. The run log reports their number and optimization time. D (fused dataflow) and J (hybrid) led the analytical screen. D led the 60 queue simulations ahead of H (mixed pools). The audit did not cover every family at Level 1. A1 was dominated on the original screen, a warning that changing fidelity changes the objective. Only 30 non-leading candidates were sampled for this check.

At the nominal rates A1 appears faster than these particular measured medians. At 70 percent service it loses three of six comparisons to CUDA. The 832-token adverse prefill win is under one percent. The tightest nominal bandwidth tie is about 396.38 GB/s of installed service for 320-token decode with other assumptions fixed. The 512-token prefill needs about 94.3 percent of the assumed effective compute rate to tie. Neither number is a specification guarantee. The joint stress case loses five of six GPU comparisons. A 6 MiB pool cannot retain the full model. Unmodeled collective reductions, spilling, a longer routing path, quantization work, thermal throttling or host synchronization could erase the apparent advantage.

A1's 109.47 W and 198.78 mm² are uncalibrated cost outputs. No process node, voltage, physical memory compiler or routable floorplan validates them. The 250 W cap is common only within the search. No measured equal-power CPU/GPU experiment exists. A timing-only design cannot demonstrate matched token quality. C-0078 rejects robust superiority, and the physical feasibility criterion independently remains unmet.

## Next decision

H01 and H02 need controlled traffic counters or bandwidth perturbations and independent residency evidence. H03 through H05 and H07 through H08 require matched interventions. H06 compares search to human design and remains open despite the small evolution-versus-random difference. No general exclusion follows from a sampled population.

Prioritize repeatable idle and loaded blocks, fixed affinity, randomized backend order and disjoint natural prompts. Resolve Q-0040 with matched periodic and nonperiodic IDs. Capture per-operator GPU traces and independent traffic counts before another search. A minimal hardware step would be a bit-accurate Q4_K block decoder, accumulator and KV tile with golden vectors, followed by synthesis, SRAM banking and a measured streaming interface. Gate a larger prototype on measured utilization and routing cost. The present evidence does not justify a full accelerator or a more expensive optimizer.

## Follow-up validation and handoff

The S3 experiment used a separate 384-token request immediately before forecasting each new target. For 192 and 448 tokens the pooled median absolute percentage error moved from 13.37 to 12.86 percent (C-0079). CPU errors increased while GPU errors decreased. The 704 CPU process was interrupted after warmup and three of five trials. Affinity changed during the partial run. Neither backend pair nor aggregate S3 gate is complete at 704. No S3 pass or optimizer revision follows.

The owner reduced the resource envelope during that last CPU process. All hardware work stopped. The new limit is up to eight CPU cores at 75 percent aggregate and at most 75 percent GPU utilization. No machine-wide setting was changed. The earlier reference data predate these limits. Use python -m analysis.replay for offline verification. T-0008 records the prerequisite for any new hardware campaign. Q-0040 is the next scientific question.
