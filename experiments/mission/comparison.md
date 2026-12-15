# Evaluation on untouched shapes

Q-0039 · 15 December 2026 · Qwen3-4B Q4_K_M · one sequence · FP16 KV · 32 fixed steps.

Observed columns are DERIVED from MEASURED durations. Reference estimates are SPECULATIVE under the joint validation rule. A1 and all resource-normalized scenarios are SPECULATIVE. Rates use the reciprocal of median phase duration. Observed ITL below is the mean within that median duration. No user-facing TTFT, wall-clock request rate or silicon speedup is implied.

The original matrix stopped on the 1152-token numerical failure. These S2 test shapes were collected after the A1 and reference freezes.

Reject robust superiority. The pessimistic A1 rate fails to beat observed GPU at 320 tg, 512 pp, 512 tg.

PP means prefill and TG means teacher-forced decode. The physical references missed their joint validation target. Nominal speed ratios are exploratory only.

## 320 prompt tokens

| Metric | CPU observed | GPU observed | CPU model | GPU model | A1 model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 47.983 | 1,825.855 | 78.270 | 5,174.540 | 4,533.003 |
| Decode tok/s | 6.209 | 118.309 | 9.461 | 130.772 | 152.153 |
| Adverse prefill tok/s | N/A | N/A | N/A | N/A | 3,173.177 |
| Adverse decode tok/s | N/A | N/A | N/A | N/A | 106.534 |
| Prefill ms | 6,668.969 | 175.260 | 4,088.421 | 61.841 | 70.593 |
| Mean decode ms/step | 161.053 | 8.452 | 105.701 | 7.647 | 6.572 |
| Sum of median phase times, ms | 11,822.680 | 445.739 | 7,470.852 | 306.542 | 280.908 |
| Decode vs observed GPU | 0.052 | 1.000 | 0.080 | 1.105 | 1.286 |
| Peak host working set MiB | 4,652.914 | 2,848.430 | N/A | N/A | N/A |
| Power W, design envelope only | N/A | N/A | N/A | N/A | 109.470 |
| Area mm², proxy only | N/A | N/A | N/A | N/A | 198.782 |
| External GB/s, installed assumption | N/A | N/A | N/A | N/A | 512.000 |
| Proxy decode MB/step | N/A | N/A | 2,541.849 | 2,541.849 | N/A |
| Proxy decode FLOP/B | N/A | N/A | 3.218 | 3.218 | N/A |
| Fitted effective GB/s | N/A | N/A | 24.048 | 332.402 | N/A |
| Endpoint quality | Pair passed | Pair passed | Timing only | Timing only | Assumed |
| Decode tok/s range | 4.34 to 6.90 | 102.37 to 122.95 | 34.37% error | 9.53% error | 106.53 to 174.95 |
| End-user TTFT | N/A | N/A | N/A | N/A | N/A |
| Physical bytes/token | N/A | N/A | N/A | N/A | N/A |
| Energy/token | N/A | N/A | N/A | N/A | N/A |
| Peak device allocation | N/A | N/A | N/A | N/A | N/A |

The first two ranges span repetitions. Model errors are absolute percentages of observed median time. A1 spans the registered service perturbations.

| Stress vs observed GPU | GPU ms | A1 ms | Tensor layout ms | Double routing ms | Combined ms | Min GB/s | Min compute fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp | 175.260 | 70.593 | 71.424 | 70.651 | 143.258 | 22.190 | 0.400 |
| tg | 270.478 | 210.315 | 210.384 | 218.323 | 417.958 | 396.380 | 0.111 |

The minimum is the first modeled tie or win while changing one variable. N/A means no tie within 512 GB/s or nominal compute. The combined stress halves installed bandwidth and compute utilization, doubles routing and unpack service, uses tensor sizes and adds one assumed 80 ns wait per operation.

| Shared bandwidth scenario | SIMD pp tok/s | A1 pp tok/s | SIMD decode tok/s | A1 decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 256 GB/s | 2,978.196 | 4,485.250 | 73.912 | 76.817 |
| 512 GB/s | 3,000.171 | 4,533.003 | 112.050 | 152.153 |

## 512 prompt tokens

| Metric | CPU observed | GPU observed | CPU model | GPU model | A1 model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 61.396 | 4,267.826 | 77.677 | 5,135.335 | 4,522.530 |
| Decode tok/s | 5.032 | 106.270 | 9.356 | 129.331 | 150.554 |
| Adverse prefill tok/s | N/A | N/A | N/A | N/A | 3,165.818 |
| Adverse decode tok/s | N/A | N/A | N/A | N/A | 105.414 |
| Prefill ms | 8,339.270 | 119.967 | 6,591.414 | 99.701 | 113.211 |
| Mean decode ms/step | 198.709 | 9.410 | 106.878 | 7.732 | 6.642 |
| Sum of median phase times, ms | 14,697.963 | 421.087 | 10,011.519 | 347.128 | 325.760 |
| Decode vs observed GPU | 0.047 | 1.000 | 0.088 | 1.217 | 1.417 |
| Peak host working set MiB | 4,680.672 | 2,848.418 | N/A | N/A | N/A |
| Power W, design envelope only | N/A | N/A | N/A | N/A | 109.470 |
| Area mm², proxy only | N/A | N/A | N/A | N/A | 198.782 |
| External GB/s, installed assumption | N/A | N/A | N/A | N/A | 512.000 |
| Proxy decode MB/step | N/A | N/A | 2,570.160 | 2,570.160 | N/A |
| Proxy decode FLOP/B | N/A | N/A | 3.226 | 3.226 | N/A |
| Fitted effective GB/s | N/A | N/A | 24.048 | 332.402 | N/A |
| Endpoint quality | Pair passed | Pair passed | Timing only | Timing only | Assumed |
| Decode tok/s range | 3.20 to 5.71 | 81.95 to 109.87 | 46.21% error | 17.83% error | 105.41 to 173.11 |
| End-user TTFT | N/A | N/A | N/A | N/A | N/A |
| Physical bytes/token | N/A | N/A | N/A | N/A | N/A |
| Energy/token | N/A | N/A | N/A | N/A | N/A |
| Peak device allocation | N/A | N/A | N/A | N/A | N/A |

The first two ranges span repetitions. Model errors are absolute percentages of observed median time. A1 spans the registered service perturbations.

| Stress vs observed GPU | GPU ms | A1 ms | Tensor layout ms | Double routing ms | Combined ms | Min GB/s | Min compute fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp | 119.967 | 113.211 | 114.420 | 113.269 | 229.249 | 51.389 | 0.943 |
| tg | 301.119 | 212.549 | 212.709 | 220.079 | 422.595 | 359.378 | 0.100 |

The minimum is the first modeled tie or win while changing one variable. N/A means no tie within 512 GB/s or nominal compute. The combined stress halves installed bandwidth and compute utilization, doubles routing and unpack service, uses tensor sizes and adds one assumed 80 ns wait per operation.

| Shared bandwidth scenario | SIMD pp tok/s | A1 pp tok/s | SIMD decode tok/s | A1 decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 256 GB/s | 2,983.116 | 4,492.617 | 73.106 | 75.990 |
| 512 GB/s | 2,997.018 | 4,522.530 | 110.981 | 150.554 |

## 832 prompt tokens

| Metric | CPU observed | GPU observed | CPU model | GPU model | A1 model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 56.287 | 3,103.859 | 76.699 | 5,070.658 | 4,471.370 |
| Decode tok/s | 4.443 | 75.342 | 9.188 | 127.000 | 147.861 |
| Adverse prefill tok/s | N/A | N/A | N/A | N/A | 3,130.015 |
| Adverse decode tok/s | N/A | N/A | N/A | N/A | 103.529 |
| Prefill ms | 14,781.272 | 268.053 | 10,847.669 | 164.081 | 186.073 |
| Mean decode ms/step | 225.080 | 13.273 | 108.840 | 7.874 | 6.763 |
| Sum of median phase times, ms | 21,983.823 | 692.783 | 14,330.564 | 416.050 | 402.492 |
| Decode vs observed GPU | 0.059 | 1.000 | 0.122 | 1.686 | 1.963 |
| Peak host working set MiB | 4,681.715 | 2,856.199 | N/A | N/A | N/A |
| Power W, design envelope only | N/A | N/A | N/A | N/A | 109.470 |
| Area mm², proxy only | N/A | N/A | N/A | N/A | 198.782 |
| External GB/s, installed assumption | N/A | N/A | N/A | N/A | 512.000 |
| Proxy decode MB/step | N/A | N/A | 2,617.346 | 2,617.346 | N/A |
| Proxy decode FLOP/B | N/A | N/A | 3.240 | 3.240 | N/A |
| Fitted effective GB/s | N/A | N/A | 24.048 | 332.402 | N/A |
| Endpoint quality | Pair passed | Pair passed | Timing only | Timing only | Assumed |
| Decode tok/s range | 2.74 to 7.30 | 71.20 to 78.19 | 51.64% error | 40.68% error | 103.53 to 170.02 |
| End-user TTFT | N/A | N/A | N/A | N/A | N/A |
| Physical bytes/token | N/A | N/A | N/A | N/A | N/A |
| Energy/token | N/A | N/A | N/A | N/A | N/A |
| Peak device allocation | N/A | N/A | N/A | N/A | N/A |

The first two ranges span repetitions. Model errors are absolute percentages of observed median time. A1 spans the registered service perturbations.

| Stress vs observed GPU | GPU ms | A1 ms | Tensor layout ms | Double routing ms | Combined ms | Min GB/s | Min compute fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp | 268.053 | 186.073 | 187.909 | 186.165 | 376.639 | 32.703 | 0.693 |
| tg | 424.730 | 216.419 | 216.491 | 223.444 | 430.203 | 258.480 | 0.072 |

The minimum is the first modeled tie or win while changing one variable. N/A means no tie within 512 GB/s or nominal compute. The combined stress halves installed bandwidth and compute utilization, doubles routing and unpack service, uses tensor sizes and adds one assumed 80 ns wait per operation.

| Shared bandwidth scenario | SIMD pp tok/s | A1 pp tok/s | SIMD decode tok/s | A1 decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 256 GB/s | 2,948.213 | 4,449.936 | 71.799 | 74.626 |
| 512 GB/s | 2,960.525 | 4,471.370 | 109.242 | 147.861 |

## Interpretation

A. The bandwidth cap is a service throttle on two virtual machines. No bandwidth-matched physical CPU or GPU experiment was performed. The SIMD anchor is not the measured CPU.

B. Power parity is unavailable. The 250 W filter concerns design assumptions. Workstation samples cannot isolate CPU package, GPU board, background activity and memory on equivalent boundaries.

C. Physical runs share IDs and passed endpoint checks. A1 has a timing model only. Quality parity is unresolved. The model omits host orchestration and explicit per-step logit copies to the host. A1 and the physical references therefore do not yet support an end-to-end equivalence claim.

Physical traffic needs counters. Model traffic is a proxy. TTFT requires sampling and request instrumentation. Host working set is process-wide. Device telemetry samples include the desktop and cannot establish allocation peaks.
