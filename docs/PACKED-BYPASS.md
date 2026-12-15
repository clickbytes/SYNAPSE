# Packed projection bypass: preliminary functional receipt

2026-12-15. [Protocol](PACKED-BYPASS-PROTOCOL.md), [frozen source](https://github.com/clickbytes/SYNAPSE/commit/37452629c9a41002df83ce08c8e56c14a4eba57e), [native receipt](../experiments/cost/bypass-native.json). A bounded synthetic prerequisite for Q-0049; not physical timing or a new iteration.

An independent scalar coefficient producer directly extracts each Q4_K or Q6_K element, then consumes it into the original ordered double sum without writing an expanded row. Existing blocks.hpp decoder plus materialized ordered dot is the control. FP32 coefficient arithmetic and FP64 summation order unchanged; no fast-math, tree reduction or numerical equivalence to a parallel circuit assumed.

| Scope | Result |
|---|---:|
| Synthetic cases | 96 |
| Decoded coefficients checked bitwise | 1,118,208 |
| FP64 sums and FP32 outputs checked bitwise | 672 each |
| Coefficient / sum / output mismatches | 0 / 0 / 0 |
| Nonfinite values | 0 |
| Logical reference expanded row writes+reads | 8,945,664 B |
| Largest reference expanded row | 17,408 B |

GCC 14.2.0, C++20, -O2 and diagnostic -O0 both with -ffp-contract=off, exact same result on repeat. FNV-1a64 over little-endian output bytes = 6482f5eeff7764fb. Source SHA256 ca5cdd3dd5e4bca881cb88ce486fb067ce0b80e539b825e59531d66404225e6a, reference blocks.hpp 87484f61880102e2f6ee3f8984dcc25a9f23f5d8731daed1a709bbd6433d0b1e, receipt 2d9ae2f5b3daa97b4b6e923da8df18fc25de7c9a8cb0a51f6db8f72bc898db01.

```sh
g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror simulations/packed_bypass_probe.cpp -o dist/packed-bypass
./dist/packed-bypass
```

This shows the coefficient decoding and reference ordered dot do not logically require materializing an entire decoded row. Each coefficient still traverses an operand path; this test does not measure compiled register spills, transport bytes, arithmetic throughput or local SRAM activity. The audit separately reads its reference array, so it is not a memory benchmark. A producer/consumer pipeline must pay bounded FIFO/register, decode-to-MAC routing, parallel reduction dependencies and actual service; full-model numerics remain untested. No claim that 32.178 GB/token of physical activity is eliminated. Next: Q-0049 paid bank/FIFO dataflow with exact operation coverage and selected mapped cost, then Q-0050 physical comparison when authorized.
