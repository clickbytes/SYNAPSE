# Phase II close | P1

**Freeze at `d8638ba`.** Keep R4/128 as the reference and R8/64 as the alternative. The first number counts interleaved rows and the second gives activation bytes per cycle. Keep the R8 storage and handshake variants distinct. Prioritize P2, P4 and P6. Reopen P1 microarchitecture work only if it could change the choice among processor families.

## What ran

The [P1 compiler](../simulations/packed.py) emits a binary instruction stream for a [C++ functional processor](../simulations/packed.cpp). It reads Q4_K and Q6_K weights directly from GGUF, applies RMS normalization and rotary embeddings, maintains private per-layer key/value histories, and executes causal grouped-query attention, residuals, gated feed-forward layers and the tied output projection. Execution runs on the host. A separate simulator consumes instruction and transfer records.

The [Qwen3-4B receipt](../experiments/phase2/p1/check.json) covers all 36 layers and 697 instructions per position. Prompt IDs 1000, 1001 and 1002 produced greedy feedback ID 88. The four top predictions were 6237, 261, 88 and 11. All agreed with the [NumPy full-prefix reference](../simulations/golden.py). Worst logit RMSE was below 1.82e-6. All eight first-layer probes passed absolute and relative tolerances of 2e-5. The implementations share the model and architecture assumptions.

The default projection accumulates in double precision. A separate FP32 tree passed both numerical gates. Each row rotation reproduced all 5,031,424 tree projection outputs bitwise across 1,012 projections ([C-0104](../claims/C-0104.md)). FP16 KV preserved the four top predictions but failed five of eight strict intermediate checks ([C-0093](../claims/C-0093.md)). Retain FP32 KV. Four positions cannot establish general model quality.

## What changed the comparison

- **Traffic.** Sharing weights across the three prompt positions reduced model reads from 7,473,978,012 to 2,492,898,972 bytes. The isolated feedback step still read 2,491,326,004 bytes. Probes and logits matched bitwise ([C-0085](../claims/C-0085.md)).
- **Timing.** The original four-position serial replay used 645,686,248 cycles with one packed tile buffer and 345,058,240 with two independent buffers ([C-0082](../claims/C-0082.md)). With a shared port and early release, the second slot saved zero cycles ([C-0083](../claims/C-0083.md)). The later request model below uses different service rules.
- **Control and storage.** Synthesized control experiments covered stalls, draining and ordered issue. The integrated payload test checked 64 issues per design, including five old-value collisions for R8 turnover ([C-0124](../claims/C-0124.md)). Full arithmetic remains behavioral.

The table combines [C-0128](../experiments/phase2/cone.json) and [C-0129](../experiments/phase2/ingress.json). Cycles use intermittent service, zero phase offsets and 128 B/cycle projection DMA. Areas cover the buffered mapped subset. D arrival is the structural maximum at 2 fF and 10 fF output loads.

| Variant | Request cycles | Library area units | D arrival (ps), 2 / 10 fF |
|---|---:|---:|---:|
| R4/128 | 192,394,860 | 172,869.144 | 833.53 / 833.53 |
| R8/64, eight slots, same-edge reuse | 190,738,732 | 172,967.830 | 1,069.32 / 1,069.32 |
| R8/64, eight slots, no same-edge reuse | 193,843,912 | 173,411.518 | 859.56 / 899.22 |
| R8/64, no same-edge reuse, registered input | 191,289,336 | 183,044.176 | 893.51 / 893.51 |

Same-edge reuse saves cycles but extends the maximum D path. Remapping also changes that path. Registered input recovers cycles yet reaches only 94.987% of R4 throughput per buffered area at equal clock. These tradeoffs leave the family choice open.

## Reproduce the checks

From the repository root use Python, NumPy with single-thread BLAS, gguf 0.19.0, g++ with C++20 and the SHA-checked local `dist/q.gguf`. Use a fresh receipt directory. Compare outputs with [the archive](../experiments/phase2/). The last two commands additionally require Yosys 0.71 and the pinned Nangate typical Liberty file identified in [PHASE.md](../PHASE.md). Replace `PATH_TO_LIB` with its local path.

```text
python -m simulations.packed --full --generate 1 --receipt dist/p1-close
python -m simulations.p1_timing dist/p1-close
python -m simulations.rotation
python -m simulations.cone PATH_TO_LIB
python -m simulations.ingress PATH_TO_LIB
```

Independent checks covered selected schedules, counters, state transitions and area sums. Calibration still needs held-out request traces, measured memory and compute service, and a complete implementation with setup, interconnect and clock constraints. No measured power, chip area, achievable clock or hardware speedup follows. The next comparison should ask which family still leads when all candidates face the same workloads and resource budget.
