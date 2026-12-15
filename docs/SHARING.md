# Sharing model reads across four private streams | 0.6

[Offline explorer](../dashboard/processor/sharing.html) · [Q-0045](../questions/Q-0045.md) · [Registration](SHARING-PROTOCOL.md) · [Interruption control](INTERRUPT-PROTOCOL.md)

## Decision

Sharing is conditional. Guarded grouping wins 11 of 16 simultaneous comparisons within the registered 5% interactive allowance. The same guard wins none with zero allowance. It misses arrivals during a long pass. Suspending background requests can restore interactive service but can cost two extra passes over all matrices. Keep isolated priority, packed sharing and decoded sharing as controls. No A2 selection or change to the formulation.

These results apply to the pinned Qwen3-4B model, four short private streams and the stated on-chip interfaces. They give no evidence of an advantage over a GPU, a software batcher or commercial silicon. T-0008 remains binding. No GPU ran.

## Functional execution | C-0145 and C-0148

P1 executed four independent streams alone and together. Each uses one prompt ID followed by two greedy feedback IDs, with private FP32 KV state across the 36 layers. The table includes the choice after the final step.

| Request | Start | First choice | Second | Third |
|---|---:|---:|---:|---:|
| I | 147 | 530 | 198 | 32313 |
| B | 6543 | 892 | 374 | 537 |
| C | 104 | 87 | 29456 | 488 |
| D | 31 | 87 | 84 | 327 |

The aligned check compares 2,241,024 FP32 words at eight first-layer probes and every output logit. All match bitwise. Model tensor payload drops from 29,895,912,048 to 7,481,056,368 bytes (74.98%). KV reads plus writes stay at 10,616,832 bytes. Counters reflect program-level payload. Cache-line traffic, energy and physical transfers remain unmeasured.

The separate C++20 fragment interpreter executes the frozen kernels. The mixed plan at 8 B/cycle combines different token positions and consumes 12,462,135,408 model bytes. The suspension plan at 32 B/cycle stops BCD at PC 85, runs all three I steps and resumes BCD at PC 85 with its registers and KV histories intact. It consumes 14,952,674,928 model bytes. Each plan matches all 36 private tensor hashes, all choices, the exact 8,364-instruction stream and 10,616,832 KV bytes. Stream hashes use one space between decimal fields and LF after every instruction. Per-tensor hashes cover three positions in order as little-endian FP32. Numerical replay uses grouped P1 projections for the operands. Timing estimates for repeated local decode, staging and interrupts are separate from that functional replay.

## Simulated service | C-0146

The 16-row allocation needs 4,206,304 bytes, 12,000 over 4 MiB. All organizations therefore use eight rows, including isolated service. Their common 3,703,488-byte reservation covers 3,004,416 register bytes, 155,648 input bytes, 191,520 packed bytes, 311,296 decoded bytes and 40,608 bytes of other state. KV history resides in backing memory. The SRAM includes staging and scores. The budget assumes comparison, pipeline and controller logic outside these arrays.

Each of the 12 token passes before grouping issues 697 instructions including 253 matrices. Across the four requests, all cases charge 48,274,341,888 MACs including attention. Packed sharing re-reads and decodes each tile locally per lane. Decoded sharing pays for one local FP32 write and one read per lane, with a direct single-lane bypass. The 128, 512 and 2048 B/cycle store widths are separate hypothetical provisions. Wider is not free. The matrix operand counter is logical consumption, not an additional backing transfer. Counters for DMA and compute overlap and cannot be summed as elapsed time.

A token pass admits ready requests once. I takes priority. The guard checks all prefixes when I is ready. Otherwise it admits the whole ready set. It charges every assessment, including rejections. An inactive lane with future work cannot enter an ongoing pass. The first screen inherits P1's head cost with selection implicit. The second explicitly charges the scan.

### Simultaneous makespan in simulated cycles

Columns show guarded service except the isolated baseline. Each configuration here satisfies the 105% interval limit. Bold values meet both that limit and a strictly shorter makespan.

| External B/cycle | Isolated | Packed | Decoded 128 | Decoded 512 | Decoded 2048 |
|---:|---:|---:|---:|---:|---:|
| 8 | 3,765,239,184 | **1,572,809,616** | **2,892,064,377** | **1,573,028,258** | **945,748,950** |
| 16 | 1,896,081,132 | **1,219,977,927** | 2,422,937,415 | **1,291,673,415** | **842,491,798** |
| 32 | 1,036,104,180 | **1,004,064,960** | 2,207,024,448 | 1,075,760,448 | **792,944,448** |
| 64 | 993,395,376 | **992,928,450** | 2,195,887,938 | 1,064,623,938 | **781,807,938** |

For a concrete policy cost, with 8 external B/cycle and packed sharing, greedy prefix sizing under the guard takes 1,572,809,616 cycles. The offline grouping bound is 1,259,604,880. It includes base dispatch but can reorder background requests and avoids online assessment cost. At 2048 decoded B/cycle on the same external interface, the guard takes 945,748,950 versus a bound of 945,748,566. No achievable physical clock is assumed.

| Arrival case | Guard joint wins / 16 | Greedy joint wins / 16 | Guard meets interactive limit / 16 |
|---|---:|---:|---:|
| Together | 11 | 1 | 16 |
| Background stagger | 11 | 1 | 16 |
| I at 1/4 | 3 | 1 | 3 |
| I at 5/4 | 7 | 1 | 7 |

Combined guarded wins are 32 of 64 at each of half, nominal and four times control cost. The guard satisfies the interval condition alone 42 times per scale. The full archive has 432 cases including isolated and greedy controls. An independently implemented queue replay checks admission, prefix choice, controller costs and every completion. A three-lane, two-token exhaustive control checks the offline recurrence. The service table was shared by both queue implementations. Independent replay of scalar and matrix costs also matched the original P1 simulator for all three positions at all four bus widths, using eight rows. The historical 16-row comparison is a regression only, outside the four-stream capacity gate.

## Paid interruption | C-0147

Freeze the primary timing code at 1348a81 before running the transfer checks. Each token now pays 5,935 cycles for its 151,936-word logit scan. Each background poll costs 32 cycles. A switch costs 4,096 cycles per direction plus descriptor transfers at the nominal setting. A suspended group stays resident until I completes. The joint test requires strictly earlier first response than noninterruptible guarded service with makespan at most 105% of that same baseline. The separate interval test compares all three delays to isolated priority. The two tests have different denominators.

| Fixed case set | Earlier first reply | Joint wins | All intervals protected | Both tests |
|---|---:|---:|---:|---:|
| Original, 1/4 and 5/4 | 32/32 | 24/32 | 32/32 | 24/32 |
| Transfer, 5/8 and 13/8 | 31/32 | 23/32 | 30/32 | 21/32 |

Both joint counts clear the registered 16-of-32 threshold. At 13/8 with a 128 B/cycle decoded store and external width 32 or 64, two joint wins still exceed the isolated delay limit. At external width 16 with a 512 B/cycle store one late arrival misses the last poll. Polling still costs cycles.

| Poll spacing in layers | Original interval passes | Transfer interval passes |
|---|---:|---:|
| 1 | 32 | 32 |
| 4 | 32 | 30 |
| 12 | 26 | 24 |
| 36 | 12 | 11 |

All counts are out of 32 at nominal cost. Across both grids of 384 cases each, the joint win counts per spacing stay at 24 and 23 for all three switch costs. Polling at every layer cannot restore sharing lost through suspension.

**Counterexample.** With 8 external B/cycle, a 2048 B/cycle store and I at 1/4, makespan grows from 1,259,106,852 to 1,885,689,276 cycles (+49.76%). Without interruption the groups are BCD, IBCD, IBCD, I. With interruption I takes three solo passes while BCD retains three. The two extra matrix reads contribute 4,981,079,040 bytes. Execution increases by 626,573,364 cycles, polls add 864 and save plus restore add 8,196. Logit scan and dispatch totals match. This motivates [Q-0046](../questions/Q-0046.md) on recovering shared service after an interruption.

## Reproduction and limits

Use Python with NumPy and one BLAS thread. Run from the repository root. Files are under [experiments/sharing](../experiments/sharing/). The archived trace review needs no model. Re-executing the numerical controls requires the SHA-locked GGUF in dist/q.gguf, gguf Python package and g++ with C++20. Write new results to a temporary directory, compare parsed JSON, and keep the original receipts.

| Command after python -m | Evidence |
|---|---|
| simulations.sharing_replay | Check all archives, simulation and hashes |
| simulations.sharing_view --check | Offline page freshness |
| simulations.sharing_private | private.json |
| simulations.sharing_study | service.json |
| simulations.sharing_interrupt | interrupt.json |
| simulations.sharing_interrupt --transfer | transfer.json |
| simulations.sharing_fragments | fragments.json |

Run `python -m unittest simulations.test_sharing_study simulations.test_sharing_check simulations.test_sharing_interrupt`. A malformed-input test exposed Python memoization treating False like position zero. Validation now precedes the cache. The registered service archive reproduces unchanged.

The lead implemented functional orchestration, service accounting, admission, bounds and integration. View independently implemented queue replay and audited the original interruption traces. Gold separately checked resource totals and implemented the new native interpreter. The frozen P1 kernels are shared. There is no independent high-precision oracle in this experiment, no blind workload distribution and no validation of arbitrary arrival histories. No GPU or host throughput measurement enters simulated service.
