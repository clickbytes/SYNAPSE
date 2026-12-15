# All-position fidelity and stack service | 0.5

[Offline explorer](../dashboard/processor/positions.html) · [Graph question](../questions/Q-0044.md) · [Previous screen](FANOUT.md)

## Decision

Reject the joint prediction. Balanced addition wins two matched service comparisons but ties the forward order on fresh logit misses. C-0141 through C-0144 answer Q-0044 within the registered scope. Keep both orders and the original thresholds. The formulation does not change.

The three registered experiments cover different boundaries. The [first](ALL-POSITIONS-PROTOCOL.md) varies arithmetic order and resource limits. The [second](WRITEBACK-CONTROLS.md) varies write service and checks actual operands. The [third](STACK-AREA-PROTOCOL.md) maps storage logic. Only the numerical study executes the full 36 layers. No GPU ran. T-0008 remains binding.

## All positions | C-0144

Use the same 36-layer Qwen3-4B GGUF and P1 trace as 0.4. The regression prompt R reproduces all 148 hashes (36 layers and last logits, four paths). All 1,156 A/B prefix comparisons pass bitwise. R and O were already observed. The nine fresh positions count A in full, B at its changed last token only, and all four positions of repeated-token C. Each method supplies 1,367,424 fresh logits. A miss exceeds 0.00002 plus 0.00002 times the absolute reference value.

| Fresh comparison with FP64 | Last hidden misses | Logit misses | Peak absolute logit difference | Top-token changes |
|---|---:|---:|---:|---:|
| FP32 reference | 63 | 0 | 3.09920e-5 | 0 |
| Forward | 105 | 0 | 2.52091e-5 | 0 |
| Balanced | 6 | 0 | 2.43163e-5 | 0 |

The orders disagree bitwise on 1,326,662 fresh logit words. The smaller hidden error count is descriptive. Of the 105 forward misses, 88 come from C. Do not treat related positions as independent samples. Neither distributional generalization nor a quality difference follows. At R the native P1 trace passes tolerance against FP32 at all eight layer-zero probes and all four logit positions. The top IDs are 6237, 261, 88 and 11. Between 139,869 and 148,766 native words per position still differ bitwise.

A preliminary run started before the last reporting fields were added. All shared entries agree with the complete run. The [comparison receipt](../experiments/positions/repeat.json) records the omitted fields and canonical hashes. These executions use the same code path and host. They are a reproducibility check only.

## Service | C-0141 and C-0142

A cycle here belongs to a simulated stack machine. One tile computes sixteen independent rows. Each row emits L multiplies, L−1 additions and one store. With operands supplied separately, a tile reads 128L operand bytes, moves 128(2L−1) stack bytes counting both directions, and delivers 64 output bytes. The arithmetic consumes 74,711,040 products across the gate, up and down projections per layer per token. This excludes the activation, normalization, residuals, attention, weight decode, memory service outside the operand ports, address generation and control beyond the specified issue rules. No conversion to tokens per second is justified.

The table gives simulated cycles after choosing the best legal context count per length and order. F folds forward. B adds adjacent pairs. Each column pair has a different write organization. Only compare F and B at fixed resources when judging the arithmetic order.

| Words | Issue | Add cycles | Single F | Single B | Parity F | Parity B | Dual F | Dual B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 1 | 1 | 154073280 | 161873920 | 149422080 | 149422080 | 149422080 | 149422080 |
| 48 | 1 | 4 | 158721728 | 186765312 | 149422080 | 161873920 | 149422080 | 161873920 |
| 48 | 2 | 1 | 149423456 | 149428224 | 74775072 | 100720128 | 74757824 | 97894144 |
| 48 | 2 | 4 | 149402816 | 168088832 | 74809280 | 126105344 | 74757824 | 116790784 |
| 224 | 1 | 1 | 154073280 | 151756800 | 149422080 | 149422080 | 149422080 | 149422080 |
| 224 | 1 | 4 | 158721728 | 154088768 | 149422080 | 149422080 | 149422080 | 149422080 |
| 224 | 2 | 1 | 149423456 | 149423456 | 74775072 | 75491808 | 74757824 | 76347392 |
| 224 | 2 | 4 | 149402816 | 149402816 | 74809280 | 76063008 | 74757824 | 76025728 |

All three screens admit 140 of 160 tiles each. The 20 rejections per screen exhaust the assigned stack. On single write, B wins twice, F four times and two tie. Both B wins require 224 words and single issue. Changing only write service removes both wins. Both alternatives give five F wins and three ties. A dual port can legally replay the banked schedule, yet the implemented greedy scheduler takes 855,584 extra cycles on B at 224 words, two issue slots and one-cycle addition. This is a counterexample to treating greedy results as optimal schedules.

At 224 words, two issue slots and four-cycle addition, the 149,402,816 single-port cycles are close to the floor of 149,400,064 writes. Splitting the stacks across even and odd banks cuts cycles by 49.93% for F and 49.09% for B. A second general port buys less than 0.1% over parity at that point. Each parity context uses a private contiguous range within its bank. The physical low address bit selects the bank. Upstream address generation is outside the mapped block.

The real-input check uses the first 16 rows per projection of layer zero at four positions. For down, both orders take the same reference gated product. Each of the 72 traces matches its synthetic instruction hash. All 1,152 output words agree with the corresponding Python arithmetic, counting replication over three organizations. Comparing orders directly changes 168 of 192 unique words. Matching an implementation to its specification does not imply equality of the two specifications.

## Physical boundary | C-0143

| Words | Single area | Parity area | Dual area | Parity break-even clock F | B |
|---:|---:|---:|---:|---:|---:|
| 48 | 12841.150 | 12954.466 | 14992.292 | 0.5051 | 0.7569 |
| 224 | 59507.392 | 59646.776 | 72642.206 | 0.5019 | 0.5103 |

Areas are sums in the pinned typical Liberty units. The last columns divide parity cycles × parity area by single cycles × single area at issue two and add latency four. Above this fraction of the single-port clock, parity gives higher throughput per mapped stack area under the model. The six mappings pass bit counts and separate Liberty sums. The symbolic check covers one transition from arbitrary contents for four 4-bit words including collision rejection. A deliberate inversion fails. No full-size equivalence check, invalid address guarantee, placed timing, wire capacitance, power, SRAM macro, controller or full-chip area estimate follows.

## Reproduction and review

Run from the root with a single BLAS thread. Keep local model files and compiler products outside the tracked evidence. The [protocol](ALL-POSITIONS-PROTOCOL.md) identifies prompt roles. The [previous report](FANOUT.md) identifies the model trace and [library](FANOUT-LOADS.md). Check parsed JSON against [the receipts](../experiments/positions/) in a temporary directory. Reproduction can depend on compiler, BLAS and CPU rounding.

| Command | Scope |
|---|---|
| `python -m simulations.positions_replay` | Archive integrity, resource floors, synthetic arithmetic, selections, native hashes, area ratios and numerical aggregates |
| `python -m simulations.position_view --check` | Offline page freshness |
| `python -m simulations.writeback --check` | C++20 with g++, all three screens, instruction-level replay against pipeline.json and writeback.json |
| `python -m simulations.real_wave` | GGUF layer-zero controls in real.json |
| `python -m simulations.stack_area PATH_TO_LIB` | Yosys 0.71 and pinned library, area.json |
| `python -m simulations.all_positions --model dist/q.gguf --trace dist/reuse/trace.f32` | All five trajectories of prompts in numeric.json, four arithmetic methods per prompt |

The lead implemented native scheduling, bank and mapping controls and integrated the results. View implemented independent event legality checks, reviewed the real transfer and built the explorer. Gold implemented the numerical probes and reviewed native and reduced RTL controls. Audit independently recomputed the fresh counts and regression comparisons from both receipts without running the model. All share frozen input geometry. The replay recomputes summaries from receipts and does not replace execution.

## Next decision

[Q-0045](../questions/Q-0045.md) returns to competing organizations. Test whether weight sharing among independent contexts improves service without delaying an interactive request. Defer register-level optimization. Keep A1, P1, R4, R8 and earlier discovery results frozen. No A2 selection.
