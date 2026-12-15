# All-position fidelity and bounded issue

Scope of I-0006, pinned to e8b7e6f. CPU offline under T-0008. Gold owns numerical probes. The lead owns the native pipeline, integration, gates and publication. View owns independent schedule verification. Reserve numerical and timing interpretations separately.

## Numerical experiment

Use the SHA-locked Qwen3-4B GGUF and original 2e-5 absolute plus 2e-5 relative criterion. Keep independently propagated FP32 reference, incremental FP64 row comparator, sequential FP32 reductions and adjacent balanced FP32 reductions inside and across 256-column groups of the feed-forward projections. Recompute the same final head for every position with 128-row weight tiles and separate GEMVs. No change to attention arithmetic between the two interventions.

- Regression R [1000,1001,1002,88]. Require bitwise match of all four trajectories' 36 layer output hashes and final logit hashes to 0.4. Compare the archived packed C++ trace against FP32 on all four positions separately. Report any discrepancy.
- Observed prefix O [147,6543,83,402] is a separate transfer check.
- Fresh A [104,4097,512,9012] and B [104,4097,512,777]. Check bitwise causality for the shared three-position prefix at all probes and the head. Include these three positions only once in fresh aggregate scores.
- Fresh C [31,31,31,31]. Report repeated-token behavior and include in the fresh aggregate.

Retain per-position logit error counts, maximum errors, argmax, top five, margins and hidden probe comparisons for all 36 layers. No extra sample weighting. Predict strictly fewer output misses for balanced vs sequential against FP64 across the nine distinct fresh positions. A tie rejects. Independently retain FP32, bit and ranking comparisons. Preserve all failed gates. No distribution or long-context claim.

## Pipeline experiment

Model a dot product on already decoded FP32 operands. Length 2560 or 9728, 16 independent rows of one activation per tile. Each row emits a left-first postorder stack program. Within each 256 columns and across complete blocks, either left-fold or pair adjacent siblings in levels with odd tail carry. Products and additions are separate operations. Forward multiplies in increasing column order, adopting the first element as the starting accumulator. The store consumes one completed final sum. Match each event to its exact subexpression.

Partition each tile into drained waves of 1, 2, 4, 8 or 16 row contexts. Each context gets a disjoint share of 48 or 224 total FP32 stack words. Reject insufficient capacity before timing. Use the first feasible ready instruction per context in a cyclic scan, starting after the last admitted context of the previous nonempty cycle. Scan each context at most once per cycle. Reserve the destination upon issue and permit same-cycle consumption after writeback. No other forwarding. A multiplier takes two cycles, an adder takes one or four. One of each can start per cycle. A store takes one cycle, one start per cycle. At most one instruction per context per cycle. One or two shared issue slots. One 8-byte operand pair per product from a separate operand port. Two stack reads per cycle shared by adds (two) and stores (one). A single stack write port shared in completion order. Conflicting completion slots block issue. No spills. Charge operand, stack and output bytes. No free reuse. Wave service includes final store completion. Do not equate ideal adder depth with latency.

Compare the best legal drained tile schedule at each fixed resource point for each order. Ties prefer fewer contexts. Aggregate isolated FFN dot-product cycles for 9728 gate rows, 9728 up rows and 2560 down rows per token using exact tile multiples. No overlap between tiles or projections. Predict at least one strict win for balanced across the eight capacity, adder and issue combinations. Reject if none. Report invalid designs, dependence on scheduling, stalls, storage and throughput separately from functional accuracy. Verify actual event traces independently including width tails and issue legality. Require a single-issue unit-latency sanity control of 2L slots per row with ready operands. This is a pipeline component, not a complete inference estimator.
