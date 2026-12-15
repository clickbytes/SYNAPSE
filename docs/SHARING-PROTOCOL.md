# Sharing weight service across private contexts

I-0007 • Q-0045 • frozen before running. The owner delegated coordinated research, verification and PR publication. CPU only under T-0008. The lead owns integration, functional replay and interpretation. Independent reviewers check implementation and totals from the archived stream.

## Functional boundary

Keep P1 unchanged. On the pinned Qwen3-4B model, run four independent streams of three decode positions. Start at IDs 147, 6543, 104 and 31. Subsequent inputs are private greedy outputs. Run each alone and then all four in position-major order with four contexts. Compare FP32 words at eight first-layer probes and every output logit, route indices, feedback IDs, KV bytes and instruction streams. Only the first lane may fetch the packed matrix payload. Require exact agreement for every private word and at least 70% fewer model bytes for the grouped stream. Report nonfinite values, missing words, payload discrepancies and differences. Do not equate this with a new numerical comparison to FP64.

## Architectural intervention

Study one interactive request I and three background requests B,C,D. All require a one-token prefill and two greedy feedback steps. Use the same packed instruction receipts, tensor geometry and private KV counts in every comparison. The scheduling unit is one complete pass through 36 layers plus head. KV never moves between requests. A batch may include different absolute positions in the service model. Functional validation of the grouped path covers aligned positions. Verify mixed-position equivalence separately or label it assumed. One finite queue, at most four resident requests, no future information in policies.

Match scalar execution, local capacity (4 MiB), maximum tile size (16 output rows), two packed slots, 128 MAC and 128 decode elements per cycle, local transfer width 128 bytes and external latency 12 cycles. External widths 8, 16, 32, 64 bytes per cycle are service conditions. Use P1 scalar and vector instruction costs including private norm loads. Reserve private vector slots, activation buffers and KV staging. Include instruction and scheduler state. Charge control before every pass. Every operation must consume positive service. Reserve per-context registers by maximum width per slot across the stream. Count all four final vectors, the maximum staging area for one active KV operation and attention scores, maximum gain vector and three packed tile buffers (two DMA slots plus one compute latch). Retain KV in backing memory. Trace collection is instrumentation. Do not claim physical cost parity beyond named resource counts.

Compare three organizations with a common service interface.

- Isolated. Serve one request per pass.
- Packed sharing. One read from backing memory per matrix tile per group. Re-read packed scratchpad and decode separately for each active context. No free decoded reuse.
- Decoded sharing. One backing read and one local packed read and decode per tile. Retain the decoded values across active contexts and charge their store and per-context reads. Use the same staging capacity, decode width and bandwidth as packed sharing. Record storage overhead. No bypass for a singleton unless the baseline can also use it.

For all three, reserve a separate FP32 decoded tile sufficient for the largest shape and private input-vector latches. Packed and isolated paths can use the same direct decoder-to-MAC path for one consumer. A multi-lane packed pass repeats direct decoding for each lane. The decoded organization bypasses the staging interface only on a singleton. Charge one cycle plus a full vector read for each participating lane on a matrix, and round each lane's tile write separately. For shared decoded tiles of size N coefficients write 4N bytes then read 4N per active request on a dedicated store interface of 128, 512 or 2048 bytes/cycle. Record bandwidth sensitivity separately. Assume dedicated latch access to operands and partial sums. Count 4 bytes per MAC per input and total contributions separately. Do not assume a single uncharged multiport SRAM. Independent packed DMA may overlap compute in the other slot only. Read, decode, staging and arithmetic stages serialize for each tile. A slot frees at completion. If the provisioning exceeds 4 MiB, preserve the rejected capacity and compare all organizations with eight rows instead. If both widths exceed capacity, stop the timing comparison. Cross-check uniform-tile service against explicit events and reject capacity excess before timing.

## Admission

Interactive priority at token boundaries, FIFO ties for background by time of readiness then lane ID. A request can enter a pass once. On completion a nonfinal request becomes ready immediately. No future arrival prediction. Charge 64 cycles per decision plus 16 per admitted request for all policies. Compare the following.

1. Serial priority with one pass per token.
2. Greedy up to four ready requests.
3. Guarded sharing. If I is ready, choose the largest ready prefix up to four whose current pass duration is at most 105% of solo service for I. Otherwise admit up to four. Charge each candidate assessment 32 additional cycles to the guarded policy, including assessments rejected. Check decision bounds including this cost. If none fit, admit only I and record the exception.

Guarded lookup uses a provisioned pass-duration table indexed by context ages on the current fixed hardware. Reserve at most 121 entries of eight bytes and a 64-byte descriptor per context alongside the program. Inspect all ready prefix lengths when I is ready. A single assessment of the whole ready set suffices when it is absent. Account for each selected controller operation in the decision allowance. Coefficients are hypothetical. Repeat with all control costs multiplied by 0.5 and 4. Use nominal costs for the gate.

A decision uses readiness at its start and cannot interrupt a running pass. Test simultaneous arrivals and staggered B,C,D arrivals at 0, 1/2, 3/2 of one isolated first-pass duration with I at zero. Separately test a late I arriving at 1/4 or 5/4 with background ready at zero. Floor fractional cycles. Time origin is zero. Keep the four patterns and widths separate. No fitting.

## Decision rule

Predict that on at least one simultaneous scenario a shared organization and the guarded policy strictly reduce makespan while keeping I time to first token and both inter-token intervals within 105% of isolated priority. Reject if none. Report the stricter zero-slowdown gate and all late-arrival failures separately. Compare against batching on the same organization and hardware. Report makespan, response distribution, bytes, occupancy and output tokens. Distinguish the role of software scheduling from storage hardware. No speed, energy or cost claim beyond the given assumptions. A switch between winners as dedicated-store bandwidth changes is evidence of sensitivity, not a basis for choosing A2.

## Oracle control

For simultaneous arrivals only, also compute the minimum makespan over all ordered subsets of active requests respecting the priority rule (always include I while pending), with no idle time. Enumerate all permitted groupings independent of FIFO among the three background lanes. Collapse equivalent permutations of the selected lanes. Apply the same 105% first-token and interval limits. The I requirement makes each relevant delay equal to that pass itself. Include base dispatch cost, omit the extra online assessment cost. At nominal control cost, solve by dynamic programming over four private positions in 0 through 3. Report the witness, cross-check a small independent brute-force instance and verify the lower bound against all feasible policies under those restrictions. The bound assumes offline choice. Never label it an implementable policy.
