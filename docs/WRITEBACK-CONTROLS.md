# Writeback controls for I-0006

Follow-up to c3b5f3a. Eight matched points have two balanced wins, four losses and two ties. A single write slot imposes nearly two cycles per useful multiply. The data motivate this follow-up and do not enter its evidence as new observations.

## Interleaving and bank study

Repeat the 160 rows in docs/ALL-POSITIONS-PROTOCOL.md with each of the following write organizations. Keep the two shared reads, two input words per multiply, one output port, round robin and same-cycle readiness. Freeze words and arithmetic. Use exact bitwise outputs and independently verify every admitted wave. Recover all one-port trace hashes.

- Single global write port as in the original comparison.
- Two equal capacity banks. Assign the context by parity. Each bank can accept one write per clock. With one context it occupies at most one bank. Other contexts split their respective bank evenly. Do not silently use the second bank for an oversized stack.
- Two independent global writes, both permitted on a single bank. This is a more expensive service bound. Do not claim matched cost.

Compare best cycles per order for each of the eight resource points. Report possible order reversals and changes in optimal context count. Predict that at 224 words and issue two, banking strictly improves best FFN service vs the original for both orders at adder latency four. Reject on a tie, infeasible configuration or loss. Report the maximum tolerable clock penalty, ignoring all other cost differences. Replay exactly the test fixture from the base experiment. No physical clock or port-area claim.

## Real operands

Run the native wave engine on the first sixteen rows of each of the first layer gate, up and down projections for all four original positions. Use the FP32 normalized input and gated product shared with golden.reference. Compare both FP32 schedules against independent reduction of the identical inputs. At 224 words use sixteen contexts, two issue slots, latency two for multiplication and four for addition. Check all three organizations and instruction hash equality against synthetic inputs. Predict bitwise agreement on every word with the matching arithmetic order. A mismatch rejects numerical transfer. No inference speedup follows.

## Decision boundary

An outcome only applies to this drained row schedule. Keep the earlier timing rows, reference numerics and costs separate. If the single port hides ranking changes, investigate register placement or an alternative execution model before promoting a pipeline.
