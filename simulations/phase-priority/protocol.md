# Q-0006 preregistration

Use the identical frozen arrival and work families from Q-0005, at H = 0 for the split. Compare all three allocations x with shared unit-capacity scheduling. The shared policy gives eligible prefills strict priority at operation boundaries, FIFO among prefills, and FIFO among decode jobs. Prefill for a request runs as one uninterrupted operation. Decode runs up to q units of work per operation and may resume later. New arrivals are admitted before same-time dispatch. Operations run at unit rate with zero switching overhead. First-token time is prefill completion, and completion follows all decode work. No drops and no external work.

## Frozen grid and predictions

Use all four Q-0005 workloads and all four spacings, x in {1/4, 1/2, 3/4} and q in {1/4, 1/2, 1, 2, 4}. Use exact rational times. Record request-level events for every arm.

1. With zero switch cost, shared prefill completion is at most q time units later than FIFO full-capacity prefill with immediately interruptible decode. Derive why a prefill busy interval contains at most one residual decode operation. Consequently a static split cannot deliver earlier for any request i for which q <= P_i(1/x-1). A counterexample in the allowed model refutes the corresponding bound.
2. With zero arrival spacing, none of the split arms delivers any first token strictly earlier than the shared phase-aware policy, for any q in the grid. A single verified earlier first token in those cases refutes the prediction.
3. For the prefill-heavy burst at x = 1/2, the first request can still complete later under shared phase priority than under static split. A tie or earlier shared first completion refutes this specific prediction. Retain all completions even when they disagree with first-token ordering.
4. For decode-heavy requests at spacing 3, x = 1/2 and q = 4, at least one request has an earlier first token under the split. No such request refutes the predicted outside-bound example.

Independently verify schedules by explicitly tracking queued work. Scope limits include zero overhead, continuous time, fixed phase work and no batching. The model measures neither customer-visible token gaps nor GPU rates. A sufficient bound does not establish a necessary chunk size.
