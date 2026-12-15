# Q-0020 matched-process follow-up

Use the exact Q-0015 executable and its frozen input, device and launch sizes. A separate single-pair trace is not a trace of a warmed process block. Q-0015 observed a slow common-event block at order 1 and faster blocks at orders 0, 2 and 3. This follow-up tests repeatability, not the cause of the slow block.

## Predictions and controls

1. Matched profiling of the full workflow will detect positive kernel interval intersection in at least one eligible measured common-event pair in both submission orders for each block-order setting across its two full captures. Every eligible measured serial and dependency-separated pair will have zero intersection.
2. The exploratory order-1 observation motivates a registered directional test. Both new unprofiled processes with schedule 1 will show common/serial median device ratios above 1.05 in both submission orders, while both new unprofiled processes at each other schedule will stay below 0.95 in both orders. A contrary eligible block rejects that joint prediction. A contrary block does not identify a causal order effect.
3. For each of the four block orders, show profiled and unprofiled ordinal-sample summaries separately. Do not mix the event times across conditions or use positive overlap in a profiled process to label an individual unprofiled trial. Trace intersection alone neither measures active hardware fraction nor shows simultaneous issue.

## Frozen collection

Collect sixteen fresh processes. First use block orders 0, 1, 2, 3, then use 3, 2, 1, 0. At each order collect one unprofiled full run and one Nsight Systems full run, without using --trace-only. On the first pass, even orders start unprofiled and odd orders start profiled. Reverse this treatment order on the second pass. Keep the two warmups and five measured rounds per process unchanged. Use the same Nsight flags and tool as Q-0015. Save return status, raw output, before/after GPU observations, trace export hashes and exact launch-to-kernel associations.

The same 60 s unprofiled and 90 s profiled caps apply. On a nontransient capture failure retain the failed attempt and continue independent unprofiled measurements. Repeat only transient acquisition failures, once per cell, with unchanged options. Missing or unmatched trials remain missing. Report actual order and outcome per process, not a pooled inference over repeated trials.
