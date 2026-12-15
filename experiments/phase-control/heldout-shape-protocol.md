# Q-0028 held-out shape prediction from measured solo envelopes

Use the local RTX 3070 Ti and corrected Q-0026 collector. Vary only the synthetic payload and recurrence work within each scored configuration. Fixed grid, exact word and recurrence oracles, explicit upload completion, separate host/device timing, same two warmup and five scored rounds. Select block order 3 and compute-only primer. Set effective module policy to EAGER and verify it. Use these three children:
- matched-8: requested connections 8 and the primer uses the later compute stream.
- other-8: requested connections 8 and the primer uses the other worker.
- matched-1: requested connections 1 and the primer uses the later compute stream.

Keep the per-child copy-connection override unset. These labels denote configuration. The experiment does not observe physical queue mapping or overlap for the changed shapes.

## Frozen model and validation

Trial predictors consume measured solo device envelopes from the same scored round. At each order and process, compute the median of the five ratios observed common-event envelope divided by the simple bound. Use max(compute, memory) for matched-8 and sum(compute, memory) for matched-1 and other-8. Average no timings across different orders. Fit exactly one positive scale multiplier per configuration and order by taking the median of its three calibration process medians. The sole calibration shape is 200000 rounds and 64 MiB. All other shapes are held out from fitting.

For each held-out process and order calculate median absolute relative error over its five measured rounds, using observed common-event time in the denominator. The shape score is the median across the three fresh processes. A configuration passes if at least seven of its eight held-out shapes achieve at most 10% error for both orders. Register the prediction that matched-8 and matched-1 pass. Report the other-8 model outcome under the same criterion as an explicit extrapolation test. Also report the unscaled predictions as a baseline without selecting a different model after seeing results. Missing process cells are unresolved, not discarded. This is generalization conditional on measured solo times of each held-out shape.

## Frozen collection

Full grid rounds (50000, 200000, 400000) by payload (16, 32, 64) MiB, three fresh processes per shape/configuration. Three deterministic sweeps; generate the three 27-cell orders with Python random.Random seeds 280, 281 and 282 using initial ordering (rounds ascending, payload ascending, matched-8, other-8, matched-1), and shuffle once for each sweep. Save exact order before launch. Set a 60-second cap per process. No profiler in this grid. Observe the GPU before and after each sweep and record all failures. Use one background session directory. The binary and execution hashes will be frozen before scored work.
