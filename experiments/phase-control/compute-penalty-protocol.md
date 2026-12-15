# Q-0030 adverse envelope with a role-specific penalty

Q-0028 rejects a pooled scaled sum for most adverse held-out shapes. In a separate exploratory reading of that completed experiment, excess common-event time changes mainly with solo compute duration. This follow-up compares equally parameterized models suited to that pattern. Compute role does not mean measured compute-resource use.

## Frozen comparison

Let C and M be the measured compute and memory solo device envelopes in a matched process/round; T is its observed common-event envelope. Compare M+a*C (compute-specific), C+a*M (memory-specific) and a*(C+M) (pooled). Each has exactly one positive coefficient per submission order. Fit each using only the 27 completed Q-0028 adverse processes, by the median across process medians of the five per-round implied coefficients. Source data are fixed at commit beb1e60. Store exact fitted coefficients before launching new trials. Do not select orders, rescale or fit with holdout data.

Prediction: the compute-specific model passes the 10% median absolute relative error threshold in both orders on at least five of the six new shapes and has a strictly lower overall median held-out process/order error than each alternative. For the per-shape gate, take the median across four independent process medians and require both orders. Treat incomplete cells as unresolved. Report actual error, including failures, for all models. Success supports a conditional prediction, not a cause, a roofline for another operator, or a scheduler setting for a model.

## Frozen collection

Reuse the corrected Q-0028 collector with only additional accepted shape values. Repeats, work/identity proof, output checks, pinned EAGER and queue request 8, swapped compute primer relative to scored role, block order 3 and event boundaries remain the same. No profiler in this grid. Use the held-out Cartesian grid of recurrence rounds (75000,125000,300000) and payload MiB (24,48), all distinct from original grid values. Run four fresh-process sweeps. Starting with ascending lexical shape order, use forward, reverse, half rotation and reverse of half rotation. Record pre/post board observations, exact binary identity, process commands, exit status and all outcomes with a 60-second cap. Launch child processes without a visible console in the existing session directory.
