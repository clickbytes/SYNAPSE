# Q-0010 preregistration

Retain the C-0013 isolated phase time `t = max(c,m)`. An ideal compute probe slows the compute service rate by a known factor r while keeping memory service rate and work fixed, giving `tc = max(r*c,m)`. The ideal memory probe independently gives `tm = max(c,r*m)`. Assume exact timings, unchanged positive phase work, r greater than one, and identical observation rules for prefill and decode. The empirical validity of a rate change is outside this synthetic study.

## Frozen grid and predictions

Evaluate the 81 pairs of phase work vectors with each coordinate in {1, 2, 4}. Retain base timings, both probe timings at r=2 and r=4 for each phase, and the optimal cycle under each of three policies. These are Q-0008 with independent shares and zero handoff, Q-0009 with h=2 and delta=2/5, and the serial reference with unchanged work. For each timing signature, retain all matching workloads and test whether optimal cycle or strict gain is constant across the group. Use exact arithmetic.

1. Isolated timings alone do not identify strict gain. P=(4,1) with either D=(1,4) or D=(4,2) yields the same base pair (4,4). The former strictly wins in the independent zero-handoff model and the latter ties.
2. With both probes, the sign of tc-tm for a phase exactly matches the sign of c-m. Thus the independent zero-handoff gain classification is constant in every r=2 observation group, even where optimum cycles differ.
3. Under h=2 and delta=2/5, the r=2 signature remains insufficient. P=(4,1) and P=(4,2) with the same D=(1,4) are indistinguishable by these timings and respectively beat and tie serial.
4. Both probes at r=4 give unique signatures over this finite work domain and identify both optimal cycles. For arbitrary positive work and any fixed finite r there are still observationally indistinguishable work pairs.

Any exact counterexample to the relevant prediction overturns it. Compute signature groups in one implementation and use an independent inverse or pairwise comparison to verify them. Physical inference requires a further test that the probes change the intended rate without changing work, kernel selection or the other bottleneck.
