# Q-0019 preregistration

Retain an exact base phase time t=max(c,m), target slowdown r=4, and fixed work in the continuous real domain [1,4] per resource. In a compute probe, observed time is U=max(r*c,b*m). In a memory probe, V=max(a*c,r*m). Non-target multipliers a,b vary independently for each phase and probe within [1,k]. This represents one-sided rate degradation with an exact target effect, no timing noise and no changes to work. Use C-0017 with h=2 and delta=2/5 to compare strict throughput gain against unchanged full-rate serial service.

## Frozen grid and predictions

Use the 81 source work pairs with each coordinate in {1,2,4}. Cross k in {1,3/2,2,4,5} and the five labeled realizations of multiplier pairs (b,a) for prefill and decode:

1. clean: (1,1) and (1,1)
2. prefill-memory-probe: (1,k) and (1,1)
3. decode-compute-probe: (1,1) and (k,1)
4. both-subdominant-probes: (1,k) and (k,1)
5. all-probes: (k,k) and (k,k)

Retain all 2025 cases with the true classification, the classification under the assumed orthogonal model (k=1) and the classification under bounded cross-effects (actual k). A model outcome is guaranteed gain, guaranteed no gain, unresolved or inconsistent. Check exact composition using a separate inverse verifier.

- If k<r then sign(U-V) equals sign(c-m). At k=r ties may hide a strict bottleneck. If a probe exceeds r*t, exact orthogonal inverse is inconsistent.
- For P=(4,1), D=(1,4), k=2, with only the prefill memory probe contaminated, assuming orthogonality yields a consistent no-gain outcome even though actual work strictly wins. The bounded inverse reports unresolved.
- With the declared one-sided cross-effects and exact target rates, the orthogonal inverse cannot certify a nonexistent gain if it is consistent. It can certify a nonexistent non-gain. On the full grid the bounded inverse never gives a wrong decisive answer.

An eligible work point contradicting a certificate, or an observation with k<r reversing the bottleneck order under the stated assumptions, falsifies the corresponding prediction. Physical probes would still need independently justified bounds, rate checks and exact-work controls.
