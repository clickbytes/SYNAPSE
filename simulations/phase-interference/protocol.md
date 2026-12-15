# Q-0013 preregistration

Use the Q-0012 homogeneous two-request witness P=(4,1), D=(1,4) and identical independent unit compute and memory rates across both policies. Minimize two-request makespan. An isolated phase has no contention loss. The shared policy can admit ready FIFO phase heads at chosen times, including insisting on serial service. Once admitted, a phase cannot be withdrawn. A resource with pending work from just one admitted head serves at full rate. With both admitted heads having pending work on that resource, its total rate is multiplied by `1-g`, where `0<=g<1`; this applies even if the scheduler temporarily gives one contender zero share on that resource. The shared scheduler may independently time-vary the division of delivered service on each resource. This models loss due to overlapping unfinished demand, not a measured law of GPU runtime.

The static isolated candidate keeps fixed proportional shares computed with the effective work pair P=(4,1), D=(1,4+h), where h is extra split-only decode memory work. Its rates are unaffected by shared contention. It has the same prefill-before-decode dependency and two FIFO stages. It incurs no separate link or wakeup latency. This comparison studies one static candidate against the optimal shared schedule in the stipulated two-request model.

## Frozen grid and predictions

Cross loss g in {0, 1/10, 1/4, 1/2, 2/3, 3/4, 7/8, 9/10} with extra memory work h in {0, 1/24, 1/12, 1/8, 1/4, 1/2}. Report optimal shared makespan, an attaining admission delay, the proportional isolated makespan and the serial control. Use exact arithmetic and retain all 48 outcomes. Verify the shared optimum with a separate exact implementation that checks endpoints and all feasible intersections of the resource service bounds as the start delay varies.

1. Optimal shared makespan is `13+min(g/(1-g),3*g)`. Start both middle heads at once for `g<=2/3`, or delay one by `1+3*g` for `g>2/3`, after the first prefill. Always allow the 16-unit serial control.
2. The static candidate finishes in `15+3*h` time units. It is strictly earlier than the shared optimum exactly when `g>2/3+h`.
3. At `g=3/4`, the static candidate wins for `h=0`, ties at `h=1/12`, and loses at `h=1/8`. At zero loss the shared optimum recovers the 13-unit Q-0012 witness.

A faster admissible shared trajectory, a failed attaining construction, or a contrary result for the registered grid overturns the corresponding prediction. The result is a sensitivity test on one loss law and one work pair. It does not choose a device or quantify contention on physical hardware.
