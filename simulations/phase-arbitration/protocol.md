# Q-0014 preregistration

Retain the two-request witness and chosen proportional static policy from Q-0013. Add a shared arbitration mode. Each resource has one exclusive phase owner, initially prefill. The owner determines whether prefill or decode work can progress at unit rate on that resource. Ownership can change independently per resource and each change occupies that resource alone for s nonnegative time units. Changes may overlap activity on the other resource. The scheduler may switch in advance of the next resource need. It may also preempt and interleave work under the eligibility rule, but cannot eliminate any request's work and must keep the original FIFO phase dependencies. There is no capacity loss from having two admitted heads when using this exclusive-owner mode.

The shared comparator may select either this mode for the entire burst or the Q-0013 optimized contention-and-admission mode, which includes no-extra-cost ordinary serial execution. Switching between modes within a burst is outside the experiment. Keep h as the split-only additional decode memory work.

## Frozen grid and predictions

Cross the eight loss and six handoff values in Q-0013 with ownership switch costs s in {0, 1, 2, 17/8, 9/4, 5/2, 4}. Retain all 336 exact cases, including the arbitration time, chosen minimum shared time, isolated time and ordering. An independent schedule replay should verify the arbitration witness and compare all nonpreemptive per-resource middle-job orders, permitting ownership changes in advance.

1. The minimum exclusive arbitration makespan is `13+s`, attained by processing the middle prefill work before the middle decode work on each resource. This matches the zero-overhead shared witness at s=0.
2. The static candidate strictly wins against both shared modes exactly when `g>2/3+h` and `s>2+3*h`.
3. At `g=3/4`, `h=1/24`, the static candidate wins the prior comparison without arbitration. It loses at s=2, ties at s=17/8, and wins at s=9/4 when both shared modes are available.

A faster admissible arbitration schedule or an independent check disagreeing with a registered witness refutes the corresponding claim. This explores an alternate controllability model. It does not assert that a real GPU supports exclusive per-resource ownership, unit-rate arbitration or a measured switch cost.
