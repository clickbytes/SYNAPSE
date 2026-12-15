# Q-0016 preregistration

Use the Q-0013 two-request complementary witness and the two shared modes from Q-0014. Freeze shared co-residency loss at g=3/4 and local arbitration cost at s=4. Both requests are released at time zero. Measure the vector of first-request prefill completion, second-request prefill completion, and final completion. These are server-side events in this model. Use strict Pareto dominance: all three metrics at most as large and at least one strictly smaller. The static candidate retains Q-0013 proportional shares adjusted for its additional decode memory work h.

## Frozen grid and predictions

Evaluate h in {0, 1/12, 7/80, 1/11, 1/10, 1/8}. Retain the static timing vector, minimum shared makespan, and minimum attainable shared second-request prefill completion subject to makespan at most the static candidate's. Report absence if there is no eligible point. Validate the predicted deadline-constrained optimum with an independent piecewise event replay, and prove that arbitrary partial service cannot improve the recorded minimum.

1. The static candidate's vector is `(5+h, 10+2*h, 15+3*h)`. The optimal shared makespan across both modes is 61/4. The arbitration mode's makespan is at least 17 and cannot meet any of the grid's static makespan deadlines.
2. No shared point meets the makespan deadline at h=0. For the other five values the earliest second prefill under that deadline is `11-9*h`. It is attained by admitting the second prefill immediately once first prefill finishes, then delaying the first decode by `3+3*h` after that admission. Prioritize residual prefill compute while compute is contended in the middle.
3. The static point is nondominated against eligible shared schedules for h=0, 1/12 and 7/80. For h=7/80 it loses the makespan-only ranking. For h=1/11, 1/10 and 1/8 an eligible shared point dominates it, including improved first-request prefill time.

A faster admissible point refutes a claimed optimum under the frozen objective. A missing attaining schedule or disagreement on any dominance class refutes the corresponding prediction. The result addresses two deterministic requests and server-side completion rather than a tail-latency or application-level comparison.
