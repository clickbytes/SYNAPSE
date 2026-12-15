# Q-0008 preregistration

Give each resource unit capacity for the common model boundary. Prefill has positive normalized compute work p_c and memory service work p_m. Decode has positive d_c and d_m. The work of one phase is independent of sizing and of other requests. Each phase can use both resources concurrently at its allocated rates, so phase duration is the maximum of its resource service times. Shared serial executes one phase at a time at full capacities. Static split reserves a fraction x of compute and a fraction y of memory bandwidth to prefill and gives the complements to decode. A homogeneous sequence flows through these two FIFO stages. Timing assumes independent fraction controls, no external traffic, no change to work, zero handoff and scheduling overhead, unbounded queues, and saturated demand when judging the steady-state interval.

## Frozen grid

Use the full product p_c, p_m, d_c, d_m in {1, 2, 4}. Evaluate x and y independently in {1/4, 1/2, 3/4} and the proportional pair (p_c/(p_c+d_c), p_m/(p_m+d_m)). Keep the proportional pair labeled separately even when it duplicates a fixed allocation. Record the stage durations, both serial and split steady-state completion intervals, and makespan for simultaneous bursts of sizes 1, 2 and 8. Use exact arithmetic and retain all cases.

## Predictions

1. The split's steady completion interval is at least max(p_c+d_c, p_m+d_m). The proportional allocation attains equality. Any eligible smaller interval or a failed proportional construction refutes the respective prediction.
2. The proportional split strictly improves steady completion interval over full-resource serial phases exactly when the two phases have strictly opposite resource bottlenecks. A tie in one phase does not qualify.
3. For P=(4,1) and D=(1,4) under proportional allocation, the first completion is later than serial, but the two-request burst finishes earlier. For P=(4,1) and D=(4,2) the proportional split has the same steady interval as serial and later burst makespan. Verified disagreement contradicts the corresponding prediction.
4. Check the entire grid using an independent event schedule and resource-allocation constraints. Classify failures in the analytical model separately from mismatched implementations.

These comparisons are assumptions and arithmetic in normalized units. A device may lack independent memory-bandwidth allocation or have overlapping, nonlinear and shared costs. The serial baseline has no optimized shared batching or multiplexing. No measured hardware rate is substituted for a model term.
