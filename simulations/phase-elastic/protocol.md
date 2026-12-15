# Q-0012 preregistration

Retain the C-0013 zero-overhead homogeneous model, two independent unit rates, FIFO stages and one active job per phase. Each phase has compute and memory work that can proceed concurrently. The static reference reserves the Q-0008 rate fractions for each stage even when a stage has no work on one of its resources. Compare a shared policy that guarantees the same per-resource fractions when both head jobs still require that resource. If only one head job still requires it, that job receives its full rate. A new stage head starts immediately when available. Resolve simultaneous resource completions and stage transitions before assigning fresh rates. There is no cost for reassignment, context switching or handoff. No work is created or dropped.

## Frozen grid

Use the Q-0008 81 pairs of phase work and ten labeled allocations consisting of the nine fixed pairs and the proportional pair. Use bursts of 1, 2 and 8 requests released simultaneously from an empty system. Record the first-token time of the first request (the first prefill completion), the first request's final completion, and the final makespan under the elastic policy and static split. Retain the serial makespan as a separate comparator. The 2430 cases use exact rational time. Use an independent replay or schedule certificate check for each elastic case.

## Predictions

1. Elastic execution finishes each phase of each request no later than the static split at the same fractions. In particular all recorded elastic metrics are at most their static counterparts. A valid reversing trace overturns the corresponding claim.
2. With one request, elastic makespan equals the full-rate serial makespan and strictly improves the static allocation. For any burst of n requests the elastic makespan is at least n times the maximum total work on a resource. At proportional allocations the static makespan is (n+1) times that bound per request, so elastic's asymptotic completion interval attains the same bound as the best static split.
3. For P=(4,1), D=(1,4) and proportional shares, the two-request makespans are 13 elastic, 15 static and 16 serial units. For P=(4,1), D=(4,2) and proportional shares the common compute bottleneck makes elastic and serial equal for each tested burst, while static adds pipeline fill.

Q-0008 demonstrated an opportunity from overlapping complementary work relative to a serial control. This comparison tests whether the same ideal opportunity requires static isolation. A real shared runtime may incur contention and scheduling overhead, while disaggregation can improve isolation. Neither cost is modeled here, and the elastic policy does not give a maximum-throughput result for all heterogeneous workloads.
