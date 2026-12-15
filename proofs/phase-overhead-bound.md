# Fixed overhead and a phase-priority server

Let arrivals, order and phase work agree with C-0001, and adopt the shared scheduling policy in C-0009. Handoff of the static split does not affect first-token observation under C-0003.

A new prefill busy period starts at the arrival a_k of its first pending request. It can wait for the remaining part of a decode fragment of total duration at most q+h. When the shared server next dispatches, it services pending prefills continuously at rate one until the busy period ends. If i is in that period and U_i is its full-rate prefill-only completion, then

    A_i <= a_k + (q+h) + sum_{j=k}^i P_j <= U_i + q+h.

The second inequality follows from the same max-suffix expression as in [C-0007](phase-priority-bound.md). Static prefill completion F_i is at least U_i + P_i(1/x-1) by the FIFO recurrence. Thus q+h <= P_i(1/x-1) implies A_i <= F_i.

For a finite simultaneous burst, all prefills are pending before the initial dispatch. They execute contiguously in input order. First-token times are cumulative P_i and are independent of h. Decode then drains without idle intervals. Each request's D_i units require exactly ceil(D_i/q) fragments, including the final one, and each fragment occupies additional h time units. Makespan measured from the common arrival is

    sum_i(P_i+D_i) + h*sum_i ceil(D_i/q).

Those burst conclusions rely on all arrivals being simultaneous and the server initially idle. For later arrivals, the boundary at which decode gives way to prefill may change when h changes.
