# Bounded blocking under strict prefill priority

Let a_i be the common FIFO arrival times, and P_i > 0 the prefill work of request i. Let U_i be its prefill completion on a unit-rate FIFO server devoted to prefill. Then

    U_i = max_{k <= i} (a_k + sum_{j=k}^i P_j).

Let A_i be the shared phase-priority prefill completion. Compare the recurrence for ideal service with the shared timeline. The shared server has rate one and can devote no more than its capacity to prefill. FIFO and arrivals therefore imply A_i >= U_i.

For the other direction, consider the last prefill backlog period containing the shared processing of request i, beginning when some request k becomes pending and continuing through i. Count operations touching at a boundary as contiguous when the next prefill is already eligible at that boundary. The first request k arrives at a_k when there was no earlier pending prefill. If decode was already running, it can block k for at most q. If the server was free, it dispatches k without delay. After this initial wait the shared server runs prefills k through i continuously. Decode cannot start while any prefill is pending. Therefore

    A_i <= a_k + q + sum_{j=k}^i P_j <= U_i + q.

Let F_i be the split's prefill completion with fixed rate x < 1. Its FIFO recurrence implies F_(i-1) >= U_(i-1) and hence

    F_i >= U_i + P_i (1/x - 1).

Thus if q <= P_i (1/x - 1), then A_i <= F_i and static separation cannot emit i's first token earlier. This is a sufficient per-request condition. It allows ties. It assumes zero switching overhead and an event boundary at prefill completion. It does not order request completions.
