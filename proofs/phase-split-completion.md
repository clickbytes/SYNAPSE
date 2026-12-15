# Completion under a conserved FIFO service budget

Index requests in their common FIFO order. Let a_i be arrival, P_i and D_i positive prefill and decode work. Let W_i = P_i + D_i. The shared policy's completion S_i obeys S_1 = a_1 + W_1 and S_i = max(a_i, S_(i-1)) + W_i thereafter. By substitution,

    S_i = max_{1 <= k <= i} (a_k + sum_{j=k}^i W_j).

Let T_i be completion under the static split. FIFO at both stages and positive stage durations imply that every request through i is complete by T_i, including the requests k through i for any k <= i. Since arrivals are nondecreasing, none of their work can be done before a_k. Their required work in [a_k, T_i] is at least sum_{j=k}^i W_j, since handoff is additional and nonnegative. Combined processing capacity is at most x + (1-x) = 1. Thus T_i is at least a_k + sum_{j=k}^i W_j for every k. Taking the maximum gives T_i >= S_i.

The bound uses ordered completion, a single conserved linear capacity and the same required phase work. A policy that changes completion order or changes work by batching is outside the proof. A first token requires only completed prefill, so this argument does not order first-token times.
