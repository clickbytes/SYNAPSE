# Q-0007 preregistration

Extend Q-0006 with fixed h >= 0 additional time before the useful work in every nonpreemptive decode fragment, including the first fragment and the last possibly short fragment. A fragment of useful work d occupies the shared server for h+d without interruption. Only shared decode pays this cost. The split reference remains Q-0005 with H=0. Prefill has no added overhead. All other scheduling and first-token semantics follow Q-0006.

## Frozen grid

Use the four Q-0006 workloads, spacing {0, 1, 3, 7/2, 10}, quanta {1/2, 1, 2, 4}, overheads {0, 1/4, 1/2, 1}. Evaluate the sufficient condition for all three split shares from Q-0006. Retain four event timestamps per paired request, plus the total number of decode fragments per shared scenario. Use exact arithmetic. No model parameters are derived from hardware.

## Predictions

1. Shared first-token delay relative to ideal prefill-only completion is at most q+h. For each request, q+h <= P_i(1/x-1) implies shared first token is at or before split first token. A verified exception refutes the corresponding inequality.
2. With spacing zero, shared makespan equals sum(P_i+D_i) + h*sum(ceil(D_i/q)). The same burst first-token times are invariant in h. Any disagreement refutes the corresponding burst account.
3. For the two-request witness with arrivals 0 and 7/2, both requests (P,D)=(1,4) and q=2, raising h from 0 to 1 advances the second first-token time while increasing the final completion time. Either comparison failing refutes the witness.
4. Rows at h=0 and matching spacings and quanta reproduce Q-0006 event times and split reference.

Use an independent event checker for the exact grid and witness. Relative event timings in this model do not establish energy, device efficiency, or comparable overhead for any physical implementation.
