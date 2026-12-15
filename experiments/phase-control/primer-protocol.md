# Q-0021 first-schedule intervention

Q-0020 replicated a slow mode when common-event work ran first in a newly created CUDA context. Does one verified primer alter the timing of subsequent common-event pairs, with the scored schedule held fixed?

## Predictions

Use fewer than 0.95 and greater than 1.05 for the common-to-serial median device ratio in both submission orders to distinguish faster and slower processes. For a registered cell, the condition must occur in at least two of its three fresh processes.

1. With no primer, later block order 1 is slower and order 3 faster.
2. A compute-only primer or a serial compute-first primer makes block order 1 faster. A common-event primer in either submission order makes block order 3 slower. These two changes test whether the original order outcome can be reversed by changing only the first separately verified kernel schedule.
3. The memory-only and compute-first dependency primers are additional controls. Their direction is exploratory. The comparison can identify which intervention is sufficient in this setup, while leaving its driver or hardware mechanism unknown.

A different control outcome challenges reproduction under the rebuilt binary. Partial reversals identify which registered prediction failed, rather than supporting the whole hypothesis.

## Frozen collection

Same hardware, input, launch sizes, timing boundaries and per-process scored rounds as Q-0015/Q-0020. Read the latter protocol for the matched trace boundary. Rebuild only for the added optional single primer. Source SHA-256 7b5794ca92244bc3a286dbb0e019fe6ec001e525efa75222595d22ebb5fab615. Executable SHA-256 f255137b2e9e40a6b1f6fc14c6791ddf220dcc5f7619d6bbac02e3e5b1ca1f90. Compile with the same nvcc and MSVC configuration to dist/synapse/phase_control_prime.exe.

For each of three sweeps run all primer levels none, compute, memory, serial_cm, dependency_cm, common_cm, common_mc. Rotate that exact list left by zero, two and four positions respectively. At each position run orders 1 and 3, reversing their order when the sum of the sweep and position indices is odd. Start a new unprofiled process for each cell. The explicit primer runs as iteration 0 and is excluded from all scored medians. Keep all subsequent warmups and five measured rounds. Record process status and environment before and after each sweep. No profile acquisition belongs to this test. Each process cap is 60 s; preserve failures, skip an infeasible cell and do not replace it with a different workload.
