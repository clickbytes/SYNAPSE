# Q-0024 host stop-event policy and copy envelopes

Use the Q-0023 checked upload boundary and its copy/empty work unchanged. Change only the stop-event creation flag, cudaEventDefault or cudaEventBlockingSync. Under the CUDA specification the latter waits with host blocking synchronization. The GPU elapsed interval stays from the same start event to the stop event record. [CUDA Event API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

Source SHA-256 59cf46acc2f54caf4812739f389949056e5c939f0d420b1e79334428bc430003. Executable SHA-256 d78db01745756204e7e4af552b7ba91e0e6966fcbe50188d340369acd399a568. Build nvcc -std=c++17 -arch=sm_86 -Xcompiler=/W4 benchmarks/phase_copy_control.cu -o dist/synapse/phase_copy_wait.exe with the Q-0015 compiler configuration. The executable reports wait mode in each record. Do not change process affinity, system scheduling or device flags.

## Prediction and threshold

At each size, ratio of the two device-policy cohort medians should be within [0.9,1.1] and both should retain positive device copy-minus-empty increments in every valid block. At least one wait mode is predicted to fail host-proxy eligibility at one size. Host-proxy eligibility requires every host block median to be positive and the median of host/device ratios across the eight process blocks at that size to lie within [0.5,2]. Report every contrary block and median separately. A failure says the specified host envelope is an unreliable proxy under this rule, not that full-path host time is unusable as a performance metric in its original boundary.

## Frozen collection

Run two sweeps of the four existing process orders, 0 to 3 then 3 to 0. For each order collect default and blocking as fresh processes, with default first on even orders in sweep 0 and odd orders in sweep 1. Preserve exact identity, two warmup rounds, five measured rounds, correctness checks and 60 s cap. No profiler in this comparison. Record GPU observations before and after the full set. Check the same matched per-round copy-minus-empty analysis as Q-0023 and use the registered host-proxy rule without trimming tails.
