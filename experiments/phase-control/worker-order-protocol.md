# Q-0025 first-worker assignment

Use corrected Q-0022 workload and all its output checks. Keep scored block order 3 and the sole first compute-only primer. Set CUDA_MODULE_LOADING=EAGER in the experiment child and verify the reported mode. Use the same device, clocks and driver policy. Hold creation of the control stream first. Cross three factors independently:
- c0/c1: create compute-role worker before memory-role worker or reverse using --reverse-worker-creation.
- w0/w1: submit the primer's initial common-event waits compute-role first or reverse using --reverse-primer-waits. Subsequent measured wait order is unchanged.
- own/swap: submit compute primer on compute-role worker or memory-role worker using --swap-prime-stream.

Source SHA-256 76aa716eba5dd32c566caf3707744f33f4766b26139bca9eeb6351faa96558a8. Executable SHA-256 6ae680aa004da28e2295d358fa5f696b0a3d173be123567ed998bb562807f20a. Build nvcc -std=c++17 -arch=sm_86 -Xcompiler=/W4 benchmarks/phase_control.cu -lcuda -o dist/synapse/phase_control_worker_order.exe. Baseline arguments are --block 3 --prime compute. Keep upload-completion check and independent device/host intervals.

## Competing predictions

A regime is faster when both per-process common-to-serial device median ratios are below 0.95 and slower when both exceed 1.05. Each cell requires at least three of four eligible processes agreeing. Under the logical-role hypothesis the faster regime follows the compute-role destination entirely. Under the creation-order hypothesis it follows the first-created worker. Under the first-wait hypothesis it follows the first worker on which the start wait was submitted. Use all eight cells for the signature. A model missing any decisive cell fails the full signature. Multiple failures or unresolved cells support deferring the attribution. A supported signature is an observed response to the intervention and does not identify a physical hardware queue.

Visit the eight cells in lexical c, w, route order, with own before swap. Use four unprofiled sweeps in that order, reverse, rotated left by four, and reversed rotated order. Collect one complete Nsight full profile per cell afterward in lexical order. Each profile must verify the primer's actual stream relative to the subsequent worker roles, effective loading policy, upload completion, mode sequence, traced kernel intervals and matched correctness. Do not mix profile timing with unprofiled estimates. Use the 60 s unprofiled and 90 s profile caps, record pre/post GPU state and retain failures.
