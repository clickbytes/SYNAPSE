# Q-0031 cuBLAS transfer prediction

Freeze on 2026-12-15 before the first executable run.

Test whether the match between primer worker and later compute worker transfers from the integer recurrence to square column-major FP32 SGEMM using CUBLAS_DEFAULT_MATH. The companion kernel streams the same fixed-size 64 MiB input. The first submitted SGEMM uses either the later GEMM worker or the later streaming worker. Uploads complete before the primer. Context and cuBLAS setup precede it.

Cross n in {512, 1024}, requested CUDA_DEVICE_MAX_CONNECTIONS in {1, 8}, and primer route in {own, other}. Run four fresh processes per cell with block offsets 0 through 3. Traverse the eight cells in lexical factor order, then reverse, then rotate the first four to the end, then reverse the rotated order. Each process emits a checked primer and seven blocks of six modes, two warmup and five scored. Set CUDA_MODULE_LOADING=EAGER, clear CUDA_DEVICE_MAX_COPY_CONNECTIONS, CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION and CUBLAS_WORKSPACE_CONFIG, retain launch receipts and keep CPU and CUDA event times separate.

For each process and order, take the median across the five paired round values of common CUDA envelope divided by same-order serial CUDA envelope. Faster requires both medians below 0.95. Slower requires both above 1.05. At requested 8, predict faster in at least three of four own processes and slower in at least three of four other processes at each n. At requested 1, predict no faster process in any cell. Report each cell and the signed route contrast even when these thresholds fail. Retain all rows and exact correctness checks, including any failure. A failed process makes its cell incomplete and suspends the run for investigation.

This tests a transfer across operator families on one local GPU. Launch history, runtime implementation and physical resource utilization remain unresolved. No profile is collected. Do not equate any requested environment value with a measured queue count.

Executable SHA-256: bfabc9c8f250d466bec735778d42b441df4d69bbdf411c0739c5bb562572f777

Local compiler-input SHA-256: b7eed6c07f96856b39fdf527b1310d1d4a2b08c9854f29f87f7405115e95e82

Build command: `nvcc -std=c++17 -arch=sm_86 -Xcompiler=/W4 benchmarks/phase_gemm_probe.cu -lcuda -lcublas -o phase_gemm_probe.exe`. Compiler toolchain is recorded in Q-0030's run manifest. Collect the effective cuBLAS, CUDA runtime and driver API versions from every row.

[cuBLAS API guide](https://docs.nvidia.com/cuda/cublas/index.html)
