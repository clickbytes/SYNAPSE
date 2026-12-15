# Capped continuation protocol

I-0002 found a larger excess after prefill (C-0080). Q-0040 requires new matched captures to distinguish the causes.

## Resource qualification

The local RTX 3070 Ti reports WDDM. NVIDIA documents legacy MPS for Linux and QNX. Active-thread provisioning restricts execution resources. NVIDIA explicitly describes timeslice share as distinct from GPU utilization. NVSMI reports utilization over a sample window. A launch threshold or polling loop cannot enforce a ceiling inside a running kernel.

- [MPS supported platforms](https://docs.nvidia.com/deploy/pdf/CUDA_Multi_Process_Service_Overview.pdf#page=14)
- [MPS resource provisioning](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)
- [MPS timeslice semantics](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html)
- [NVSMI utilization](https://docs.nvidia.com/deploy/nvidia-smi/)

T-0008 remains open. Before a GPU run, identify an enforceable workload-local cap and its utilization denominator and window. Qualify it using a supported execution configuration with documented bounds. Keep the CPU process tree within six logical processors as a conservative realization of the eight-core budget at 75%. Preserve backend evidence, cap configuration and telemetry with every receipt.

## Next matched experiment

At length 1152, keep positions 0 through 996 and all continuation IDs fixed. Use three input treatments. The original periodic treatment wraps from ID 1996 back to 1000. A permuted-repeat treatment reverses those same 155 suffix IDs. A nonrepeating treatment uses unused suffix IDs while preserving the original continuation. Verify the actual submitted ID trace and freeze its hash for every treatment. The permuted control holds the suffix token multiset constant. Comparisons with the unique suffix also change token identity, so replicate with independent frozen prefixes before claiming generality.

Run independent CPU and GPU processes in three blocks, balancing first backend and rotating the treatment order. Start with chunks of 512, one sequence, six CPU threads and FP16 KV. Apply the original finite-value, RMSE, max-gap and cosine checks at both saved endpoints. Treat periodic failure and unique pass in at least two of three eligible blocks as evidence for prioritizing input sensitivity. Use a separate crossed control with chunks of 256 to investigate chunk dependence. Record realized placement, traces, receipts, failed endpoints and first available divergence probe. Allow 30 minutes per block and 256 MiB total raw data. Preserve partial observations. Commit the native prediction, exact sequences and build identity before collection.

The next-stage roadmap sets the order for repeatability, traffic attribution, held-out model validation and an A1 challenge. Reuse capped reference captures for those stages only when the denominators and workload boundaries match.
