# Q-0015 execution manifest

Protocol commit: 545ea96. Frozen before launching the measurement collection.

- Source SHA-256: 2fca77e0ff2dd15609485cbe8d457ca96f8816a19e84d4e592bb53b28baebba6
- Executable SHA-256: 07bedefea68714f3a4ada0505270686fe2299c6c12695636d845d44b41c2f28b
- Build command: nvcc -std=c++17 -arch=sm_86 -Xcompiler=/W4 benchmarks/phase_control.cu -o dist/synapse/phase_control.exe. Use the x64 Visual Studio 2026 developer shell, nvcc 13.4.59 and MSVC 19.51.36260. The executable reports runtime and driver CUDA API versions. The build emitted C4211 in generated stubs.
- Device: ordinal 0, PCI 0000:01:00.0, RTX 3070 Ti, SM 8.6, driver 595.71.
- Work: 24 blocks × 128 threads, 200000 modulo-2^32 recurrence steps per thread with seed index+1. Streaming uses 96 blocks × 256 threads and deterministic element i*31+7 over 16777216 uint32 elements, reading 64 MiB input and writing 64 MiB output. Correctness is checked element by element after the envelope.
- Unprofiled blocks: phase_control.exe --block 0 through --block 3 in ascending order, forward, reverse, half-rotated forward and half-rotated reverse. Two warmups and five measured rounds per mode in each process.
- Identical profile work. Invoke local Nsight Systems 2026.3.2 profile --sample=none --trace=cuda,nvtx --export=sqlite --output=<fresh-prefix> on phase_control.exe --block 0 --trace-only --mode <mode>. Order: serial_cm, serial_mc, dependency_cm, dependency_mc, common_cm, common_mc. Keep profiler captures out of timing.
- Record pre/post nvidia-smi queries for identity, clocks, temperature and GPU utilization. No hardware configuration changes. Record process return status and all output. Apply the 60 s unprofiled and 90 s trace caps of the protocol.
