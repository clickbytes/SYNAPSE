#include <cstdint>

// Caller validates the cycle and start. One thread follows exactly hops links.
extern "C" __global__ void synapse_cuda_chase_once(const std::uint64_t* next,
                                                   std::uint64_t start,
                                                   std::uint64_t hops,
                                                   std::uint64_t* terminal) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 ||
        threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) return;
    for (std::uint64_t i = 0; i < hops; ++i) start = next[start];
    *terminal = start;
}
