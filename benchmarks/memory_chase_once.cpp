#include "memory_reference_kernels.h"

// Compile separately without LTO. Caller validates the cycle and start first.
extern "C" std::uint64_t synapse_memory_chase_once(const std::uint64_t* next, std::size_t count,
                                                   std::uint64_t start, std::uint64_t hops) {
    return synapse_memory::dependent_chain(next, count, start, hops);
}
