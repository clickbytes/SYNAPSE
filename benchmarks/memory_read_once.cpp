#include <cstddef>
#include <cstdint>

// Compile separately without LTO. Inspect optimized linked code before any use.
extern "C" std::uint64_t synapse_memory_read_once(const std::uint64_t* data, std::size_t count) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < count; ++i) sum += data[i];
    return sum;
}
