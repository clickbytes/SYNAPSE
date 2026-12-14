#ifndef SYNAPSE_MEMORY_REFERENCE_KERNELS_H
#define SYNAPSE_MEMORY_REFERENCE_KERNELS_H

// C++17 correctness primitives only: no timers, measurements or residency claims.
// Callers provide valid arrays and bounded sizes/passes, keep returned values
// observable, and inspect optimized code before using it as a physical kernel.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace synapse_memory {

// Unsigned addition wraps modulo 2^64. data must address count elements when
// count is nonzero and remain unchanged during all passes.
inline std::uint64_t streaming_checksum(const std::uint64_t* data, std::size_t count,
                                        std::size_t passes) {
    std::uint64_t sum = 0;
    for (std::size_t pass = 0; pass < passes; ++pass)
        for (std::size_t i = 0; i < count; ++i)
            sum += data[i];
    return sum;
}

// SplitMix64: state and every operation are uint64_t and wrap modulo 2^64.
inline std::uint64_t next_random(std::uint64_t& state) {
    std::uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

// Rejection sampling avoids modulo bias; bound must be positive.
inline std::uint64_t bounded_random(std::uint64_t& state, std::uint64_t bound) {
    if (bound == 0) throw std::invalid_argument("bound must be positive");
    const std::uint64_t threshold = (std::uint64_t(0) - bound) % bound;
    std::uint64_t value;
    do { value = next_random(state); } while (value < threshold);
    return value % bound;
}

// Shuffle [0,n) using descending Fisher-Yates and rejection sampling, then
// connect successive shuffled indices into one cycle. n must be positive and
// fit uint64_t; allocation failures propagate. Seed and algorithm are explicit.
inline std::vector<std::uint64_t> make_cycle(std::size_t n, std::uint64_t seed) {
    if (n == 0 || (sizeof(std::size_t) > sizeof(std::uint64_t) &&
                   n > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())))
        throw std::invalid_argument("cycle size must be positive and fit uint64_t");
    std::vector<std::uint64_t> order(n), next(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::uint64_t>(i);
    for (std::size_t i = n - 1; i > 0; --i) {
        const auto j = static_cast<std::size_t>(bounded_random(seed, static_cast<std::uint64_t>(i) + 1));
        const auto tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
    for (std::size_t i = 0; i < n - 1; ++i) next[order[i]] = order[i + 1];
    next[order[n - 1]] = order[0];
    return next;
}

// next must address count valid indices forming a cycle, start < count. No
// bounds checks occur in the dependent loop; validate before any timed region.
inline std::uint64_t dependent_chain(const std::uint64_t* next, std::size_t count,
                                     std::uint64_t start, std::uint64_t hops) {
    (void)count;
    for (std::uint64_t i = 0; i < hops; ++i) start = next[start];
    return start;
}

// O(n) time and O(n) temporary bytes; validates one cycle containing all nodes.
inline bool is_single_cycle(const std::vector<std::uint64_t>& next) {
    if (next.empty()) return false;
    std::vector<unsigned char> seen(next.size(), 0);
    std::uint64_t index = 0;
    for (std::size_t i = 0; i < next.size(); ++i) {
        if (index >= next.size() || seen[static_cast<std::size_t>(index)]) return false;
        seen[static_cast<std::size_t>(index)] = 1;
        index = next[static_cast<std::size_t>(index)];
    }
    return index == 0;
}

} // namespace synapse_memory
#endif
