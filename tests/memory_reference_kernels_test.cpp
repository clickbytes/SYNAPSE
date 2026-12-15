#include "../benchmarks/memory_reference_kernels.h"

#include <limits>

int main() {
    using namespace synapse_memory;
    const std::uint64_t data[] = {7, 11, 13};
    if (streaming_checksum(data, 3, 2) != 62) return 1;
    const std::uint64_t wrap[] = {std::numeric_limits<std::uint64_t>::max(), 2};
    if (streaming_checksum(wrap, 2, 1) != 1) return 2;
    const std::vector<std::uint64_t> known{1, 2, 0};
    if (!is_single_cycle(known) || dependent_chain(known.data(), 3, 0, 5) != 2) return 3;
    if (is_single_cycle({0, 1}) || is_single_cycle({1, 9}) || is_single_cycle({})) return 4;
    std::uint64_t seed = 0;
    if (next_random(seed) != UINT64_C(0xe220a8397b1dcdaf)) return 5;
    const auto cycle = make_cycle(17, 7);
    if (!is_single_cycle(cycle) || cycle != make_cycle(17, 7)) return 6;
    if (dependent_chain(cycle.data(), cycle.size(), 0, 17) != 0) return 7;
    if (make_cycle(1, 7) != std::vector<std::uint64_t>{0}) return 8;
    try { make_cycle(0, 7); return 9; } catch (const std::invalid_argument&) {}
    try { bounded_random(seed, 0); return 10; } catch (const std::invalid_argument&) {}
    // For seed 3 the first value is below the rejection threshold for this bound.
    std::uint64_t stream = 3;
    const auto bound = (UINT64_C(1) << 63) + 1;
    std::uint64_t reference = stream;
    const auto threshold = (std::uint64_t(0) - bound) % bound;
    if (next_random(reference) >= threshold) return 11;
    std::uint64_t accepted;
    do { accepted = next_random(reference); } while (accepted < threshold);
    if (bounded_random(stream, bound) != accepted % bound || stream != reference) return 12;
    return 0;
}
