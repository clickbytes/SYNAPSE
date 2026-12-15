#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../benchmarks/memory_reference_kernels.h"

extern "C" std::uint64_t synapse_memory_chase_once(const std::uint64_t*, std::size_t,
                                                   std::uint64_t, std::uint64_t);

static std::uint64_t checked_chase(const std::vector<std::uint64_t>& next, std::uint64_t start,
                                   std::uint64_t hops) {
    if (next.empty() || start >= next.size()) throw std::invalid_argument("invalid start or empty cycle");
    std::vector<bool> visited(next.size(), false);
    auto node = start;
    for (std::size_t i = 0; i < next.size(); ++i) {
        if (node >= next.size() || visited[node]) throw std::invalid_argument("invalid cycle");
        visited[node] = true;
        node = next[node];
    }
    if (node != start) throw std::invalid_argument("cycle does not return to start");
    return synapse_memory_chase_once(next.data(), next.size(), start, hops);
}

int main() {
    // 0 -> 2 -> 3 -> 1 -> 0; expected positions are independent of the kernel.
    const std::vector<std::uint64_t> manual = {2, 0, 3, 1};
    const std::uint64_t order[] = {0, 2, 3, 1};
    for (std::size_t start = 0; start < 4; ++start) {
        for (std::uint64_t hops = 0; hops < 13; ++hops) {
            if (checked_chase(manual, order[start], hops) != order[(start + hops) % 4]) return 1;
        }
    }
    // Shared vector for the offline shuffle oracle (seed 42, four nodes).
    if (synapse_memory::make_cycle(4, 42) != std::vector<std::uint64_t>{3, 2, 0, 1}) return 1;
    // Reconstruct the generated cycle once; predict any hop by indexing its order.
    const auto generated = synapse_memory::make_cycle(9, 42);
    std::vector<std::uint64_t> cycle_order;
    std::uint64_t node = 0;
    for (std::size_t i = 0; i < generated.size(); ++i) {
        if (node >= generated.size()) return 1;
        cycle_order.push_back(node);
        node = generated[node];
    }
    if (node != 0) return 1;
    for (std::size_t i = 0; i < cycle_order.size(); ++i) {
        for (std::uint64_t hops : {UINT64_C(0), UINT64_C(1), UINT64_C(9), UINT64_C(23)}) {
            if (checked_chase(generated, cycle_order[i], hops) != cycle_order[(i + hops) % cycle_order.size()]) return 1;
        }
    }
    for (const auto& invalid : std::vector<std::vector<std::uint64_t>>{{}, {1}, {0, 1}, {1, 1}}) {
        try { (void)checked_chase(invalid, 0, 1); return 1; }
        catch (const std::invalid_argument&) {}
    }
    try { (void)checked_chase(manual, 4, 0); return 1; }
    catch (const std::invalid_argument&) {}
    std::cout << "synthetic dependent-chain correctness: pass\n";
    return 0;
}
