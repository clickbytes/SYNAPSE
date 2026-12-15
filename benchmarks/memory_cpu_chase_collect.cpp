// Experimental dependent-hop collector. No result certifies residency or execution provenance.
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include "memory_cpu_affinity.h"
#include "memory_reference_kernels.h"

extern "C" std::uint64_t synapse_memory_chase_once(const std::uint64_t*, std::size_t,
                                                   std::uint64_t, std::uint64_t);

static bool integer(const char* text, std::uint64_t& value) {
    if (!text || !*text) return false;
    value = 0;
    for (const char* p = text; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        unsigned digit = static_cast<unsigned>(*p - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) return false;
        value = value * 10 + digit;
    }
    return true;
}

static std::uint64_t terminal(const std::vector<std::uint64_t>& next, std::uint64_t start, std::uint64_t hops) {
    if (next.empty() || start >= next.size()) throw std::invalid_argument("invalid cycle start");
    std::uint64_t node = start;
    std::uint64_t expected = start;
    for (std::size_t i = 0; i < next.size(); ++i) {
        if (node >= next.size() || (i != 0 && node == start)) throw std::invalid_argument("invalid cycle");
        if (i == hops % next.size()) expected = node;
        node = next[static_cast<std::size_t>(node)];
    }
    if (node != start) throw std::invalid_argument("invalid cycle closure");
    return expected;
}

struct sample { double seconds; std::uint64_t terminal; };
static_assert(sizeof(sample) == 16, "sample layout must match the launch manifest budget");

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) {
        const std::vector<std::uint64_t> cycle{2, 0, 3, 1};
        bool rejected = true;
        for (const auto& invalid : std::vector<std::vector<std::uint64_t>>{{}, {1}, {0, 1}, {1, 1}}) {
            try { (void)terminal(invalid, 0, 1); rejected = false; }
            catch (const std::invalid_argument&) {}
        }
        const bool ok = rejected && terminal(cycle, 0, 5) == 2 && synapse_memory_chase_once(cycle.data(), 4, 0, 5) == 2
                        && terminal(cycle, 3, 0) == 3 && synapse_memory_chase_once(cycle.data(), 4, 3, 4) == 3;
        std::cout << "{\"self_test\":\"" << (ok ? "pass" : "fail") << "\"}\n";
        return ok ? 0 : 1;
    }
    std::uint64_t nodes=0, hops=0, samples=0, seed=0, start=0, cap=0, hopcap=0, cpu=0, group=0;
    bool seen[9] = {};
    const char* names[] = {"--nodes", "--hops", "--samples", "--seed", "--start", "--max-payload-bytes",
                           "--max-total-hops", "--affinity-cpu", "--affinity-group"};
    std::uint64_t* values[] = {&nodes,&hops,&samples,&seed,&start,&cap,&hopcap,&cpu,&group};
    for (int i=1; i<argc; ++i) {
        int index=0;
        while (index<9 && std::strcmp(argv[i], names[index]) != 0) ++index;
        if (index==9 || seen[index] || i+1>=argc || !integer(argv[++i], *values[index])) {
            std::cerr << "invalid, missing or duplicate option\n"; return 2;
        }
        seen[index]=true;
    }
#if defined(_WIN32)
    if (seen[7] != seen[8]) { std::cerr << "Windows affinity needs cpu and group\n"; return 2; }
#else
    if (seen[8]) { std::cerr << "affinity group unsupported\n"; return 2; }
#endif
    constexpr std::uint64_t hard_cap = UINT64_C(1073741824), hard_hops = UINT64_C(1000000000), hard_samples = 10000;
    for (int i=0; i<7; ++i) if (!seen[i]) { std::cerr << "required option missing\n"; return 2; }
    // Logical payload peak is max(generator order + next, retained next + samples).
    if (nodes < 2 || start >= nodes || !hops || hops % nodes == 0 || !samples || samples > hard_samples
        || !cap || cap > hard_cap || !hopcap || hopcap > hard_hops || hops > hopcap / samples
        || nodes > std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t)
        || nodes > cap / 16 || samples > (cap - nodes * 8) / sizeof(sample)) {
        std::cerr << "invalid or over-budget workload\n"; return 2;
    }
    if (seen[7] && (!synapse_affinity::set(group,cpu) || !synapse_affinity::verify(group,cpu))) {
        std::cerr << "affinity setup or verification failed\n"; return 1;
    }
    try {
        const auto next = synapse_memory::make_cycle(static_cast<std::size_t>(nodes), seed);
        const auto expected = terminal(next, start, hops);
        std::vector<sample> results;
        results.reserve(static_cast<std::size_t>(samples));
        bool valid = true;
        for (std::uint64_t i=0; i<samples; ++i) {
            const auto before = std::chrono::steady_clock::now();
            const auto observed = synapse_memory_chase_once(next.data(), next.size(), start, hops);
            const auto after = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(after-before).count();
            results.push_back({seconds, observed});
            if (observed != expected || !std::isfinite(seconds) || seconds <= 0) { valid=false; break; }
        }
        const bool affinity_after = !seen[7] || synapse_affinity::verify(group,cpu);
        if (!affinity_after) valid=false;
        std::cout.precision(std::numeric_limits<double>::max_digits10);
        std::cout << "{\"schema\":\"synapse-memory-cpu-chase-raw/0.1\",\"nodes\":" << nodes
                  << ",\"hops\":" << hops << ",\"requested_samples\":" << samples
                  << ",\"seed\":\"" << seed << "\",\"start\":\"" << start
                  << "\",\"cycle_algorithm\":\"splitmix64-fisher-yates/1\",\"oracle_coverage\":\"validated-single-cycle-order\",\"expected_terminal\":\"" << expected
                  << "\",\"max_payload_bytes\":" << cap << ",\"max_total_hops\":" << hopcap << ",\"samples\":[";
        for (std::size_t i=0; i<results.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << "{\"index\":" << i+1 << ",\"elapsed_seconds\":";
            if (std::isfinite(results[i].seconds)) std::cout << results[i].seconds;
            else std::cout << "null";
            std::cout << ",\"terminal\":\"" << results[i].terminal << "\",\"terminal_matches\":"
                      << (results[i].terminal==expected ? "true" : "false") << '}';
        }
        std::cout << ']';
        if (seen[7]) {
#if defined(_WIN32)
            std::cout << ",\"affinity\":{\"platform\":\"windows\",\"group\":" << group << ",\"cpu\":" << cpu;
#else
            std::cout << ",\"affinity\":{\"platform\":\"linux\",\"cpu\":" << cpu;
#endif
            std::cout << ",\"verified_before\":true,\"verified_after\":" << (affinity_after ? "true" : "false") << '}';
        }
        std::cout << ",\"process_status\":\"" << (valid && results.size()==samples ? "complete" : "partial")
                  << "\",\"scientific_acceptance\":\"unverified\"}\n";
        return valid ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << "collector failed: " << e.what() << '\n'; return 1; }
}
