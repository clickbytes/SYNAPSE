// Experimental CPU collector; raw output does not certify evidence or placement.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>
#include "memory_cpu_affinity.h"

extern "C" std::uint64_t synapse_memory_read_once(const std::uint64_t*, std::size_t);

static std::uint64_t expected_checksum(std::uint64_t count) {
    constexpr std::uint64_t pattern = UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t sum = 0;
    for (unsigned bit = 0; bit < 64; ++bit) {
        const std::uint64_t half = UINT64_C(1) << bit;
        std::uint64_t ones;
        if (bit == 63) {
            ones = count > half ? count - half : 0;
        } else {
            const std::uint64_t period = half << 1;
            const std::uint64_t remainder = count % period;
            ones = (count / period) * half + (remainder > half ? remainder - half : 0);
        }
        if (pattern & half) ones = count - ones;
        sum += ones * half;
    }
    return sum;
}

static bool parse_integer(const char* text, std::uint64_t& value) {
    if (!text || !*text) return false;
    value = 0;
    for (const char* p = text; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const unsigned digit = static_cast<unsigned>(*p - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) return false;
        value = value * 10 + digit;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) {
        std::uint64_t data[] = {UINT64_C(0x9e3779b97f4a7c15), UINT64_C(0x9e3779b97f4a7c14),
                                UINT64_C(0x9e3779b97f4a7c17), UINT64_C(0x9e3779b97f4a7c16)};
        const bool initial = synapse_memory_read_once(data, 4) == expected_checksum(4);
        std::swap(data[0], data[1]);
        const bool position_check = synapse_memory_read_once(data, 4) == expected_checksum(4)
                                    && data[0] != UINT64_C(0x9e3779b97f4a7c15);
        std::swap(data[0], data[1]);
        data[1] ^= 1;
        const bool ok = initial && position_check && synapse_memory_read_once(data, 4) != expected_checksum(4)
                        && synapse_memory_read_once(data, 0) == expected_checksum(0);
        std::cout << "{\"self_test\":\"" << (ok ? "pass" : "fail") << "\"}\n";
        return ok ? 0 : 1;
    }
    std::uint64_t elements = 0, samples = 0, max_bytes = 0, max_read_bytes = 0, cpu = 0, group = 0;
    bool seen_elements = false, seen_samples = false, seen_max_bytes = false, seen_max_read_bytes = false;
    bool seen_cpu = false, seen_group = false, affinity_test = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--affinity-self-test") == 0 && !affinity_test) { affinity_test = true; continue; }
        if (i + 1 >= argc) { std::cerr << "missing option value\n"; return 2; }
        std::uint64_t* destination = nullptr;
        if (std::strcmp(argv[i], "--elements") == 0 && !seen_elements) { destination = &elements; seen_elements = true; }
        else if (std::strcmp(argv[i], "--samples") == 0 && !seen_samples) { destination = &samples; seen_samples = true; }
        else if (std::strcmp(argv[i], "--max-bytes") == 0 && !seen_max_bytes) { destination = &max_bytes; seen_max_bytes = true; }
        else if (std::strcmp(argv[i], "--max-read-bytes") == 0 && !seen_max_read_bytes) { destination = &max_read_bytes; seen_max_read_bytes = true; }
        else if (std::strcmp(argv[i], "--affinity-cpu") == 0 && !seen_cpu) { destination = &cpu; seen_cpu = true; }
        else if (std::strcmp(argv[i], "--affinity-group") == 0 && !seen_group) { destination = &group; seen_group = true; }
        else { std::cerr << "unknown or duplicate option\n"; return 2; }
        if (!parse_integer(argv[++i], *destination)) { std::cerr << "expected non-negative integer\n"; return 2; }
    }
#if defined(_WIN32)
    if (seen_cpu != seen_group) { std::cerr << "Windows affinity requires cpu and group\n"; return 2; }
#else
    if (seen_group) { std::cerr << "affinity group unsupported\n"; return 2; }
#endif
    if (affinity_test && (!seen_cpu || seen_elements || seen_samples || seen_max_bytes || seen_max_read_bytes)) {
        std::cerr << "affinity self-test requires only affinity options\n"; return 2;
    }
    constexpr std::uint64_t HARD_MAX_BYTES = UINT64_C(1073741824);
    constexpr std::uint64_t HARD_MAX_SAMPLES = 10000;
    if (!affinity_test && (!seen_elements || !seen_samples || !seen_max_bytes || !seen_max_read_bytes ||
        !elements || !samples || !max_bytes || !max_read_bytes || max_bytes > HARD_MAX_BYTES || samples > HARD_MAX_SAMPLES ||
        elements > max_bytes / sizeof(std::uint64_t) || elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t) ||
        elements > (max_read_bytes / samples) / sizeof(std::uint64_t))) {
        std::cerr << "missing or out-of-range resource limit\n"; return 2;
    }
    if (seen_cpu && (!synapse_affinity::set(group, cpu) || !synapse_affinity::verify(group, cpu))) {
        std::cerr << "affinity setup or verification failed\n"; return 1;
    }
    if (affinity_test) {
        std::cout << "{\"affinity_self_test\":\"pass\"}\n";
        return 0;
    }
    try {
        std::vector<std::uint64_t> data(static_cast<std::size_t>(elements));
        const std::uint64_t expected = expected_checksum(elements);
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<std::uint64_t>(i) ^ UINT64_C(0x9e3779b97f4a7c15);
        }
        struct sample { double seconds; std::uint64_t checksum; };
        std::vector<sample> results;
        results.reserve(static_cast<std::size_t>(samples));
        bool valid = true;
        for (std::uint64_t i = 0; i < samples; ++i) {
            const auto start = std::chrono::steady_clock::now();
            const std::uint64_t checksum = synapse_memory_read_once(data.data(), data.size());
            const auto end = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(end - start).count();
            results.push_back({seconds, checksum});
            if (checksum != expected || !(seconds > 0)) { valid = false; break; }
        }
        // These bounded reads occur after all timed samples, not between them.
        const std::size_t candidates[] = {0, (data.size() - 1) / 2, data.size() - 1};
        std::vector<std::pair<std::size_t, std::uint64_t>> positions;
        for (const auto index : candidates) {
            if (!positions.empty() && positions.back().first == index) continue;
            const auto value = data[index];
            positions.emplace_back(index, value);
            if (value != (static_cast<std::uint64_t>(index) ^ UINT64_C(0x9e3779b97f4a7c15))) valid = false;
        }
        const bool affinity_after = !seen_cpu || synapse_affinity::verify(group, cpu);
        if (!affinity_after) valid = false;
        std::cout.precision(std::numeric_limits<double>::max_digits10);
        std::cout << "{\"schema\":\"synapse-memory-cpu-raw/draft\",\"elements\":" << elements
                  << ",\"declared_read_bytes_per_sample\":" << elements * sizeof(std::uint64_t)
                  << ",\"requested_samples\":" << samples << ",\"expected_checksum\":\"" << expected
                  << "\",\"samples\":[";
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << "{\"index\":" << i + 1 << ",\"elapsed_seconds\":" << results[i].seconds
                      << ",\"checksum\":\"" << results[i].checksum << "\",\"checksum_matches\":"
                      << (results[i].checksum == expected ? "true" : "false") << '}';
        }
        std::cout << "],\"position_checks\":[";
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << "{\"index\":" << positions[i].first << ",\"value\":\"" << positions[i].second << "\"}";
        }
        std::cout << ']';
        if (seen_cpu) {
#if defined(_WIN32)
            std::cout << ",\"affinity\":{\"platform\":\"windows\",\"group\":" << group << ",\"cpu\":" << cpu;
#else
            std::cout << ",\"affinity\":{\"platform\":\"linux\",\"cpu\":" << cpu;
#endif
            std::cout << ",\"verified_before\":true,\"verified_after\":" << (affinity_after ? "true" : "false") << '}';
        }
        std::cout << ",\"process_status\":\"" << (valid && results.size() == samples ? "complete" : "partial")
                  << "\",\"scientific_acceptance\":\"unverified\"}\n";
        return valid ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "collector failed: " << error.what() << '\n';
        return 1;
    }
}
