#include <array>
#include <cstdint>
#include <cstdio>

#include "cuda_runtime.h"

#include "../benchmarks/memory_cuda_chase_once.cu"

namespace {

bool check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool check_terminals(std::uint64_t* device) {
    const std::array<std::uint64_t, 4> next{2, 0, 3, 1};
    const std::array<std::uint64_t, 4> cycle{0, 2, 3, 1};
    const std::array<std::uint64_t, 6> hop_counts{0, 1, 3, 4, 5, 12};
    constexpr std::uint64_t sentinel = 4;
    auto* terminal = device + next.size();
    if (!check(cudaMemcpy(device, next.data(), next.size() * sizeof(*device), cudaMemcpyHostToDevice),
               "copy links")) {
        return false;
    }

    for (std::size_t position = 0; position < cycle.size(); ++position) {
        for (const auto hops : hop_counts) {
            std::uint64_t actual = sentinel;
            if (!check(cudaMemcpy(terminal, &actual, sizeof(actual), cudaMemcpyHostToDevice),
                       "initialize terminal")) return false;
            synapse_cuda_chase_once<<<1, 1>>>(device, cycle[position], hops, terminal);
            if (!check(cudaGetLastError(), "launch chase")
                || !check(cudaDeviceSynchronize(), "complete chase")
                || !check(cudaMemcpy(&actual, terminal, sizeof(actual), cudaMemcpyDeviceToHost),
                          "copy terminal")) return false;
            const auto expected = cycle[(position + hops) % cycle.size()];
            if (actual != expected) {
                std::fprintf(stderr, "terminal mismatch for cycle position %zu and %llu hops\n",
                             position, static_cast<unsigned long long>(hops));
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    constexpr int device_ordinal = 0;
    cudaDeviceProp properties{};
    char pci_bus_id[32]{};
    if (!check(cudaSetDevice(device_ordinal), "select device")
        || !check(cudaGetDeviceProperties(&properties, device_ordinal), "inspect device")
        || !check(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device_ordinal),
                  "identify PCI device")) return 1;

    std::uint64_t* device = nullptr;
    if (!check(cudaMalloc(&device, 5 * sizeof(*device)), "allocate links and terminal")) return 1;
    const bool terminals_match = check_terminals(device);
    const bool released = check(cudaFree(device), "release links and terminal");
    if (!terminals_match || !released) return 1;

    std::printf("CUDA chase correctness passed on device %d (%s, PCI %s, SM %d.%d)\n",
                device_ordinal, properties.name, pci_bus_id, properties.major, properties.minor);
    return 0;
}
