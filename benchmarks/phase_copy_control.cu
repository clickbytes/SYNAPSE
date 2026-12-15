// Candidate local D2D copy control; correctness and timing are separate scopes.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kMiB = 1024u * 1024u;
struct Cell { unsigned size_mib; bool copy; };
const Cell cells[] = {{4, false}, {4, true}, {64, false}, {64, true}};

void checked(cudaError_t status, const char * op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}
struct Resources {
    std::uint32_t * src = nullptr, * dst = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    ~Resources() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream);
        if (dst) cudaFree(dst);
        if (src) cudaFree(src);
    }
};

void trial(Resources & r, const Cell & cell, int block, unsigned round, unsigned order, bool warmup, bool trace,
           const char * wait_mode, const char * pci, const cudaDeviceProp & prop, int runtime, int driver,
           const std::vector<std::uint32_t> & input, std::vector<std::uint32_t> & output) {
    const std::size_t bytes = static_cast<std::size_t>(cell.size_mib) * kMiB;
    checked(cudaMemsetAsync(r.dst, 0xa5, bytes, r.stream), "reset destination");
    checked(cudaStreamSynchronize(r.stream), "finish reset");
    const auto host_start = std::chrono::steady_clock::now();
    checked(cudaEventRecord(r.start, r.stream), "start event");
    if (cell.copy) checked(cudaMemcpyAsync(r.dst, r.src, bytes, cudaMemcpyDeviceToDevice, r.stream), "D2D copy");
    checked(cudaEventRecord(r.stop, r.stream), "stop event");
    checked(cudaEventSynchronize(r.stop), "stop synchronization");
    const auto host_end = std::chrono::steady_clock::now();
    float elapsed = 0;
    checked(cudaEventElapsedTime(&elapsed, r.start, r.stop), "event elapsed");
    checked(cudaMemcpy(output.data(), r.dst, bytes, cudaMemcpyDeviceToHost), "download destination");
    const std::size_t words = bytes / sizeof(std::uint32_t);
    std::uint64_t checksum = 0;
    bool correct = true;
    for (std::size_t i = 0; i < words; ++i) {
        checksum += output[i];
        const auto expected = cell.copy ? input[i] : 0xa5a5a5a5u;
        if (output[i] != expected) correct = false;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(host_end - host_start).count();
    std::printf("{\"schema\":\"synapse-phase-copy-control/0.1\",\"mode\":\"%s\",\"wait_mode\":\"%s\",\"block\":%d,\"round\":%u,\"order_index\":%u,\"warmup\":%s,\"trace_only\":%s,\"size_mib\":%u,\"bytes\":%llu,\"device_ordinal\":0,\"pci\":\"%s\",\"sm\":\"%d.%d\",\"runtime_version\":%d,\"driver_version\":%d,\"device_envelope_ms\":%.9g,\"host_ns\":%lld,\"checksum\":\"%llu\",\"correct\":%s}\n",
                cell.copy ? "copy" : "empty", wait_mode, block, round, order, warmup ? "true" : "false", trace ? "true" : "false",
                cell.size_mib, static_cast<unsigned long long>(bytes), pci, prop.major, prop.minor, runtime, driver, elapsed,
                static_cast<long long>(ns), static_cast<unsigned long long>(checksum), correct ? "true" : "false");
    std::fflush(stdout);
    if (!correct) throw std::runtime_error("destination correctness failed");
}
} // namespace

int main(int argc, char ** argv) {
    int block = -1, trace_size = 0;
    const char * wait_mode = "default";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--block") == 0 && i + 1 < argc && std::strlen(argv[i + 1]) == 1 &&
            argv[i + 1][0] >= '0' && argv[i + 1][0] <= '3') block = argv[++i][0] - '0';
        else if (std::strcmp(argv[i], "--trace-size-mib") == 0 && i + 1 < argc &&
                 (std::strcmp(argv[i + 1], "4") == 0 || std::strcmp(argv[i + 1], "64") == 0)) {
            trace_size = std::strcmp(argv[++i], "4") == 0 ? 4 : 64;
        } else if (std::strcmp(argv[i], "--wait-mode") == 0 && i + 1 < argc &&
                   (std::strcmp(argv[i + 1], "default") == 0 || std::strcmp(argv[i + 1], "blocking") == 0)) {
            wait_mode = argv[++i];
        } else {
            std::fprintf(stderr, "usage: phase_copy_control --block 0|1|2|3 [--trace-size-mib 4|64] [--wait-mode default|blocking]\n");
            return 2;
        }
    }
    if (block < 0) { std::fprintf(stderr, "--block is required\n"); return 2; }
    try {
        Resources r;
        checked(cudaSetDevice(0), "select device");
        cudaDeviceProp prop{}; char pci[32]{}; int runtime = 0, driver = 0;
        checked(cudaGetDeviceProperties(&prop, 0), "device properties");
        checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0), "PCI identity");
        checked(cudaRuntimeGetVersion(&runtime), "runtime version");
        checked(cudaDriverGetVersion(&driver), "driver version");
        checked(cudaMalloc(&r.src, 64 * kMiB), "allocate source");
        checked(cudaMalloc(&r.dst, 64 * kMiB), "allocate destination");
        checked(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "create stream");
        checked(cudaEventCreate(&r.start), "create start");
        checked(cudaEventCreateWithFlags(&r.stop, std::strcmp(wait_mode, "blocking") == 0
                                        ? cudaEventBlockingSync : cudaEventDefault), "create stop");
        std::vector<std::uint32_t> input(64 * kMiB / sizeof(std::uint32_t)), output(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint32_t>(i) * 31u + 7u;
        checked(cudaMemcpy(r.src, input.data(), 64 * kMiB, cudaMemcpyHostToDevice), "upload source");
        checked(cudaStreamSynchronize(nullptr), "complete source upload before nonblocking copy");
        if (trace_size) {
            trial(r, {static_cast<unsigned>(trace_size), true}, block, 1, 1, false, true,
                  wait_mode, pci, prop, runtime, driver, input, output);
        } else {
            for (unsigned round = 0; round < 7; ++round) {
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned rotated = (j + (block >= 2 ? 2 : 0)) % 4;
                    unsigned index = block % 2 == 0 ? rotated : 3 - rotated;
                    trial(r, cells[index], block, round + 1, j + 1, round < 2, false,
                          wait_mode, pci, prop, runtime, driver, input, output);
                }
            }
        }
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "phase_copy_control: %s\n", exc.what());
        return 1;
    }
    return 0;
}
