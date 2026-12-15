// Bounded load step for externally collected telemetry; no telemetry is read here.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kWords = 64u * 1024u * 1024u / sizeof(std::uint32_t);
constexpr unsigned kBlocks = 24, kThreads = 128, kRounds = 20000, kBatch = 16;
constexpr std::uint32_t kMultiplier = 1664525u, kAddend = 1013904223u;

void checked(cudaError_t status, const char * op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

__global__ void compute_kernel(std::uint32_t * output, unsigned rounds) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t value = i + 1u;
    for (unsigned j = 0; j < rounds; ++j) value = value * kMultiplier + kAddend;
    output[i] = value;
}

std::uint32_t reference(std::uint32_t value, unsigned rounds) {
    std::uint32_t a = kMultiplier, b = kAddend, result_a = 1u, result_b = 0u;
    while (rounds) {
        if (rounds & 1u) { result_b = a * result_b + b; result_a = a * result_a; }
        b = a * b + b;
        a = a * a;
        rounds >>= 1;
    }
    return result_a * value + result_b;
}

struct Resources {
    std::uint32_t * src = nullptr, * dst = nullptr;
    cudaStream_t stream = nullptr;
    ~Resources() {
        if (stream) cudaStreamDestroy(stream);
        if (dst) cudaFree(dst);
        if (src) cudaFree(src);
    }
};

void submit(Resources & r, bool compute) {
    if (compute) {
        compute_kernel<<<kBlocks, kThreads, 0, r.stream>>>(r.dst, kRounds);
        checked(cudaGetLastError(), "launch compute");
    } else {
        checked(cudaMemcpyAsync(r.dst, r.src, kWords * sizeof(std::uint32_t),
                                cudaMemcpyDeviceToDevice, r.stream), "submit copy");
    }
}

bool validate(Resources & r, bool compute, const std::vector<std::uint32_t> & input,
              std::vector<std::uint32_t> & output, std::uint64_t & checksum) {
    const std::size_t count = compute ? kBlocks * kThreads : kWords;
    checked(cudaMemcpy(output.data(), r.dst, count * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "download output");
    checksum = 0;
    bool correct = true;
    for (std::size_t i = 0; i < count; ++i) {
        checksum += output[i];
        if (output[i] != (compute ? reference(static_cast<std::uint32_t>(i) + 1u, kRounds) : input[i])) correct = false;
    }
    return correct;
}
} // namespace

int main(int argc, char ** argv) {
    const char * kind = nullptr;
    int seconds = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--kind") == 0 && i + 1 < argc && !kind) kind = argv[++i];
        else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc && !seconds) {
            const char * value = argv[++i];
            if (std::strcmp(value, "6") == 0) seconds = 6;
            else if (std::strcmp(value, "15") == 0) seconds = 15;
            else { std::fprintf(stderr, "invalid seconds\n"); return 2; }
        } else { std::fprintf(stderr, "usage: phase_energy_load --kind compute|copy --seconds 6|15\n"); return 2; }
    }
    if (!kind || (std::strcmp(kind, "compute") != 0 && std::strcmp(kind, "copy") != 0) || !seconds) {
        std::fprintf(stderr, "usage: phase_energy_load --kind compute|copy --seconds 6|15\n"); return 2;
    }
    const bool compute = std::strcmp(kind, "compute") == 0;
    try {
        Resources r;
        checked(cudaSetDevice(0), "select device");
        cudaDeviceProp prop{}; char pci[32]{}; int runtime = 0, driver = 0;
        checked(cudaGetDeviceProperties(&prop, 0), "device properties");
        checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0), "PCI identity");
        checked(cudaRuntimeGetVersion(&runtime), "runtime version");
        checked(cudaDriverGetVersion(&driver), "driver version");
        if (prop.major != 8 || prop.minor != 6 || std::strstr(prop.name, "RTX 3070 Ti") == nullptr)
            throw std::runtime_error("unexpected device: expected RTX 3070 Ti SM 8.6 at ordinal 0");
        const std::size_t count = compute ? kBlocks * kThreads : kWords;
        checked(cudaMalloc(&r.dst, count * sizeof(std::uint32_t)), "allocate output");
        std::vector<std::uint32_t> input(compute ? 0 : kWords), output(count);
        checked(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "create stream");
        if (!compute) {
            checked(cudaMalloc(&r.src, kWords * sizeof(std::uint32_t)), "allocate input");
            for (std::size_t i = 0; i < kWords; ++i) input[i] = static_cast<std::uint32_t>(i) * 31u + 7u;
            checked(cudaMemcpyAsync(r.src, input.data(), kWords * sizeof(std::uint32_t), cudaMemcpyHostToDevice, r.stream), "upload input");
            checked(cudaStreamSynchronize(r.stream), "complete upload");
        }
        checked(cudaMemsetAsync(r.dst, 0xa5, count * sizeof(std::uint32_t), r.stream), "reset output");
        submit(r, compute);
        checked(cudaStreamSynchronize(r.stream), "complete preflight");
        std::uint64_t checksum = 0;
        if (!validate(r, compute, input, output, checksum)) throw std::runtime_error("preflight correctness failed");
        std::printf("{\"event\":\"ready\",\"kind\":\"%s\",\"seconds\":%d,\"device_ordinal\":0,\"pci\":\"%s\",\"sm\":\"%d.%d\",\"runtime_version\":%d,\"driver_version\":%d,\"batch_ops\":%u,\"compute_blocks\":%u,\"compute_threads\":%u,\"compute_rounds\":%u,\"copy_bytes\":%llu}\n",
                    kind, seconds, pci, prop.major, prop.minor, runtime, driver, kBatch, kBlocks, kThreads, kRounds,
                    static_cast<unsigned long long>(kWords * sizeof(std::uint32_t)));
        std::fflush(stdout);
        char line[16];
        if (!std::fgets(line, sizeof(line), stdin) || (std::strcmp(line, "go\n") != 0 && std::strcmp(line, "go\r\n") != 0))
            throw std::runtime_error("expected go line");
        std::printf("{\"event\":\"started\"}\n");
        std::fflush(stdout);
        const auto start = std::chrono::steady_clock::now();
        std::uint64_t batches = 0;
        do {
            for (unsigned i = 0; i < kBatch; ++i) submit(r, compute);
            checked(cudaStreamSynchronize(r.stream), "complete batch");
            ++batches;
        } while (std::chrono::steady_clock::now() - start < std::chrono::seconds(seconds));
        const auto end = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        std::printf("{\"event\":\"stopped\",\"batches\":%llu,\"ops\":%llu,\"host_elapsed_ns\":%lld}\n",
                    static_cast<unsigned long long>(batches), static_cast<unsigned long long>(batches * kBatch),
                    static_cast<long long>(elapsed));
        std::fflush(stdout);
        if (!std::fgets(line, sizeof(line), stdin) || (std::strcmp(line, "check\n") != 0 && std::strcmp(line, "check\r\n") != 0))
            throw std::runtime_error("expected check line");
        const bool correct = validate(r, compute, input, output, checksum);
        std::printf("{\"event\":\"result\",\"correct\":%s,\"checksum\":\"%llu\"}\n",
                    correct ? "true" : "false", static_cast<unsigned long long>(checksum));
        std::fflush(stdout);
        return correct ? 0 : 1;
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "phase_energy_load: %s\n", exc.what());
        return 1;
    }
}
