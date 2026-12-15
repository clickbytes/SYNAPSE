// Candidate Q15 collector. No execution or performance claim follows from this source.
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kWords = 64u * 1024u * 1024u / sizeof(std::uint32_t);
constexpr unsigned kComputeBlocks = 24, kComputeThreads = 128;
constexpr unsigned kMemoryBlocks = 96, kMemoryThreads = 256;
constexpr unsigned kComputeCount = kComputeBlocks * kComputeThreads;
constexpr std::uint32_t kRounds = 200000;
constexpr unsigned kWarmup = 2, kSamples = 5;

void checked(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

__global__ void phase_control_compute(std::uint32_t * out, std::uint32_t rounds) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t value = i + 1u;
    for (std::uint32_t j = 0; j < rounds; ++j) value = value * 1664525u + 1013904223u;
    out[i] = value;
}

__global__ void phase_control_memory(const std::uint32_t * input, std::uint32_t * out, std::size_t count) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = gridDim.x * blockDim.x;
    for (; i < count; i += stride) out[i] = (input[i] ^ 0x5a5a5a5au) + static_cast<std::uint32_t>(i) * 17u;
}

// Compose affine maps modulo 2^32 independently of the device iteration loop.
void affine_power(std::uint32_t rounds, std::uint32_t & mul, std::uint32_t & add) {
    std::uint32_t a = 1664525u, b = 1013904223u;
    mul = 1u; add = 0u;
    while (rounds) {
        if (rounds & 1u) { add = a * add + b; mul = a * mul; }
        b = a * b + b; a = a * a; rounds >>= 1;
    }
}

struct Mode { const char * name; bool compute, memory; int kind; bool compute_first; };
// kind: 0 solo, 1 same stream, 2 cross-stream dependency, 3 common release.
const Mode modes[] = {
    {"compute", true, false, 0, true}, {"memory", false, true, 0, false},
    {"serial_cm", true, true, 1, true}, {"serial_mc", true, true, 1, false},
    {"dependency_cm", true, true, 2, true}, {"dependency_mc", true, true, 2, false},
    {"common_cm", true, true, 3, true}, {"common_mc", true, true, 3, false},
};

struct Resources {
    std::uint32_t * input = nullptr, * memory_out = nullptr, * compute_out = nullptr;
    cudaStream_t control = nullptr, compute = nullptr, memory = nullptr;
    cudaEvent_t start = nullptr, compute_done = nullptr, memory_done = nullptr, stop = nullptr;
    ~Resources() {
        if (stop) cudaEventDestroy(stop);
        if (memory_done) cudaEventDestroy(memory_done);
        if (compute_done) cudaEventDestroy(compute_done);
        if (start) cudaEventDestroy(start);
        if (memory) cudaStreamDestroy(memory);
        if (compute) cudaStreamDestroy(compute);
        if (control) cudaStreamDestroy(control);
        if (compute_out) cudaFree(compute_out);
        if (memory_out) cudaFree(memory_out);
        if (input) cudaFree(input);
    }
};

void launch_compute(Resources & r, cudaStream_t stream, std::uint32_t rounds) {
    phase_control_compute<<<kComputeBlocks, kComputeThreads, 0, stream>>>(r.compute_out, rounds);
    checked(cudaGetLastError(), "compute launch");
    checked(cudaEventRecord(r.compute_done, stream), "compute completion marker");
}
void launch_memory(Resources & r, cudaStream_t stream, std::size_t words) {
    phase_control_memory<<<kMemoryBlocks, kMemoryThreads, 0, stream>>>(r.input, r.memory_out, words);
    checked(cudaGetLastError(), "memory launch");
    checked(cudaEventRecord(r.memory_done, stream), "memory completion marker");
}

void trial(Resources & r, const Mode & mode, unsigned iteration, unsigned order_index, int block, bool warmup, bool trace,
           const cudaDeviceProp & prop, const char * bus, int runtime, int driver,
           const std::vector<std::uint32_t> & expected_input, std::vector<std::uint32_t> & host_memory,
           std::uint32_t rounds, std::size_t words, bool swap_workers = false, bool reverse_waits = false) {
    checked(cudaMemsetAsync(r.compute_out, 0xa5, kComputeCount * sizeof(std::uint32_t), r.control), "reset compute");
    checked(cudaMemsetAsync(r.memory_out, 0xa5, words * sizeof(std::uint32_t), r.control), "reset memory");
    checked(cudaStreamSynchronize(r.control), "finish resets");
    const auto host_start = std::chrono::steady_clock::now();
    checked(cudaEventRecord(r.start, r.control), "start marker");
    const cudaStream_t first_wait = reverse_waits ? r.memory : r.compute;
    const cudaStream_t second_wait = reverse_waits ? r.compute : r.memory;
    checked(cudaStreamWaitEvent(first_wait, r.start, 0), "first worker start wait");
    checked(cudaStreamWaitEvent(second_wait, r.start, 0), "second worker start wait");
    cudaStream_t cs = swap_workers ? r.memory : r.compute;
    cudaStream_t ms = mode.kind == 1 ? cs : swap_workers ? r.compute : r.memory;
    if (mode.compute_first) {
        if (mode.compute) launch_compute(r, cs, rounds);
        if (mode.kind == 2) checked(cudaStreamWaitEvent(ms, r.compute_done, 0), "memory dependency");
        if (mode.memory) launch_memory(r, ms, words);
    } else {
        if (mode.memory) launch_memory(r, ms, words);
        if (mode.kind == 2) checked(cudaStreamWaitEvent(cs, r.memory_done, 0), "compute dependency");
        if (mode.compute) launch_compute(r, cs, rounds);
    }
    if (mode.compute) checked(cudaStreamWaitEvent(r.control, r.compute_done, 0), "control compute wait");
    if (mode.memory) checked(cudaStreamWaitEvent(r.control, r.memory_done, 0), "control memory wait");
    checked(cudaEventRecord(r.stop, r.control), "stop marker");
    checked(cudaEventSynchronize(r.stop), "stop synchronization");
    const auto host_end = std::chrono::steady_clock::now();
    float envelope = 0, compute_ms = 0, memory_ms = 0;
    checked(cudaEventElapsedTime(&envelope, r.start, r.stop), "envelope elapsed");
    if (mode.compute) checked(cudaEventElapsedTime(&compute_ms, r.start, r.compute_done), "compute elapsed");
    if (mode.memory) checked(cudaEventElapsedTime(&memory_ms, r.start, r.memory_done), "memory elapsed");
    std::vector<std::uint32_t> host_compute(kComputeCount);
    std::uint64_t compute_sum = 0, memory_sum = 0;
    bool valid = true;
    if (mode.compute) {
        checked(cudaMemcpy(host_compute.data(), r.compute_out, host_compute.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "copy compute result");
        std::uint32_t mul, add; affine_power(rounds, mul, add);
        for (std::size_t i = 0; i < host_compute.size(); ++i) {
            compute_sum += host_compute[i];
            if (host_compute[i] != mul * static_cast<std::uint32_t>(i + 1) + add) valid = false;
        }
    }
    if (mode.memory) {
        checked(cudaMemcpy(host_memory.data(), r.memory_out, words * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "copy memory result");
        for (std::size_t i = 0; i < words; ++i) {
            memory_sum += host_memory[i];
            if (host_memory[i] != ((expected_input[i] ^ 0x5a5a5a5au) + static_cast<std::uint32_t>(i) * 17u)) valid = false;
        }
    }
    const auto host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(host_end - host_start).count();
    std::printf("{\"schema\":\"synapse-phase-control/0.1\",\"mode\":\"%s\",\"block\":%d,\"order_index\":%u,\"iteration\":%u,\"warmup\":%s,\"trace_only\":%s,\"device_ordinal\":0,\"pci\":\"%s\",\"sm\":\"%d.%d\",\"runtime_version\":%d,\"driver_version\":%d,\"compute_blocks\":%u,\"compute_threads\":%u,\"rounds\":%u,\"memory_blocks\":%u,\"memory_threads\":%u,\"memory_words\":%llu,\"host_ns\":%lld,\"device_envelope_ms\":%.9g,",
                mode.name, block, order_index, iteration, warmup ? "true" : "false", trace ? "true" : "false", bus, prop.major, prop.minor,
                runtime, driver, kComputeBlocks, kComputeThreads, rounds, kMemoryBlocks, kMemoryThreads,
                static_cast<unsigned long long>(words), static_cast<long long>(host_ns), envelope);
    if (mode.compute) std::printf("\"compute_completion_ms\":%.9g,\"compute_checksum\":\"%llu\",", compute_ms, static_cast<unsigned long long>(compute_sum));
    else std::printf("\"compute_completion_ms\":null,\"compute_checksum\":null,");
    if (mode.memory) std::printf("\"memory_completion_ms\":%.9g,\"memory_checksum\":\"%llu\",", memory_ms, static_cast<unsigned long long>(memory_sum));
    else std::printf("\"memory_completion_ms\":null,\"memory_checksum\":null,");
    std::printf("\"correct\":%s}\n", valid ? "true" : "false");
    std::fflush(stdout);
    if (!valid) throw std::runtime_error("output correctness failed");
}
} // namespace

int main(int argc, char ** argv) {
    bool trace = false;
    int block = -1;
    const char * selected_mode = nullptr;
    const char * primer_name = nullptr;
    const char * worker_epochs = nullptr;
    const char * worker_priority = nullptr;
    bool swap_primer_stream = false;
    bool reverse_worker_creation = false, reverse_primer_waits = false, swap_scored_workers = false;
    std::uint32_t rounds = kRounds;
    std::size_t words = kWords;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trace-only") == 0) trace = true;
        else if (std::strcmp(argv[i], "--block") == 0 && i + 1 < argc &&
                 std::strlen(argv[i + 1]) == 1 && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '3') block = argv[++i][0] - '0';
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) selected_mode = argv[++i];
        else if (std::strcmp(argv[i], "--prime") == 0 && i + 1 < argc) primer_name = argv[++i];
        else if (std::strcmp(argv[i], "--swap-prime-stream") == 0) swap_primer_stream = true;
        else if (std::strcmp(argv[i], "--reverse-worker-creation") == 0) reverse_worker_creation = true;
        else if (std::strcmp(argv[i], "--reverse-primer-waits") == 0) reverse_primer_waits = true;
        else if (std::strcmp(argv[i], "--swap-scored-streams") == 0) swap_scored_workers = true;
        else if (std::strcmp(argv[i], "--worker-epochs") == 0 && i + 1 < argc && !worker_epochs &&
                 (std::strcmp(argv[i + 1], "AAA") == 0 || std::strcmp(argv[i + 1], "ABA") == 0 ||
                  std::strcmp(argv[i + 1], "BAB") == 0 || std::strcmp(argv[i + 1], "BBB") == 0))
            worker_epochs = argv[++i];
        else if (std::strcmp(argv[i], "--worker-priority") == 0 && i + 1 < argc && !worker_priority &&
                 (std::strcmp(argv[i + 1], "equal") == 0 || std::strcmp(argv[i + 1], "compute-high") == 0 ||
                  std::strcmp(argv[i + 1], "memory-high") == 0)) worker_priority = argv[++i];
        else if (std::strcmp(argv[i], "--compute-rounds") == 0 && i + 1 < argc &&
                 (std::strcmp(argv[i + 1], "50000") == 0 || std::strcmp(argv[i + 1], "75000") == 0 ||
                  std::strcmp(argv[i + 1], "125000") == 0 || std::strcmp(argv[i + 1], "200000") == 0 ||
                  std::strcmp(argv[i + 1], "300000") == 0 || std::strcmp(argv[i + 1], "400000") == 0))
            rounds = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--memory-mib") == 0 && i + 1 < argc &&
                 (std::strcmp(argv[i + 1], "16") == 0 || std::strcmp(argv[i + 1], "24") == 0 ||
                  std::strcmp(argv[i + 1], "32") == 0 || std::strcmp(argv[i + 1], "48") == 0 ||
                  std::strcmp(argv[i + 1], "64") == 0))
            words = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10)) * 1024u * 1024u / sizeof(std::uint32_t);
        else { std::fprintf(stderr, "invalid option; pass --block 0|1|2|3 with a primer or trace selection\n"); return 2; }
    }
    const Mode * selected = nullptr;
    if (selected_mode) for (const auto & mode : modes) {
        if (std::strcmp(selected_mode, mode.name) == 0 && mode.compute && mode.memory) selected = &mode;
    }
    const Mode * primer = nullptr;
    if (primer_name) for (const auto & mode : modes) {
        if (std::strcmp(primer_name, mode.name) == 0) primer = &mode;
    }
    if (block < 0 || (trace && (!selected || primer_name)) || (!trace && selected_mode) ||
        (primer_name && !primer) || (swap_primer_stream && (!primer || primer->kind != 0)) ||
        (reverse_primer_waits && !primer) ||
        (worker_priority && (trace || worker_epochs || swap_scored_workers || reverse_worker_creation ||
                             reverse_primer_waits || !primer_name || std::strcmp(primer_name, "compute") != 0)) ||
        (worker_epochs && (trace || swap_scored_workers || swap_primer_stream || reverse_worker_creation ||
                           reverse_primer_waits || !primer_name || std::strcmp(primer_name, "compute") != 0))) {
        std::fprintf(stderr, "invalid block, trace or primer options\n"); return 2;
    }
    try {
        Resources r;
        checked(cudaSetDevice(0), "select device");
        CUmoduleLoadingMode loading{};
        if (cuModuleGetLoadingMode(&loading) != CUDA_SUCCESS ||
            (loading != CU_MODULE_LAZY_LOADING && loading != CU_MODULE_EAGER_LOADING)) {
            throw std::runtime_error("could not identify CUDA module-loading policy");
        }
        std::fprintf(stderr, "module_loading=%s\n", loading == CU_MODULE_LAZY_LOADING ? "LAZY" : "EAGER");
        cudaDeviceProp prop{}; char bus[32]{}; int runtime = 0, driver = 0;
        checked(cudaGetDeviceProperties(&prop, 0), "device properties");
        checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0), "PCI identity");
        checked(cudaRuntimeGetVersion(&runtime), "runtime version");
        checked(cudaDriverGetVersion(&driver), "driver version");
        checked(cudaMalloc(&r.input, words * sizeof(std::uint32_t)), "allocate input");
        checked(cudaMalloc(&r.memory_out, words * sizeof(std::uint32_t)), "allocate memory output");
        checked(cudaMalloc(&r.compute_out, kComputeCount * sizeof(std::uint32_t)), "allocate compute output");
        checked(cudaStreamCreateWithFlags(&r.control, cudaStreamNonBlocking), "control stream");
        auto * first_worker = reverse_worker_creation ? &r.memory : &r.compute;
        auto * second_worker = reverse_worker_creation ? &r.compute : &r.memory;
        if (worker_priority) {
            int least = 0, greatest = 0, compute_priority = 0, memory_priority = 0;
            checked(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priority range");
            if (least == greatest) throw std::runtime_error("stream priority range collapsed");
            if (std::strcmp(worker_priority, "compute-high") == 0) {
                compute_priority = greatest; memory_priority = least;
            } else if (std::strcmp(worker_priority, "memory-high") == 0) {
                compute_priority = least; memory_priority = greatest;
            }
            checked(cudaStreamCreateWithPriority(&r.compute, cudaStreamNonBlocking, compute_priority), "compute priority stream");
            checked(cudaStreamCreateWithPriority(&r.memory, cudaStreamNonBlocking, memory_priority), "memory priority stream");
            int actual_compute = 0, actual_memory = 0;
            checked(cudaStreamGetPriority(r.compute, &actual_compute), "compute priority readback");
            checked(cudaStreamGetPriority(r.memory, &actual_memory), "memory priority readback");
            std::fprintf(stderr, "worker_priority=%s least=%d greatest=%d compute=%d memory=%d\n",
                         worker_priority, least, greatest, actual_compute, actual_memory);
            if (actual_compute != compute_priority || actual_memory != memory_priority) {
                throw std::runtime_error("worker priority readback mismatch");
            }
        } else {
            checked(cudaStreamCreateWithFlags(first_worker, cudaStreamNonBlocking), "first worker stream");
            checked(cudaStreamCreateWithFlags(second_worker, cudaStreamNonBlocking), "second worker stream");
        }
        checked(cudaEventCreate(&r.start), "start event");
        checked(cudaEventCreate(&r.compute_done), "compute event");
        checked(cudaEventCreate(&r.memory_done), "memory event");
        checked(cudaEventCreate(&r.stop), "stop event");
        std::vector<std::uint32_t> input(words), output(words);
        for (std::size_t i = 0; i < words; ++i) input[i] = static_cast<std::uint32_t>(i) * 31u + 7u;
        checked(cudaMemcpy(r.input, input.data(), words * sizeof(std::uint32_t), cudaMemcpyHostToDevice), "upload input");
        checked(cudaStreamSynchronize(nullptr), "complete input upload before worker submissions");
        if (trace) {
            trial(r, *selected, 1, 1, block, false, true, prop, bus, runtime, driver, input, output,
                  rounds, words, swap_scored_workers);
            return 0;
        }
        if (primer) {
            trial(r, *primer, 0, 0, block, true, false, prop, bus, runtime, driver, input, output,
                  rounds, words, swap_primer_stream, reverse_primer_waits);
        }
        const unsigned total = kWarmup + kSamples;
        const unsigned iterations = worker_epochs ? 3 * total : total;
        for (unsigned iteration = 0; iteration < iterations; ++iteration) {
            for (unsigned j = 0; j < sizeof(modes) / sizeof(modes[0]); ++j) {
                const unsigned count = static_cast<unsigned>(sizeof(modes) / sizeof(modes[0]));
                const unsigned rotated = (j + (block >= 2 ? count / 2 : 0)) % count;
                unsigned index = block % 2 == 0 ? rotated : count - 1 - rotated;
                const bool swapped = worker_epochs ? worker_epochs[iteration / total] == 'B' : swap_scored_workers;
                trial(r, modes[index], iteration + 1, j + 1, block, iteration % total < kWarmup, false,
                      prop, bus, runtime, driver, input, output, rounds, words, swapped);
            }
        }
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "phase_control: %s\n", exc.what());
        return 1;
    }
    return 0;
}
