// Timing-free bounded correctness fixture for two independent CUDA streams.
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

namespace {
constexpr int kCount = 64;
constexpr std::uint32_t kRounds = 37;
constexpr std::uint32_t kSentinel = 0xa5a5a5a5u;

__global__ void recurrence(std::uint32_t * output, std::uint32_t rounds) {
    const unsigned i = threadIdx.x;
    if (i >= kCount) return;
    std::uint32_t value = i + 1u;
    for (std::uint32_t j = 0; j < rounds; ++j) {
        value = value * 1664525u + 1013904223u;
    }
    output[i] = value;
}

__global__ void update(std::uint32_t * data) {
    const unsigned i = threadIdx.x;
    if (i < kCount) data[i] = (data[i] ^ 0x5a5a5a5au) + i * 17u;
}

bool check(cudaError_t status) {
    return status == cudaSuccess;
}

bool run_case(std::uint32_t * out, std::uint32_t * data, cudaStream_t compute_stream,
              cudaStream_t memory_stream, const std::uint32_t * input) {
    if (!check(cudaMemset(out, 0xa5, kCount * sizeof(*out))) ||
        !check(cudaMemcpy(data, input, kCount * sizeof(*data), cudaMemcpyHostToDevice)) ||
        !check(cudaDeviceSynchronize())) return false;
    recurrence<<<1, kCount, 0, compute_stream>>>(out, kRounds);
    if (!check(cudaGetLastError())) return false;
    update<<<1, kCount, 0, memory_stream>>>(data);
    if (!check(cudaGetLastError()) || !check(cudaDeviceSynchronize())) return false;
    std::uint32_t got_out[kCount], got_data[kCount];
    if (!check(cudaMemcpy(got_out, out, sizeof(got_out), cudaMemcpyDeviceToHost)) ||
        !check(cudaMemcpy(got_data, data, sizeof(got_data), cudaMemcpyDeviceToHost))) return false;
    for (std::uint32_t i = 0; i < kCount; ++i) {
        // Closed affine form after 37 steps modulo 2^32.
        const std::uint32_t expected = 0xdb486eddu * (i + 1u) + 0x9c0b6b23u;
        if (got_out[i] == kSentinel || got_out[i] != expected ||
            got_data[i] != ((input[i] ^ 0x5a5a5a5au) + i * 17u)) return false;
    }
    return true;
}
} // namespace

int main() {
    std::uint32_t input[kCount];
    for (std::uint32_t i = 0; i < kCount; ++i) input[i] = i * 31u + 7u;
    std::uint32_t *out = nullptr, *data = nullptr;
    cudaStream_t compute_stream = nullptr, memory_stream = nullptr;
    bool ok = check(cudaSetDevice(0));
    if (ok) ok = check(cudaMalloc(&out, sizeof(input)));
    if (ok) ok = check(cudaMalloc(&data, sizeof(input)));
    if (ok) ok = check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    if (ok) ok = check(cudaStreamCreateWithFlags(&memory_stream, cudaStreamNonBlocking));
    if (ok) ok = run_case(out, data, nullptr, nullptr, input);
    if (ok) ok = run_case(out, data, compute_stream, memory_stream, input);
    if (memory_stream && !check(cudaStreamDestroy(memory_stream))) ok = false;
    if (compute_stream && !check(cudaStreamDestroy(compute_stream))) ok = false;
    if (data && !check(cudaFree(data))) ok = false;
    if (out && !check(cudaFree(out))) ok = false;
    std::puts(ok ? "pass" : "fail");
    return ok ? 0 : 1;
}
